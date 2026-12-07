"""LightNav-0.5 on INSIGHT-Bench.

Runs inside LightNav-0.5's own virtualenv (Python 3.11, vLLM), which is where
``lightnav`` is importable:

    git clone https://github.com/lightorigins/LightNav-0.5 && cd LightNav-0.5
    python3.11 -m venv .venv && . .venv/bin/activate
    pip install -e ".[vllm]"
    hf download LightOriginsHQ/LightNav-0.5 --local-dir checkpoints/LightNav-0.5

Then, from this repository:

    MODEL_PATH=/path/to/checkpoints/LightNav-0.5 \
    MODEL_PYTHON=/path/to/LightNav-0.5/.venv/bin/python \
    bash scripts/eval_lightnav05.sh

The loop is the one LightNav-0.5's own Habitat evaluation runs:

* every frame the simulator renders goes into the model's history (``observe``);
* the model is asked on one decision in ``execute_chunk`` (default 3, the
  ``EXEC_WAYPOINTS`` default of LightNav-0.5's Habitat evaluation). The model
  predicts ten cumulative robot-frame poses; on the decision it answers, the
  benchmark executes the first one that moves. The next ``execute_chunk - 1``
  decisions are answered from the rest of that plan without inference -- each
  is the plan's next pose, re-expressed in the body frame the benchmark's
  executor will have reached, so the executor's own rule ("run the first row
  that moves") picks exactly that pose. A chunk ends early when its next pose
  does not move, because the wire has no "stand still" that is not also a stop;
* the checkpoint's default robot body and a pinhole camera, which is what the
  benchmark rig is (one forward camera, 480x270, 120 deg);
* the model's own stop: its stop token tuple, or a decode that rounds to
  standing still;
* an output that does not decode ends the episode;
* an explicit stop as the last action of the step budget.

``--opt execute_chunk=1`` asks the model on every decision.

The checkpoint carries its own action tokenizer and processing parameters in
``eval_config.json``, so nothing here needs a vocabulary or bundle path.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from insight_policy import Policy, Step

#: What the benchmark rig gives every model: 300 actions per episode.
DEFAULT_STEP_BUDGET = 300

Row = Tuple[float, float, float]

#: The benchmark's waypoint executor, as published for INSIGHT-Bench: one row per
#: 0.1 s decision -- the first row with a forward or yaw component -- clamped as
#: a velocity, lateral dropped, translated along the starting yaw and then
#: turned. A chunk answers decisions by predicting where this executor will be,
#: so these must stay the suite's values.
CONTROL_DT_S = 0.1
WAYPOINT_ATOL = 1e-6
FORWARD_MPS = (0.0, 2.5)
MAX_YAW_DPS = 300.0


def _moves(row: Sequence[float]) -> bool:
    """The executor's row selector: forward or yaw, never lateral."""
    return abs(row[0]) > WAYPOINT_ATOL or abs(row[2]) > WAYPOINT_ATOL


def _executed(row: Sequence[float]) -> Tuple[float, float]:
    """(forward_m, yaw_rad) the executor applies when it runs ``row``."""
    forward = max(FORWARD_MPS[0], min(FORWARD_MPS[1], row[0] / CONTROL_DT_S)) * CONTROL_DT_S
    dps = max(-MAX_YAW_DPS, min(MAX_YAW_DPS, math.degrees(row[2]) / CONTROL_DT_S))
    return forward, math.radians(dps * CONTROL_DT_S)


class ActionChunk:
    """The rest of one model plan, handed out one decision at a time."""

    def __init__(self, rows: Sequence[Sequence[float]], size: int) -> None:
        self.rows: List[Row] = [(float(r[0]), float(r[1]), float(r[2])) for r in rows]
        # The row the executor runs for the decision the model answered.
        self.index = next((i for i, row in enumerate(self.rows) if _moves(row)), 0)
        self.remaining = int(size) - 1
        # Where the executor will be, in the frame the plan was predicted in.
        self.pose: Row = (0.0, 0.0, 0.0)
        self._execute(self.rows[self.index])

    def _execute(self, row: Sequence[float]) -> None:
        forward, yaw = _executed(row)
        x, y, heading = self.pose
        self.pose = (
            x + math.cos(heading) * forward,
            y + math.sin(heading) * forward,
            heading + yaw,
        )

    def _relative(self, row: Row) -> Row:
        x, y, heading = self.pose
        dx, dy = row[0] - x, row[1] - y
        c, s = math.cos(heading), math.sin(heading)
        return (c * dx + s * dy, -s * dx + c * dy, row[2] - heading)

    def next_plan(self) -> Optional[List[Row]]:
        """The plan for the next decision, or None when the model has to be asked."""
        if self.remaining <= 0 or self.index + 1 >= len(self.rows):
            return None
        self.index += 1
        self.remaining -= 1
        plan = [self._relative(row) for row in self.rows[self.index :]]
        if not _moves(plan[0]):
            return None
        self._execute(plan[0])
        # The wire carries the full horizon; rows past the plan's end hold its last pose.
        return plan + [plan[-1]] * (len(self.rows) - len(plan))


class LightNav05Policy(Policy):
    model_id = "LightOriginsHQ/LightNav-0.5"

    defaults = {
        # vLLM refuses to start unless this fraction of the card is free, and
        # sizes its KV cache from it. Isaac Sim wants about 13 GB beside it.
        "gpu_memory_utilization": 0.35,
        "max_num_seqs": 1,
        # Decisions answered per inference; see the module docstring.
        "execute_chunk": 3,
        # Where the RVQ action tokenizer lives. None resolves it the way the
        # checkpoint says to, which is right for a released checkpoint.
        "action_tokenizer_bundle": None,
        # Emit a stop as action number `step_budget` without running inference.
        "step_budget": DEFAULT_STEP_BUDGET,
        # The benchmark rig is fed as rendered: no crop, no resize.
    }

    def __init__(self, model_path: str, **options: Any) -> None:
        super().__init__(model_path, **options)
        if self.opt_int("execute_chunk") < 1:
            raise ValueError(
                f"execute_chunk must be at least 1, got {self.options['execute_chunk']}"
            )
        from lightnav.agent import build_agent

        tokenizer = (
            self.opt_path("action_tokenizer_bundle")
            if self.options["action_tokenizer_bundle"]
            else None
        )
        self.agent = build_agent(
            self.model_path,
            task="vlnce",
            backend="vllm_local",
            action_tokenizer=tokenizer,
            gpu_memory_utilization=self.opt_float("gpu_memory_utilization"),
            max_num_seqs=self.opt_int("max_num_seqs"),
        )
        self.chunk: Optional[ActionChunk] = None
        self.cluster_id = -1
        self.step = 0

    def reset(self, instruction: str) -> None:
        self.step = 0
        self.chunk = None
        self.cluster_id = -1
        # Clears the frame history, the SlowFast buffer and the session ViT
        # cache; the robot body and camera fall back to the checkpoint's.
        self.agent.reset(instruction)

    def act(self, rgb: Any) -> Step:
        self.step += 1
        budget = self.opt_int("step_budget")
        if budget and self.step >= budget:
            return Step.stop(raw_output="step budget reached")

        self.agent.observe(rgb)
        if self.chunk is not None:
            plan = self.chunk.next_plan()
            if plan is not None:
                return Step.waypoints(
                    plan,
                    raw_output="",
                    extras={"cluster_id": self.cluster_id, "inferred": False},
                )
            self.chunk = None

        try:
            pred = self.agent.predict()
        except ValueError as exc:
            # A chunk that did not decode is not a trajectory, and there is no
            # honest motion to invent from it. End the episode and say why.
            return Step.stop(raw_output=f"decode failed: {exc}")

        self.cluster_id = int(pred.codes[0]) if pred.codes else -1
        if pred.is_stop:
            return Step.stop(raw_output=pred.text)
        rows = np.asarray(pred.waypoints, dtype=np.float64)
        if self.opt_int("execute_chunk") > 1:
            self.chunk = ActionChunk(rows.tolist(), self.opt_int("execute_chunk"))
        return Step.waypoints(
            rows, raw_output=pred.text, extras={"cluster_id": self.cluster_id, "inferred": True}
        )

    def finish(self) -> None:
        # The weights stay loaded for the next episode.
        self.chunk = None

    def describe(self) -> dict:
        return {
            "backend": "vllm_local",
            "decoder": "rvq",
            "horizon": int(self.agent.H),
            "execute_chunk": self.opt_int("execute_chunk"),
        }
