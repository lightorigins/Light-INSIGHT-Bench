"""LightNav-0.5's wrapper: the inference cadence and the plans it answers with.

``lightnav`` is not installed here, so the wrapper runs against a fake agent
injected as ``lightnav.agent``. The chunk is checked against the runner's own
row selector and pose integration, so "the executor lands on the plan's next
pose" is measured, not restated.
"""

from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from insight_bench.vln_runtime.motion.pose import CameraPose
from insight_bench.vln_runtime.motion.waypoint_execution import (
    WaypointDelta,
    apply_waypoint_delta,
    select_vlnce_action_waypoint_index,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "policies"))

from lightnav05.policy import ActionChunk, LightNav05Policy  # noqa: E402

from insight_policy import Step  # noqa: E402


def _execute(pose: CameraPose, plan: list[Any]) -> CameraPose:
    """The benchmark's executor for in-cap rows: first row that moves, lateral dropped."""
    rows = [WaypointDelta(float(r[0]), float(r[1]), float(r[2])) for r in plan]
    row = rows[select_vlnce_action_waypoint_index(rows, atol=1e-6)]
    return apply_waypoint_delta(pose, WaypointDelta(row.forward_m, 0.0, row.yaw_rad))


def _arc(n: int = 10, forward: float = 0.12, yaw_deg: float = 4.0) -> np.ndarray:
    """Cumulative poses of a constant-curvature walk, as the model predicts them."""
    rows, x, y, heading = [], 0.0, 0.0, 0.0
    for _ in range(n):
        x += math.cos(heading) * forward
        y += math.sin(heading) * forward
        heading += math.radians(yaw_deg)
        rows.append((x, y, heading))
    return np.asarray(rows)


def test_each_answered_decision_lands_the_executor_on_the_plans_next_pose() -> None:
    rows = _arc()
    chunk = ActionChunk(rows.tolist(), 3)
    pose = _execute(CameraPose(0.0, 0.0, 0.0, 0.0), rows.tolist())
    for index in (1, 2):
        plan = chunk.next_plan()
        assert plan is not None and len(plan) == len(rows)
        pose = _execute(pose, plan)
        assert pose.x == pytest.approx(rows[index][0], abs=1e-9)
        assert pose.y == pytest.approx(rows[index][1], abs=1e-9)
        assert pose.yaw == pytest.approx(rows[index][2], abs=1e-9)
    assert chunk.next_plan() is None  # three decisions, one inference


def test_a_clamped_row_is_tracked_where_the_executor_actually_went() -> None:
    # 0.4 m in one 0.1 s step is over the 2.5 m/s cap: the executor goes 0.25 m,
    # so the next answered row is the 0.15 m still owed plus the next step.
    rows = [(0.4, 0.0, 0.0), (0.5, 0.0, 0.0), (0.6, 0.0, 0.0)]
    plan = ActionChunk(rows, 2).next_plan()
    assert plan is not None
    assert plan[0] == pytest.approx((0.25, 0.0, 0.0))


def test_a_chunk_ends_where_the_next_pose_does_not_move() -> None:
    rows = [(0.1, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.0, 0.0)]
    assert ActionChunk(rows, 3).next_plan() is None


class _Prediction:
    def __init__(self, waypoints: np.ndarray, *, is_stop: bool = False) -> None:
        self.waypoints = waypoints
        self.is_stop = is_stop
        self.codes = [7, 1, 2]
        self.text = "<act>"


class _FakeAgent:
    H = 10

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.observed = 0
        self.predicted = 0
        self.instruction = ""

    def reset(self, instruction: str) -> None:
        self.instruction = instruction

    def observe(self, rgb: Any) -> None:
        self.observed += 1

    def predict(self) -> _Prediction:
        self.predicted += 1
        item = self.script.pop(0) if self.script else _Prediction(_arc())
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def make_policy(monkeypatch: pytest.MonkeyPatch) -> Any:
    def build(script: list[Any], **options: Any) -> tuple[LightNav05Policy, _FakeAgent]:
        agent = _FakeAgent(script)
        module = types.ModuleType("lightnav.agent")
        module.build_agent = lambda *args, **kwargs: agent  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "lightnav", types.ModuleType("lightnav"))
        monkeypatch.setitem(sys.modules, "lightnav.agent", module)
        policy = LightNav05Policy("ckpt", **options)
        policy.reset("go to the chair")
        return policy, agent

    return build


FRAME = np.zeros((270, 480, 3), dtype=np.uint8)


def test_the_model_is_asked_one_decision_in_three_and_sees_every_frame(make_policy: Any) -> None:
    policy, agent = make_policy([])
    steps = [policy.act(FRAME) for _ in range(7)]
    assert agent.observed == 7
    assert agent.predicted == 3  # decisions 1, 4 and 7
    assert [s.extras["inferred"] for s in steps] == [True, False, False] * 2 + [True]
    assert all(s.waypoint_deltas and not s.stop_requested for s in steps)


def test_execute_chunk_one_asks_on_every_decision(make_policy: Any) -> None:
    policy, agent = make_policy([], execute_chunk=1)
    for _ in range(4):
        policy.act(FRAME)
    assert agent.predicted == 4


def test_the_models_stop_and_an_undecodable_output_end_the_episode(make_policy: Any) -> None:
    policy, _ = make_policy([_Prediction(np.zeros((10, 3)), is_stop=True)])
    assert policy.act(FRAME).stop_requested
    policy, _ = make_policy([ValueError("no action tokens")])
    step = policy.act(FRAME)
    assert step.stop_requested and "decode failed" in step.raw_output


def test_the_last_action_of_the_budget_is_a_stop(make_policy: Any) -> None:
    policy, _ = make_policy([], step_budget=3)
    policy.act(FRAME)
    policy.act(FRAME)
    assert policy.act(FRAME) == Step.stop(raw_output="step budget reached")


def test_reset_drops_a_half_spent_chunk(make_policy: Any) -> None:
    policy, agent = make_policy([])
    policy.act(FRAME)
    policy.reset("next episode")
    policy.act(FRAME)
    assert agent.predicted == 2
