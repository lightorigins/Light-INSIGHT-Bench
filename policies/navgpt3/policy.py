"""NavGPT-3 (VLA only) on INSIGHT-Bench, on its native four cameras.

Runs inside NavGPT-3's own VLA environment (Python 3.11, torch 2.6, transformers
5.18), which is where ``navgpt.vla`` is importable. ``bash
scripts/setup_navgpt3_env.sh`` builds it from the pinned upstream commit; then:

    MODEL_PATH=/path/to/checkpoints/NavGPT3-8B \
    MODEL_PYTHON=/path/to/envs/navgpt3/bin/python \
    bash scripts/eval_navgpt3.sh

Upstream: https://github.com/metacognitionai/NavGPT-3 at :data:`UPSTREAM_COMMIT`;
weights: ``Metacognition-AI/NavGPT3-8B`` (AGPL-3.0). Only the VLA is driven here;
NavGPT-3's planner is not part of this policy.

The loop is the upstream ``NavGPTVLA.act`` one, unmodified:

* every frame the benchmark sends is one history step; the agent samples up to 16
  of them per inference and splits its visual token budget over the samples;
* the model answers eight cumulative body-frame poses ``(forward, left, yaw)``;
  the benchmark executes the second one (index 1), and all eight go into the trace;
* the model has no stop token. An episode stops on the second consecutive answer
  whose last pose moves less than 0.25 m and turns less than 30 degrees;
* sampling is seeded per episode from ``seed`` and the instruction, so a rerun of
  the same episode on the same machine samples the same history.

Frame cache: upstream ``precompute`` patchifies every new frame at every token
budget it could ever be given -- tens of preprocessing calls per camera per step,
almost all of them never read. Here a new step starts empty and each budget is
patchified the first time a sample asks for it, by the same upstream call, so the
model inputs are unchanged and the work per step is bounded by what is sampled.

Cameras: ``cameras`` names the views fed per step, in NavGPT-3's own order. The
default is the model's native four-view layout, ``front,right,back,left``: each a
400x400 pinhole at 120 deg HFOV, 1.25 m off the floor, looking ahead, right,
behind and left of the body. The policy declares that camera set on ``/health``
(wire ``vln-http/1.1``), so the benchmark renders all four from the same pose
every step. ``--opt cameras=front`` declares no camera set and runs the model in
its single-view mode on the benchmark's own forward camera (480x270, 120 deg,
1.0 m), which is what the front-only runs used.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from insight_policy import Policy, Step

#: The upstream revision this policy is written against.
UPSTREAM_COMMIT = "f71232985b8a2edd2e2b57cc751f679c2f2b51b7"

#: The model answers this many cumulative poses; the benchmark executes this one.
NATIVE_HORIZON = 8
SELECTED_WAYPOINT = 1

#: Arrival: the last pose of an answer is within these, on this many answers in a row.
ARRIVAL_TRANSLATION_M = 0.25
ARRIVAL_YAW_RAD = math.pi / 6
ARRIVAL_STREAK_TO_STOP = 2

#: Camera layouts the upstream agent has prompt labels and token weights for,
#: in the order it expects its images.
NATIVE_LAYOUTS: Tuple[Tuple[str, ...], ...] = (
    ("front",),
    ("front", "right", "back", "left"),
)
#: The camera each view name declares: 400x400 at 120 deg HFOV, 1.25 m up, and a
#: yaw offset from the body heading (counter-clockwise positive, so right is -90).
CAMERA_YAW_DEG = {"front": 0.0, "right": -90.0, "back": 180.0, "left": 90.0}
CAMERA_SIZE_PX = 400
CAMERA_HFOV_DEG = 120.0
CAMERA_HEIGHT_M = 1.25

FRAME_CACHES = ("precompute", "on_demand")


def parse_cameras(value: Any) -> Tuple[str, ...]:
    """``"front"`` or ``"front,right,back,left"`` (or a sequence) as a layout tuple."""
    names = value.split(",") if isinstance(value, str) else list(value)
    cameras = tuple(str(name).strip() for name in names)
    if cameras not in NATIVE_LAYOUTS:
        known = " or ".join(",".join(layout) for layout in NATIVE_LAYOUTS)
        raise ValueError(f"cameras must be {known}; got {','.join(cameras)!r}")
    return cameras


def camera_set(cameras: Sequence[str]) -> List[Dict[str, Any]]:
    """The ``/health`` camera declaration for a layout, in the layout's order."""
    return [
        {
            "name": name,
            "width": CAMERA_SIZE_PX,
            "height": CAMERA_SIZE_PX,
            "hfov_deg": CAMERA_HFOV_DEG,
            "height_m": CAMERA_HEIGHT_M,
            "yaw_deg": CAMERA_YAW_DEG[name],
        }
        for name in cameras
    ]


def native_navigation(value: Any) -> List[List[float]]:
    """The model's answer, checked: eight finite ``(forward, left, yaw)`` poses."""
    if not isinstance(value, list) or len(value) != NATIVE_HORIZON:
        raise ValueError("NavGPT-3 must return exactly eight cumulative body-frame poses")
    result = []
    for row in value:
        if not isinstance(row, (list, tuple)) or len(row) != 3:  # noqa: UP038
            raise ValueError("NavGPT-3 pose must contain forward, left, yaw")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
            raise ValueError("NavGPT-3 pose values must be finite numbers")
        result.append([float(v) for v in row])
    return result


def arrived(navigation: Sequence[Sequence[float]]) -> bool:
    forward, left, yaw = navigation[-1]
    return math.hypot(forward, left) < ARRIVAL_TRANSLATION_M and abs(yaw) < ARRIVAL_YAW_RAD


def instruction_seed(instruction: str, base_seed: int) -> int:
    """``base_seed`` plus the first four bytes of the instruction's SHA-256, mod 2**32."""
    digest = hashlib.sha256(instruction.encode()).digest()
    return (int(base_seed) + int.from_bytes(digest[:4], "big")) % (2**32)


def seed_everything(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def fill_on_use(agent_class: type) -> type:
    """The upstream agent, patchifying a frame only at the budgets actually sampled.

    Upstream ``precompute`` calls ``_cache_step_all_resolutions`` on every new frame,
    which patchifies it at every budget in ``possible_token_limits``. Its cache
    lookup (``_build_input_from_cache``) already patchifies a missing budget with the
    same ``preprocess_with_token_limit`` call, so leaving a new step empty gives the
    model the same inputs and only does the work that is read.
    """

    class FillOnUse(agent_class):  # type: ignore[valid-type,misc]
        def _cache_step_all_resolutions(self, step_idx: int) -> None:
            self.multi_res_cache[step_idx] = {camera: {} for camera in range(self.view_num)}

    FillOnUse.__name__ = FillOnUse.__qualname__ = "FillOnUse" + agent_class.__name__
    return FillOnUse


def load_agent(model_path: str, cameras: Sequence[str], frame_cache: str) -> Any:
    """The upstream VLA for this camera layout, with the fill-on-use frame cache."""
    if frame_cache not in FRAME_CACHES:
        raise ValueError(f"frame_cache must be one of {FRAME_CACHES}; got {frame_cache!r}")
    from navgpt.vla.agent import NavGPTVLA

    return fill_on_use(NavGPTVLA)(
        model_path,
        view_num=len(cameras),
        frame_cache=frame_cache,
        attn_implementation="sdpa",
    )


def as_image(frame: Any) -> Any:
    """An RGB PIL image, which is what the upstream processor and change scores take."""
    from PIL import Image

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")
    return Image.fromarray(np.ascontiguousarray(frame, dtype=np.uint8)).convert("RGB")


@dataclass(frozen=True)
class Prediction:
    navigation: List[List[float]]
    arrival_streak: int

    @property
    def stop(self) -> bool:
        return self.arrival_streak >= ARRIVAL_STREAK_TO_STOP

    @property
    def selected(self) -> List[float]:
        return self.navigation[SELECTED_WAYPOINT]


class Episode:
    """One episode on one upstream agent: history, sampling RNG and the arrival streak.

    The agent's Python ``random`` drives its history sampling. Each episode keeps
    its own state of it, so nothing else in the process can shift which frames an
    episode samples.
    """

    def __init__(
        self,
        agent: Any,
        cameras: Sequence[str],
        *,
        base_seed: int,
        seed_callback: Optional[Callable[[int], None]] = None,
    ) -> None:
        self.agent = agent
        self.cameras = tuple(cameras)
        self.base_seed = int(base_seed)
        self.seed_callback = seed_callback or random.seed
        self.instruction = ""
        self.seed: Optional[int] = None
        self.arrival_streak = 0
        self.random_state: Any = None

    def reset(self) -> None:
        self.agent.reset()
        self.instruction = ""
        self.seed = None
        self.arrival_streak = 0
        self.random_state = None

    def begin(self, instruction: str) -> None:
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("NavGPT-3 needs a nonempty instruction")
        self.instruction = instruction
        self.seed = instruction_seed(instruction, self.base_seed)
        previous = random.getstate()
        try:
            self.seed_callback(self.seed)
            self.random_state = random.getstate()
        finally:
            random.setstate(previous)

    def images(self, frames: Mapping[str, Any]) -> List[Any]:
        """One step's frames in the agent's camera order."""
        missing = [name for name in self.cameras if name not in frames]
        if missing:
            raise ValueError(f"NavGPT-3 needs a frame from every camera; missing {missing}")
        return [as_image(frames[name]) for name in self.cameras]

    def predict(self, frames: Mapping[str, Any]) -> Prediction:
        if not self.instruction:
            raise ValueError("NavGPT-3 needs an instruction before inference")
        images = self.images(frames)
        previous = random.getstate()
        try:
            if self.random_state is not None:
                random.setstate(self.random_state)
            navigation = native_navigation(self.agent.act(images, self.instruction))
            self.random_state = random.getstate()
        finally:
            random.setstate(previous)
        self.arrival_streak = self.arrival_streak + 1 if arrived(navigation) else 0
        return Prediction(navigation, self.arrival_streak)


class NavGPT3Policy(Policy):
    model_id = "Metacognition-AI/NavGPT3-8B"

    defaults = {
        # Views fed per step, comma-separated, in NavGPT-3's order: the native
        # four views, or "front" alone. Declared on /health; see the module docstring.
        "cameras": "front,right,back,left",
        # Base of the per-episode seed (plus the instruction's hash).
        "seed": 20260910,
        # "precompute" (upstream default, filled on use) or "on_demand".
        "frame_cache": "precompute",
        # Frames are fed as rendered, no crop, no resize.
    }

    def __init__(self, model_path: str, **options: Any) -> None:
        super().__init__(model_path, **options)
        self.layout = parse_cameras(self.options["cameras"])
        frame_cache = self.opt_str("frame_cache")
        self.agent = load_agent(self.model_path, self.layout, frame_cache)
        self.episode = Episode(
            self.agent,
            self.layout,
            base_seed=self.opt_int("seed"),
            seed_callback=seed_everything,
        )

    def cameras(self) -> Optional[List[Dict[str, Any]]]:
        # Front alone declares nothing: it is the rig's own forward camera, the
        # observation the front-only runs were made with.
        return None if self.layout == ("front",) else camera_set(self.layout)

    def reset(self, instruction: str) -> None:
        self.episode.reset()
        self.episode.begin(instruction)

    def act(self, rgb: Any, views: Optional[Mapping[str, Any]] = None) -> Step:
        # The server passes every declared view by name; rgb is the front one.
        prediction = self.episode.predict(views if views is not None else {"front": rgb})
        extras = {
            "navigation": prediction.navigation,
            "selected_waypoint": SELECTED_WAYPOINT,
            "arrival_streak": prediction.arrival_streak,
            "seed": self.episode.seed,
        }
        raw = json.dumps(prediction.navigation)
        if prediction.stop:
            return Step.stop(raw_output=raw, extras=extras)
        return Step.waypoints([prediction.selected], raw_output=raw, extras=extras)

    def finish(self) -> None:
        # Drops the frame history and its cache; the weights stay loaded.
        self.episode.reset()

    def describe(self) -> dict:
        return {
            "upstream_commit": UPSTREAM_COMMIT,
            "cameras": list(self.layout),
            "view_num": len(self.layout),
            "frame_cache": self.opt_str("frame_cache"),
            "frame_cache_fill": "on_use",
            "visual_token_budget": int(getattr(self.agent, "max_nav_vis_tokens", 0)),
            "native_horizon": NATIVE_HORIZON,
            "selected_waypoint": SELECTED_WAYPOINT,
            "arrival_rule": "last pose: translation<0.25m and abs(yaw)<30deg, twice in a row",
            "seed": self.opt_int("seed"),
            "seed_method": "base-plus-sha256-instruction-first-u32",
        }
