"""NavGPT-3's wrapper: the pose it executes, its stop, its frame cache and its cameras.

``navgpt`` is not installed here, so the wrapper runs against a fake upstream agent
injected as ``navgpt.vla.agent``. The fake keeps the parts of the upstream
``NavGPTVLA`` this wrapper depends on -- history, random sampling of up to 16
steps, the per-step frame cache with its eager ``_cache_step_all_resolutions``
and its lazy fill in ``_build_input_from_cache`` -- and answers scripted poses.
The executed row is checked against the runner's own row selector.
"""

from __future__ import annotations

import math
import random
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from insight_bench.vln_runtime.motion.waypoint_execution import (
    WaypointDelta,
    select_vlnce_action_waypoint_index,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "policies"))

from navgpt3.policy import (  # noqa: E402
    Episode,
    NavGPT3Policy,
    fill_on_use,
    load_agent,
    parse_cameras,
)

MAX_SAMPLE_SIZE = 16


def _walk(forward: float = 0.3, yaw_deg: float = 5.0) -> list[list[float]]:
    """Eight cumulative poses of a constant-curvature walk, as the model answers them."""
    rows, x, y, heading = [], 0.0, 0.0, 0.0
    for _ in range(8):
        x += math.cos(heading) * forward
        y += math.sin(heading) * forward
        heading += math.radians(yaw_deg)
        rows.append([x, y, heading])
    return rows


def _settled() -> list[list[float]]:
    """An answer whose last pose is within the arrival rule (<0.25 m, <30 deg)."""
    return [[0.02 * i, 0.0, 0.01 * i] for i in range(1, 9)]


def _sample_indices(n: int, sample_size: int) -> list[int]:
    # upstream navgpt.vla.agent.sample_indices
    if n <= sample_size:
        return list(range(n))
    pool = list(range(1, n - 1))
    return sorted({0, n - 1} | set(random.sample(pool, sample_size - 2)))


class FakeNavGPTVLA:
    """The upstream agent's history, sampling and frame cache, without a model."""

    constructed: list[dict[str, Any]] = []

    def __init__(self, model_path: str, **options: Any) -> None:
        FakeNavGPTVLA.constructed.append({"model_path": model_path, **options})
        self.view_num = int(options.get("view_num", 4))
        self.frame_cache = options.get("frame_cache", "precompute")
        self.max_nav_vis_tokens = 3072
        self.max_sample_size = MAX_SAMPLE_SIZE
        # Upstream has 63-77 budgets per camera for four views.
        self.possible_token_limits = [list(range(4, 197, 3)) for _ in range(self.view_num)]
        self.rgb_lists: list[list[Any]] = [[] for _ in range(self.view_num)]
        self.multi_res_cache: dict[int, dict[int, dict[int, Any]]] = {}
        self.script: list[list[list[float]]] = []
        self.preprocess_calls = 0
        self.sampled: list[list[int]] = []
        self.images_seen: list[list[Any]] = []

    def _preprocess(self, image: Any, limit: int) -> tuple[int]:
        # upstream processor.image_processor.preprocess_with_token_limit
        self.preprocess_calls += 1
        return (limit,)

    def _cache_step_all_resolutions(self, step_idx: int) -> None:
        # upstream: every budget of every camera, up front
        self.multi_res_cache[step_idx] = {
            cam: {
                limit: self._preprocess(self.rgb_lists[cam][step_idx], limit)
                for limit in self.possible_token_limits[cam]
            }
            for cam in range(self.view_num)
        }

    def observe_history(self, images: list[Any]) -> None:
        for cam, img in enumerate(images):
            self.rgb_lists[cam].append(img)
        if self.frame_cache == "precompute":
            step_idx = len(self.rgb_lists[0]) - 1
            self._cache_step_all_resolutions(step_idx)
            if len(self.multi_res_cache) > self.max_sample_size * 2:
                keep = set(range(max(0, step_idx - self.max_sample_size * 2 + 1), step_idx + 1))
                for key in list(self.multi_res_cache):
                    if key not in keep:
                        del self.multi_res_cache[key]

    def _build_input_from_cache(self, index_list: list[int]) -> None:
        budget = max(4, min(196, self.max_nav_vis_tokens // (len(index_list) * self.view_num)))
        for step_idx in index_list:
            if step_idx not in self.multi_res_cache:
                self._cache_step_all_resolutions(step_idx)
            for cam in range(self.view_num):
                cam_cache = self.multi_res_cache[step_idx][cam]
                if budget not in cam_cache:
                    cam_cache[budget] = self._preprocess(self.rgb_lists[cam][step_idx], budget)

    def act(self, images: list[Any], text: str) -> list[list[float]]:
        if len(images) != self.view_num:
            raise ValueError(f"Expected {self.view_num} images, got {len(images)}")
        self.images_seen.append(list(images))
        self.observe_history(images)
        index_list = _sample_indices(len(self.rgb_lists[0]), self.max_sample_size)
        self.sampled.append(index_list)
        if self.frame_cache == "precompute":
            self._build_input_from_cache(index_list)
        return self.script.pop(0) if self.script else _walk()

    def reset(self) -> None:
        self.rgb_lists = [[] for _ in range(self.view_num)]
        self.multi_res_cache.clear()


@pytest.fixture
def upstream(monkeypatch: pytest.MonkeyPatch) -> type[FakeNavGPTVLA]:
    FakeNavGPTVLA.constructed = []
    module = types.ModuleType("navgpt.vla.agent")
    module.NavGPTVLA = FakeNavGPTVLA  # type: ignore[attr-defined]
    torch = types.ModuleType("torch")
    torch.manual_seed = lambda seed: None  # type: ignore[attr-defined]
    torch.cuda = types.SimpleNamespace(manual_seed_all=lambda seed: None)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "navgpt", types.ModuleType("navgpt"))
    monkeypatch.setitem(sys.modules, "navgpt.vla", types.ModuleType("navgpt.vla"))
    monkeypatch.setitem(sys.modules, "navgpt.vla.agent", module)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return FakeNavGPTVLA


def _policy(script: list[list[list[float]]] | None = None, **options: Any) -> NavGPT3Policy:
    """The single-view policy unless *options* name another layout."""
    policy = NavGPT3Policy("ckpt", **{"cameras": "front", **options})
    policy.agent.script = list(script or [])
    policy.reset("go to the chair next to the window")
    return policy


FRAME = np.zeros((270, 480, 3), dtype=np.uint8)


def test_of_eight_cumulative_poses_only_the_second_is_executed(upstream: Any) -> None:
    walk = _walk()
    policy = _policy([walk])
    step = policy.act(FRAME)

    assert not step.stop_requested
    rows = [WaypointDelta(w.forward_m, w.lateral_m, w.yaw_rad) for w in step.waypoint_deltas]
    executed = rows[select_vlnce_action_waypoint_index(rows, atol=1e-6)]
    assert (executed.forward_m, executed.lateral_m, executed.yaw_rad) == tuple(walk[1])
    # the first pose moves too, so it must not be on the wire for the runner to pick
    assert len(rows) == 1
    assert step.extras["navigation"] == walk and step.extras["selected_waypoint"] == 1


def test_two_settled_answers_in_a_row_stop_and_one_does_not(upstream: Any) -> None:
    policy = _policy([_settled(), _walk(), _settled(), _settled()])
    first = policy.act(FRAME)
    assert not first.stop_requested and first.waypoint_deltas  # one settled answer still moves
    assert first.extras["arrival_streak"] == 1
    assert not policy.act(FRAME).stop_requested  # a moving answer breaks the streak
    assert not policy.act(FRAME).stop_requested
    last = policy.act(FRAME)
    assert last.stop_requested and not last.waypoint_deltas
    assert last.extras["arrival_streak"] == 2


def test_a_new_episode_starts_a_new_streak(upstream: Any) -> None:
    policy = _policy([_settled()])
    policy.act(FRAME)
    policy.finish()
    policy.reset("next episode")
    policy.agent.script = [_settled()]
    assert not policy.act(FRAME).stop_requested


def _preprocess_per_step(agent_class: type, steps: int, view_num: int = 1) -> list[int]:
    agent = agent_class("ckpt", view_num=view_num, frame_cache="precompute")
    random.seed(0)
    frames = [FRAME] * view_num
    calls = []
    for _ in range(steps):
        before = agent.preprocess_calls
        agent.act(frames, "go")
        calls.append(agent.preprocess_calls - before)
    return calls


@pytest.mark.parametrize("view_num", [1, 4])
def test_the_frame_cache_does_work_linear_in_steps(upstream: Any, view_num: int) -> None:
    patched = fill_on_use(FakeNavGPTVLA)
    per_step = _preprocess_per_step(patched, 120, view_num)

    # Step one patchifies the one sampled frame per camera, not every budget of it.
    assert per_step[0] == view_num
    # No step does more than its own samples (at most 16 per camera), however long
    # the episode is, so the total is bounded by a line in steps: re-patchifying the
    # whole history every step would pass 16 per camera by step 17.
    assert max(per_step) <= MAX_SAMPLE_SIZE * view_num
    for steps in (30, 60, 120):
        assert sum(per_step[:steps]) <= MAX_SAMPLE_SIZE * view_num * steps
    # The unpatched upstream patchifies every budget of every new frame.
    eager = _preprocess_per_step(FakeNavGPTVLA, 120, view_num)
    assert min(eager) >= len(range(4, 197, 3)) * view_num
    assert sum(per_step) * 4 < sum(eager)


def test_the_policy_loads_the_fill_on_use_agent(upstream: Any) -> None:
    policy = _policy()
    for _ in range(5):
        policy.act(FRAME)
    assert isinstance(policy.agent, FakeNavGPTVLA)
    assert type(policy.agent) is not FakeNavGPTVLA
    assert policy.agent.preprocess_calls <= 5 * MAX_SAMPLE_SIZE
    assert upstream.constructed == [
        {
            "model_path": "ckpt",
            "view_num": 1,
            "frame_cache": "precompute",
            "attn_implementation": "sdpa",
        }
    ]


def test_an_episode_samples_the_same_history_on_a_rerun(upstream: Any) -> None:
    policy = _policy()
    for _ in range(25):
        policy.act(FRAME)
    first = list(policy.agent.sampled)
    policy.finish()
    random.seed(12345)  # anything else in the process touching the global RNG
    policy.reset("go to the chair next to the window")
    policy.agent.sampled = []
    state = random.getstate()
    for _ in range(25):
        policy.act(FRAME)
    assert policy.agent.sampled == first
    assert random.getstate() == state  # and the episode leaves the global RNG alone


def test_cameras_are_a_parameter_in_native_order(upstream: Any) -> None:
    four = parse_cameras("front,right,back,left")
    assert four == ("front", "right", "back", "left")
    assert parse_cameras("front") == ("front",)
    with pytest.raises(ValueError, match="cameras must be"):
        parse_cameras("front,left")

    agent = load_agent("ckpt", four, "precompute")
    assert agent.view_num == 4 and upstream.constructed[-1]["view_num"] == 4
    episode = Episode(agent, four, base_seed=20260910)
    episode.reset()
    episode.begin("go")
    shade = {"left": 40, "front": 10, "back": 30, "right": 20}
    frames = {name: np.full((270, 480, 3), value, np.uint8) for name, value in shade.items()}
    episode.predict(frames)
    assert [np.asarray(img)[0, 0, 0] for img in agent.images_seen[-1]] == [10, 20, 30, 40]

    del frames["back"]
    with pytest.raises(ValueError, match="missing \\['back'\\]"):
        episode.predict(frames)


def test_the_default_declares_the_native_four_cameras(upstream: Any) -> None:
    policy = NavGPT3Policy("ckpt")
    assert upstream.constructed[-1]["view_num"] == 4
    declared = policy.cameras()
    assert [camera["name"] for camera in declared] == ["front", "right", "back", "left"]
    # Counter-clockwise positive, so the right-hand camera is at -90.
    assert [camera["yaw_deg"] for camera in declared] == [0.0, -90.0, 180.0, 90.0]
    for camera in declared:
        assert (camera["width"], camera["height"]) == (400, 400)
        assert camera["hfov_deg"] == 120.0 and camera["height_m"] == 1.25


def test_front_alone_declares_no_camera_set(upstream: Any) -> None:
    # The rig's own forward camera, which is what the front-only runs used.
    assert NavGPT3Policy("ckpt", cameras="front").cameras() is None


def test_four_views_reach_the_agent_by_name_in_native_order(upstream: Any) -> None:
    policy = _policy(cameras="front,right,back,left")
    shade = {"left": 40, "front": 10, "back": 30, "right": 20}
    views = {name: np.full((400, 400, 3), value, np.uint8) for name, value in shade.items()}
    policy.act(views["front"], views=views)
    assert [np.asarray(img)[0, 0, 0] for img in policy.agent.images_seen[-1]] == [10, 20, 30, 40]


def test_an_unknown_frame_cache_is_refused(upstream: Any) -> None:
    with pytest.raises(ValueError, match="frame_cache"):
        NavGPT3Policy("ckpt", frame_cache="everything")


def test_health_describes_the_layout(upstream: Any) -> None:
    described = _policy().describe()
    assert described["cameras"] == ["front"] and described["view_num"] == 1
    assert described["selected_waypoint"] == 1 and described["native_horizon"] == 8
