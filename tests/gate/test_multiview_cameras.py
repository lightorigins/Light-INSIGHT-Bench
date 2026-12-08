"""A policy's declared camera set, on the simulator side, with no Isaac underneath.

What is pinned here: how a declared set is validated; that the camera-walk
settings carry it only when the task says so (and are otherwise the single
camera they always were); that one camera is built per view; that every view is
posed from the one body pose with its own height and yaw offset -- and that the
yaw offset means what the policy author thinks it means, checked against the
motion integrator's own idea of "the body's right"; and that every view is
updated on the same step and read back in declared order.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from insight_bench.simulator.isaac.camera_walk import (
    CameraWalkEnv,
    CameraWalkSettings,
    _create_view_cameras,
    native_orientation,
    view_prim_path,
)
from insight_bench.simulator.observation import quat_wxyz_from_yaw
from insight_bench.vln_runtime.motion.pose import CameraPose
from insight_bench.vln_runtime.motion.waypoint_execution import WaypointDelta, apply_waypoint_delta
from insight_bench.vln_runtime.policy.cameras import (
    CameraSpec,
    parse_camera_set,
    primary_camera_name,
)
from insight_bench.vln_runtime.suite.registry import get_task_config


def _camera(name: str, yaw_deg: float, **overrides: Any) -> dict[str, Any]:
    return {
        "name": name,
        "width": 400,
        "height": 400,
        "hfov_deg": 120,
        "height_m": 1.25,
        "yaw_deg": yaw_deg,
        **overrides,
    }


FOUR = [_camera("front", 0), _camera("right", -90), _camera("back", 180), _camera("left", 90)]


# --- the declaration --------------------------------------------------------


def test_a_declared_set_is_kept_in_order_and_normalised() -> None:
    cameras = parse_camera_set(FOUR)
    assert [camera.name for camera in cameras] == ["front", "right", "back", "left"]
    assert cameras[1] == CameraSpec("right", 400, 400, 120.0, 1.25, -90.0)
    assert cameras[1].to_dict() == {
        "name": "right",
        "width": 400,
        "height": 400,
        "hfov_deg": 120.0,
        "height_m": 1.25,
        "yaw_deg": -90.0,
    }


@pytest.mark.parametrize(
    ("cameras", "message"),
    [
        ([], "non-empty"),
        ("front", "non-empty"),
        ([_camera("front", 0)] * 2, "unique"),
        ([{k: v for k, v in _camera("front", 0).items() if k != "height_m"}], "missing"),
        ([_camera("front", 0, pitch_deg=0)], "unknown"),
        ([_camera("Front", 0)], "must match"),
        ([_camera("../x", 0)], "must match"),
        ([_camera("front", 0, width=400.5)], "integer"),
        ([_camera("front", 0, width=True)], "integer"),
        ([_camera("front", 0, height=8)], "outside"),
        ([_camera("front", 0, hfov_deg=180)], "outside"),
        ([_camera("front", 0, height_m=0)], "outside"),
        ([_camera("front", 270)], "outside"),
        ([_camera("front", float("nan"))], "finite"),
        ([_camera(f"c{i}", 0) for i in range(9)], "at most 8"),
    ],
)
def test_an_unusable_declaration_is_refused_rather_than_defaulted(cameras, message) -> None:
    with pytest.raises(ValueError, match=message):
        parse_camera_set(cameras)


def test_the_primary_view_is_front_when_declared_else_the_first() -> None:
    assert primary_camera_name(["left", "front"]) == "front"
    assert primary_camera_name(["left", "right"]) == "left"


# --- settings ---------------------------------------------------------------


def test_the_suite_camera_is_unchanged_when_no_set_is_declared() -> None:
    task = get_task_config("insight_bench")
    settings = CameraWalkSettings.from_task_config(task)
    assert settings.views == ()
    assert settings.primary_view is None
    assert (settings.camera_width, settings.camera_height_px) == (480, 270)
    assert (settings.camera_hfov_deg, settings.camera_height_m) == (120.0, 1.0)


def test_a_declared_set_reaches_the_settings_from_the_task() -> None:
    task = get_task_config("insight_bench")
    task = replace(task, metadata={**task.metadata, "observation_cameras": FOUR})
    settings = CameraWalkSettings.from_task_config(task)
    assert [view.name for view in settings.views] == ["front", "right", "back", "left"]
    assert settings.primary_view is not None and settings.primary_view.name == "front"
    # Only the per-view geometry changes; the suite's lens, clip and timing stay.
    view = settings.for_view(settings.views[1])
    assert (view.camera_width, view.camera_height_px) == (400, 400)
    assert (view.camera_hfov_deg, view.camera_height_m) == (120.0, 1.25)
    assert view.clipping_range_m == settings.clipping_range_m == (0.05, 200.0)
    assert view.sim_dt_sec == settings.sim_dt_sec


# --- building one camera per view ----------------------------------------------


class _RecordingOffsetCfg:
    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _RecordingCameraCfg:
    OffsetCfg = _RecordingOffsetCfg

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs


class _RecordingCamera:
    def __init__(self, cfg) -> None:
        self.cfg = cfg


class _StubSimUtils:
    @staticmethod
    # Capitalised to mirror the Isaac Lab class name `_create_camera` looks up.
    def PinholeCameraCfg(**kwargs):
        return kwargs


def test_one_camera_is_built_per_view_at_its_own_size_and_fov() -> None:
    settings = CameraWalkSettings(views=parse_camera_set(FOUR), record_depth=True)
    cameras = _create_view_cameras(
        settings,
        _StubSimUtils,
        _RecordingCamera,
        _RecordingCameraCfg,
        prim_path="/World/Robot/front_camera",
    )
    assert list(cameras) == ["front", "right", "back", "left"]
    paths = [camera.cfg.kwargs["prim_path"] for camera in cameras.values()]
    assert paths == [
        "/World/Robot/front_camera",
        "/World/Robot/right_camera",
        "/World/Robot/back_camera",
        "/World/Robot/left_camera",
    ]
    aperture = 2.0 * settings.focal_length_cm * math.tan(math.radians(120.0) / 2.0)
    for camera in cameras.values():
        kwargs = camera.cfg.kwargs
        assert (kwargs["width"], kwargs["height"]) == (400, 400)
        assert kwargs["spawn"]["horizontal_aperture"] == pytest.approx(aperture)
        assert kwargs["update_latest_camera_pose"] is True
    # Depth stays on the primary view only.
    assert cameras["front"].cfg.kwargs["data_types"] == ["rgb", "distance_to_image_plane"]
    assert cameras["right"].cfg.kwargs["data_types"] == ["rgb"]


def test_a_set_without_front_keeps_the_suite_path_for_its_first_view() -> None:
    views = parse_camera_set([_camera("left", 90), _camera("right", -90)])
    assert view_prim_path("/World/Robot/front_camera", views[0], primary=True) == (
        "/World/Robot/front_camera"
    )
    assert view_prim_path("/World/Robot/front_camera", views[1], primary=False) == (
        "/World/Robot/right_camera"
    )


# --- posing and capturing ------------------------------------------------------


class _Tensor:
    """What Isaac hands back: ``[0].detach().cpu().numpy()``."""

    def __init__(self, array: np.ndarray) -> None:
        self._array = array

    def __getitem__(self, index: int) -> _Tensor:
        return _Tensor(self._array[index])

    def detach(self) -> _Tensor:
        return self

    def cpu(self) -> _Tensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class _FakeTorch:
    float32 = np.float64

    @staticmethod
    def tensor(data, dtype=None, device=None) -> np.ndarray:
        return np.asarray(data, dtype=np.float64)


class _Data:
    def __init__(self, shade: int) -> None:
        self.output = {"rgb": _Tensor(np.full((1, 4, 4, 3), shade, np.uint8))}


class _PosedCamera:
    """Records every pose written to it and every buffer update."""

    device = "cpu"

    def __init__(self, shade: int) -> None:
        self.data = _Data(shade)
        self.positions: list[np.ndarray] = []
        self.orientations: list[np.ndarray] = []
        self.updates = 0

    def set_world_poses(self, *, positions, orientations, convention) -> None:
        assert convention == "world"
        self.positions.append(np.asarray(positions)[0])
        self.orientations.append(np.asarray(orientations)[0])

    def update(self, dt: float) -> None:
        self.updates += 1


class _Sim:
    steps = 0

    def step(self) -> None:
        self.steps += 1

    def get_physics_dt(self) -> float:
        return 1.0 / 30.0


SHADES = {"front": 10, "right": 20, "back": 30, "left": 40}


def _env(cameras: list[dict[str, Any]]) -> CameraWalkEnv:
    env = CameraWalkEnv(CameraWalkSettings(views=parse_camera_set(cameras)))
    env.view_cameras = {camera["name"]: _PosedCamera(SHADES[camera["name"]]) for camera in cameras}
    env.camera = env.view_cameras[primary_camera_name([c["name"] for c in cameras])]
    env._torch = _FakeTorch()
    env.sim = _Sim()
    return env


def _optical_axis(quat_wxyz: np.ndarray) -> np.ndarray:
    """Where a world-convention camera (+X forward, +Z up) looks, in the world."""
    w, x, y, z = (float(v) for v in quat_wxyz)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])


@pytest.mark.parametrize("body_yaw", [0.0, 0.7, -2.4])
def test_the_right_view_looks_at_the_bodys_right_hand_side(body_yaw: float) -> None:
    env = _env(FOUR)
    body = CameraPose(3.0, -1.0, 0.2, body_yaw)
    env.set_pose(body)

    def toward(lateral: float = 0.0, forward: float = 0.0) -> np.ndarray:
        # The motion integrator's own body frame: +lateral is the body's left.
        target = apply_waypoint_delta(body, WaypointDelta(forward, lateral, 0.0))
        direction = np.array([target.x - body.x, target.y - body.y, 0.0])
        return direction / np.linalg.norm(direction)

    expected = {
        "front": toward(forward=1.0),
        "right": toward(lateral=-1.0),
        "back": toward(forward=-1.0),
        "left": toward(lateral=1.0),
    }
    for name, camera in env.view_cameras.items():
        assert _optical_axis(camera.orientations[-1]) == pytest.approx(expected[name], abs=1e-9)
        # Every view from the one body position, at its own height.
        assert camera.positions[-1] == pytest.approx([3.0, -1.0, 0.2 + 1.25])


def test_turning_left_brings_the_front_view_to_where_the_left_view_looked() -> None:
    # A left turn is +yaw on the wire (Step / primitive "left"), so the front
    # camera after a 90 deg left turn must see what the left camera saw before.
    env = _env(FOUR)
    env.set_pose(CameraPose(0.0, 0.0, 0.0, 0.0))
    left_before = _optical_axis(env.view_cameras["left"].orientations[-1])
    env.set_pose(CameraPose(0.0, 0.0, 0.0, math.pi / 2))
    front_after = _optical_axis(env.view_cameras["front"].orientations[-1])
    assert front_after == pytest.approx(left_before, abs=1e-9)


def test_every_view_renders_on_the_same_step_and_comes_back_in_declared_order() -> None:
    env = _env(FOUR)
    frame = env.step_and_capture(settle_steps=2)
    assert env.sim.steps == 2
    assert {name: camera.updates for name, camera in env.view_cameras.items()} == {
        "front": 2,
        "right": 2,
        "back": 2,
        "left": 2,
    }
    views = env.capture_views()
    assert views is not None
    assert list(views) == ["front", "right", "back", "left"]
    assert {name: int(view[0, 0, 0]) for name, view in views.items()} == SHADES
    assert np.array_equal(frame, views["front"])


def test_the_single_camera_rig_has_no_views() -> None:
    env = CameraWalkEnv(CameraWalkSettings())
    env.camera = _PosedCamera(10)
    env._torch = _FakeTorch()
    assert env.capture_views() is None
    env.set_pose(CameraPose(1.0, 2.0, 0.0, 0.3))
    assert env.camera.positions[-1] == pytest.approx([1.0, 2.0, 1.0])
    assert np.asarray(env.camera.orientations[-1]) == pytest.approx(native_orientation(0.3, "wxyz"))


class _ReadbackData:
    def __init__(self, position, quat) -> None:
        self.pos_w = _Tensor(np.asarray([position], dtype=np.float64))
        self.quat_w_world = _Tensor(np.asarray([quat], dtype=np.float64))


class _ReadbackCamera:
    def __init__(self, position, quat) -> None:
        self.data = _ReadbackData(position, quat)


def test_the_body_pose_is_read_back_through_a_primary_view_with_an_offset() -> None:
    # No front: the primary is the first view, here the left one. Its readback
    # carries the +90 deg offset and the 1.25 m height, and the body pose is
    # what is left once both are taken back out.
    cameras = [_camera("left", 90), _camera("right", -90)]
    env = _env(cameras)
    body_yaw = 0.4
    env.camera = _ReadbackCamera(
        [2.0, 3.0, 0.5 + 1.25], native_orientation(body_yaw + math.pi / 2, "wxyz")
    )
    pose, quat = env.read_camera_pose()
    assert (pose.x, pose.y, pose.z) == pytest.approx((2.0, 3.0, 0.5))
    assert pose.yaw == pytest.approx(body_yaw)
    assert quat == pytest.approx(quat_wxyz_from_yaw(body_yaw))
