"""The start pose has to reach the floor, or say that it did not.

A start left at its annotated height is not a small error. Every later ground query
takes the previous height as its reference, so one unresolved start means every step
of the episode queries a height the scene has no surface at, the translation is
rejected each time, and the camera spends its whole budget turning on the spot. That
failure was silent: the pose came back unchanged, which is also what a successful
snap onto a floor at the annotated height looks like.

The fake here answers a ground query the way the Warp raycast does -- one ray down
from above the window, *first* surface only, accepted only inside the window -- so
these tests exercise the real acceptance rule rather than a stub's idea of it.
"""

from __future__ import annotations

from insight_bench.simulator.isaac.camera_walk import (
    CameraPose,
    CameraWalkEnv,
    CameraWalkSettings,
)


class FakeSurfaces:
    """Horizontal surfaces at fixed heights, queried like ``TerrainQuery``."""

    def __init__(self, *heights: float) -> None:
        self.heights = sorted(heights, reverse=True)
        self.calls = 0

    def ground_height_at(
        self,
        x: float,
        y: float,
        *,
        z_ref: float,
        max_step_up_m: float,
        max_step_down_m: float,
        margin_m: float = 0.1,
    ) -> float | None:
        self.calls += 1
        start_z = z_ref + max_step_up_m + margin_m
        max_dist = (max_step_up_m + margin_m) + (max_step_down_m + margin_m)
        reachable = [h for h in self.heights if h <= start_z and start_z - h <= max_dist]
        if not reachable:
            return None
        hit_z = reachable[0]
        if hit_z < z_ref - max_step_down_m - 1e-3 or hit_z > z_ref + max_step_up_m + 1e-3:
            return None
        return hit_z


def _env(*heights: float) -> tuple[CameraWalkEnv, FakeSurfaces]:
    env = CameraWalkEnv(CameraWalkSettings())
    query = FakeSurfaces(*heights)
    env._terrain_query = query
    return env, query


def test_a_start_on_the_floor_resolves_through_the_step_window_alone() -> None:
    """The ordinary case must not change: same z, and the widened search never runs.

    Every published number was measured with the step window, so an episode that
    resolves today has to resolve to the same height tomorrow or the comparison
    across runs quietly stops meaning anything.
    """
    env, query = _env(-0.2)

    resolved = env.resolve_start_pose(CameraPose(1.0, 2.0, 0.0, 0.5))

    assert resolved.z == -0.2
    assert query.calls == 1
    assert env.last_start_snap() == {"mode": "step_window", "dz_m": -0.2}


def test_a_start_below_the_surface_is_found_by_widening_upward() -> None:
    """scene61's shape: the floor is 0.62 m above the annotated height.

    The step window's ray starts 0.35 m above the start, which is still under the
    surface, so it cannot hit it at all -- the episode reads as a scene with no floor.
    """
    env, _ = _env(-0.066)

    resolved = env.resolve_start_pose(CameraPose(9.6, -7.36, -0.686, 0.0))

    snap = env.last_start_snap()
    assert snap["mode"] == "widened"
    assert round(snap["dz_m"], 3) == 0.62
    assert resolved.z == -0.066


def test_a_start_above_the_surface_is_found_by_widening_downward() -> None:
    """VLzqgDo317F_72's shape: the floor is 1.58 m below, well past the step window."""
    env, _ = _env(-3.154)

    resolved = env.resolve_start_pose(CameraPose(0.0, 0.0, -1.574, 0.0))

    snap = env.last_start_snap()
    assert snap["mode"] == "widened"
    assert round(snap["dz_m"], 3) == -1.58
    assert resolved.z == -3.154


def test_widening_takes_the_surface_nearer_the_annotated_height() -> None:
    """With floors on both sides, the annotation is evidence about which one is meant."""
    env, _ = _env(0.5, -0.9)

    resolved = env.resolve_start_pose(CameraPose(0.0, 0.0, 0.0, 0.0))

    assert resolved.z == 0.5
    assert env.last_start_snap()["mode"] == "widened"


def test_a_surface_overhead_does_not_mask_the_floor_underfoot() -> None:
    """One probe per direction, because the ray reports only its first hit.

    A single wide window would start its ray above the ceiling panel at +0.9 and stop
    there, and the floor 1.2 m down -- the one the episode is standing on -- would
    never be reached.
    """
    env, _ = _env(0.9, -1.2)

    resolved = env.resolve_start_pose(CameraPose(0.0, 0.0, 0.0, 0.0))

    assert resolved.z == 0.9
    env2, _ = _env(-1.2)
    assert env2.resolve_start_pose(CameraPose(0.0, 0.0, 0.0, 0.0)).z == -1.2


def test_a_start_with_no_surface_either_way_says_so_and_keeps_its_height() -> None:
    """The pose is unchanged as before -- but now the run can tell that it is."""
    env, _ = _env(-8.0)
    pose = CameraPose(0.0, 0.0, 0.0, 0.25)

    resolved = env.resolve_start_pose(pose)

    assert resolved == pose
    assert env.last_start_snap() == {"mode": "failed", "dz_m": 0.0}


def test_widening_stays_inside_its_own_bounds() -> None:
    """3 m down and 1 m up are limits, not suggestions: past them the start is wrong."""
    settings = CameraWalkSettings()
    env, _ = _env(-settings.start_snap_down_m - 0.5)
    assert env.resolve_start_pose(CameraPose(0.0, 0.0, 0.0, 0.0)).z == 0.0
    assert env.last_start_snap()["mode"] == "failed"

    env, _ = _env(settings.start_snap_up_m + 0.5)
    assert env.resolve_start_pose(CameraPose(0.0, 0.0, 0.0, 0.0)).z == 0.0
    assert env.last_start_snap()["mode"] == "failed"


def test_a_scene_with_no_mesh_reports_that_it_was_never_asked() -> None:
    """A plane terrain has nothing to query, which is not the same as querying and missing."""
    env = CameraWalkEnv(CameraWalkSettings())
    pose = CameraPose(0.0, 0.0, 1.0, 0.0)

    assert env.resolve_start_pose(pose) == pose
    assert env.last_start_snap() == {"mode": "not_attempted", "dz_m": 0.0}


def test_terrain_following_switched_off_is_also_not_a_miss() -> None:
    env = CameraWalkEnv(CameraWalkSettings(terrain_follow=False))
    env._terrain_query = FakeSurfaces(-0.2)
    pose = CameraPose(0.0, 0.0, 0.0, 0.0)

    assert env.resolve_start_pose(pose) == pose
    assert env.last_start_snap()["mode"] == "not_attempted"
