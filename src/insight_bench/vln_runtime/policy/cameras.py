"""The camera set a policy may declare on ``/health`` (wire ``vln-http/1.1``).

A policy that says nothing is driven exactly as before: one forward camera, the
suite's own rig, one ``image_jpeg_b64`` per ``/act``. A policy that declares a
``cameras`` list on ``/health`` gets one rendered view per entry, all taken from
the same pose on the same simulator step, sent by name in ``images_jpeg_b64``
-- and ``image_jpeg_b64`` keeps carrying the primary view, so a server written
against ``vln-http/1`` still reads a frame where it always did.

Each entry is the whole description of one pinhole camera, with no defaults::

    {"name": "right", "width": 400, "height": 400,
     "hfov_deg": 120, "height_m": 1.25, "yaw_deg": -90}

``yaw_deg`` is relative to the body heading and counter-clockwise positive,
the same convention as every yaw in this SDK: ``90`` looks to the body's left,
``-90`` to its right, ``180`` behind it. ``height_m`` is the lens height above
the floor the body stands on.

The set is an observation setting, not a scoring one: the suite scores the
body's pose and heading whatever the policy looked through.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

CAMERA_SET_PROTOCOL: Final = "vln-http/1.1"
"""``policy_protocol`` of a run whose policy declared a camera set."""

PRIMARY_CAMERA_NAME: Final = "front"
"""The view ``image_jpeg_b64`` carries when the set has one by this name."""

MAX_CAMERAS: Final = 8

CAMERA_FIELDS: Final = ("name", "width", "height", "hfov_deg", "height_m", "yaw_deg")

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_SIZE_RANGE = (16, 2048)
_HFOV_RANGE = (1.0, 170.0)
_HEIGHT_RANGE = (0.05, 3.0)


@dataclass(frozen=True)
class CameraSpec:
    """One declared view, normalised."""

    name: str
    width: int
    height: int
    hfov_deg: float
    height_m: float
    yaw_deg: float

    @property
    def yaw_rad(self) -> float:
        return math.radians(self.yaw_deg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "hfov_deg": self.hfov_deg,
            "height_m": self.height_m,
            "yaw_deg": self.yaw_deg,
        }


def primary_camera_name(names: Sequence[str]) -> str:
    """``front`` when the set has it, else its first view."""
    return PRIMARY_CAMERA_NAME if PRIMARY_CAMERA_NAME in names else names[0]


def _number(entry: dict[str, Any], key: str, low: float, high: float) -> float:
    value = entry[key]
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"camera {entry.get('name')!r}: {key} must be a finite number")
    if not low <= float(value) <= high:
        raise ValueError(f"camera {entry.get('name')!r}: {key}={value} is outside [{low}, {high}]")
    return float(value)


def _size(entry: dict[str, Any], key: str) -> int:
    value = entry[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"camera {entry.get('name')!r}: {key} must be an integer pixel count")
    low, high = _SIZE_RANGE
    if not low <= value <= high:
        raise ValueError(f"camera {entry.get('name')!r}: {key}={value} is outside [{low}, {high}]")
    return int(value)


def parse_camera_set(value: Any) -> tuple[CameraSpec, ...]:
    """Validate a declared ``cameras`` list, in order, or raise ``ValueError``.

    Strict on purpose. A camera set decides what the model saw, so a field that
    is misspelt, missing or out of range is refused rather than defaulted: a
    run whose rig differs from what the policy author meant would still produce
    a number, and nothing downstream could tell.
    """
    if not isinstance(value, list) or not value:
        raise ValueError("cameras must be a non-empty list of camera objects")
    if len(value) > MAX_CAMERAS:
        raise ValueError(f"cameras declares {len(value)} views; at most {MAX_CAMERAS} are allowed")
    cameras: list[CameraSpec] = []
    for entry in value:
        if not isinstance(entry, dict):
            raise ValueError("every camera must be a JSON object")
        missing = [key for key in CAMERA_FIELDS if key not in entry]
        unknown = sorted(set(entry) - set(CAMERA_FIELDS))
        if missing or unknown:
            raise ValueError(
                f"camera {entry.get('name')!r}: missing {missing}, unknown {unknown}; "
                f"a camera has exactly {', '.join(CAMERA_FIELDS)}"
            )
        name = entry["name"]
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(f"camera name {name!r} must match {_NAME.pattern}")
        cameras.append(
            CameraSpec(
                name=name,
                width=_size(entry, "width"),
                height=_size(entry, "height"),
                hfov_deg=_number(entry, "hfov_deg", *_HFOV_RANGE),
                height_m=_number(entry, "height_m", *_HEIGHT_RANGE),
                yaw_deg=_number(entry, "yaw_deg", -180.0, 180.0),
            )
        )
    names = [camera.name for camera in cameras]
    if len(set(names)) != len(names):
        raise ValueError(f"camera names must be unique, got {names}")
    return tuple(cameras)
