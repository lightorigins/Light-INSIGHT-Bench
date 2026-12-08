from __future__ import annotations

import pytest
import requests

from insight_bench.vln_runtime.policy.client import PolicyResponse, _raise_for_status_with_body


def test_raise_for_status_with_body_includes_fastapi_detail() -> None:
    request = requests.Request("POST", "http://127.0.0.1:18081/reset").prepare()
    response = requests.Response()
    response.status_code = 422
    response.url = request.url
    response.request = request
    response._content = b'{"detail":[{"loc":["body","instruction"],"msg":"Field required"}]}'

    with pytest.raises(requests.HTTPError) as exc_info:
        _raise_for_status_with_body(response)

    message = str(exc_info.value)
    assert "POST http://127.0.0.1:18081/reset failed with HTTP 422" in message
    assert "instruction" in message
    assert "Field required" in message


class _RecordingSession:
    """Stands in for ``requests.Session``: records the /act body, answers a stop."""

    def __init__(self) -> None:
        self.posted: list[dict] = []

    def post(self, url: str, json: dict, timeout: float) -> requests.Response:
        self.posted.append(json)
        response = requests.Response()
        response.status_code = 200
        response._content = b'{"success": true, "action_name": "stop"}'
        return response


def _client() -> tuple[object, _RecordingSession]:
    from insight_bench.vln_runtime.policy.client import LocalVlnPolicyClient

    client = LocalVlnPolicyClient("http://127.0.0.1:1")
    session = _RecordingSession()
    client._session = session  # type: ignore[assignment]
    return client, session


def test_act_without_views_sends_the_v1_request_unchanged() -> None:
    import numpy as np

    from insight_bench.vln_runtime.policy.client import encode_rgb_jpeg

    client, session = _client()
    frame = np.full((27, 48, 3), 77, np.uint8)
    client.act(frame, episode_id="ep", frame_id=3)  # type: ignore[attr-defined]
    (payload,) = session.posted
    assert set(payload) == {"episode_id", "frame_id", "timestamp_ms", "image_jpeg_b64"}
    import base64

    assert base64.b64decode(payload["image_jpeg_b64"]) == encode_rgb_jpeg(frame, quality=85)


def test_act_with_views_sends_every_view_and_the_primary_as_the_single_frame() -> None:
    import numpy as np

    client, session = _client()
    views = {
        name: np.full((40, 40, 3), shade, np.uint8)
        for name, shade in (("front", 10), ("right", 20), ("back", 30), ("left", 40))
    }
    client.act(views["front"], episode_id="ep", frame_id=0, views=views)  # type: ignore[attr-defined]
    (payload,) = session.posted
    assert list(payload["images_jpeg_b64"]) == ["front", "right", "back", "left"]
    assert payload["image_jpeg_b64"] == payload["images_jpeg_b64"]["front"]

    client, session = _client()
    no_front = {"left": views["left"], "right": views["right"]}
    client.act(no_front["left"], episode_id="ep", frame_id=0, views=no_front)  # type: ignore[attr-defined]
    (payload,) = session.posted
    assert payload["image_jpeg_b64"] == payload["images_jpeg_b64"]["left"]


def test_a_step_released_from_the_action_queue_parses_with_its_none_timing() -> None:
    # A policy that emits several actions per call (Uni-NaVid, InternVLA-N1) answers
    # the next steps from its queue without running the model, and the server then
    # reports the model's time as None (policies/insight_policy/server.py). Parsing
    # that reply used to raise, which failed every episode of those policies.
    payload = {
        "success": True,
        "episode_id": "ep-0",
        "frame_id": 3,
        "action_name": "MOVE_FORWARD",
        "inference_time_ms": None,
        "timings_ms": {"inference_total_ms": None, "act_total_ms": 0.4},
    }

    response = PolicyResponse.from_dict(payload)

    assert response.inference_time_ms is None
    assert response.timings_ms == {"inference_total_ms": None, "act_total_ms": 0.4}
