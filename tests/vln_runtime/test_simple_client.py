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
