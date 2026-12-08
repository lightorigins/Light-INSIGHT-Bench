"""SimpleVLN's wrapper: the reply grammar, the primitive queue and the prompt's frames.

vLLM is not started here: ``_start_vllm`` is replaced by a scripted completion
function, so every test sees exactly the messages the model would have been sent
and answers with upstream-style text. One test drives the policy through the
server's own ``PolicyHost`` to check "one primitive per decision" on the wire.
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "policies"))

from simplevln.policy import (  # noqa: E402
    FORWARD,
    LEFT,
    RIGHT,
    STOP,
    SimpleVLNPolicy,
    expand,
    jpeg_url,
    parse_sub_action,
    request_seed,
    uniform_sample_with_ends,
)

from insight_policy.server import PolicyHost  # noqa: E402


def test_a_sub_action_parses_to_an_action_and_an_amount() -> None:
    assert parse_sub_action("<answer>Move forward 75 cm</answer>") == (FORWARD, 75.0)
    assert parse_sub_action("turn left 30 degrees") == (LEFT, 30.0)
    assert parse_sub_action("turn right") == (RIGHT, 15)  # upstream's default amount
    assert parse_sub_action("move forward") == (FORWARD, 25.0)
    assert parse_sub_action("Stop") == (STOP, None)
    assert parse_sub_action("look around") == (None, None)


def test_the_first_two_sub_actions_expand_into_at_most_3_primitives_each() -> None:
    rng = random.Random(0)
    reply = "move forward 100 cm, turn left 45 degrees, turn right 15 degrees"
    # 100 cm is four steps, capped at 3; the third sub-action is never read.
    assert expand(reply, rng) == ([FORWARD] * 3 + [LEFT] * 3, 0)
    assert expand("<think>a door</think>turn right 30 degrees, stop", rng) == (
        [RIGHT, RIGHT, STOP],
        0,
    )
    assert expand("turn left 20 degrees", rng) == ([LEFT], 0)  # round(20 / 15) == 1


def test_a_reply_that_yields_nothing_becomes_one_random_move() -> None:
    for reply in ("look around", "move forward 0 cm"):
        queue, fallbacks = expand(reply, random.Random(1))
        assert fallbacks == 1 and len(queue) == 1 and queue[0] in (FORWARD, LEFT, RIGHT)


def test_history_is_sampled_uniformly_with_both_ends_kept() -> None:
    assert uniform_sample_with_ends(list(range(20)), 8) == [0, 3, 5, 8, 11, 14, 16, 19]
    assert uniform_sample_with_ends([1, 2, 3], 8) == [1, 2, 3]


def _frame(index: int) -> np.ndarray:
    """A frame whose JPEG differs from every other index's."""
    return np.full((270, 480, 3), (index * 9) % 256, dtype=np.uint8)


def _url(index: int) -> str:
    return jpeg_url(Image.fromarray(_frame(index)))


def _images(messages: list[dict[str, Any]]) -> list[str]:
    return [c["image_url"]["url"] for c in messages[1]["content"] if c["type"] == "image_url"]


class _Model:
    """Scripted replies; records every request."""

    def __init__(self, replies: list[str], default: str = "move forward 25 cm") -> None:
        self.replies = list(replies)
        self.default = default
        self.calls: list[tuple[list[dict[str, Any]], int | None]] = []

    def __call__(self, messages: list[dict[str, Any]], seed: int | None) -> str:
        self.calls.append((messages, seed))
        return self.replies.pop(0) if self.replies else self.default


@pytest.fixture
def make_policy(monkeypatch: pytest.MonkeyPatch) -> Any:
    def build(replies: list[str], **options: Any) -> tuple[SimpleVLNPolicy, _Model]:
        model = _Model(replies)
        monkeypatch.setattr(SimpleVLNPolicy, "_start_vllm", lambda self: model)
        policy = SimpleVLNPolicy("ckpt", warmup=False, **options)
        policy.reset("go to the chair")
        return policy, model

    return build


def test_each_decision_executes_one_primitive_and_the_model_is_asked_when_the_queue_is_empty(
    make_policy: Any,
) -> None:
    policy, model = make_policy(["move forward 50 cm, turn left 15 degrees"])
    steps = [policy.act(_frame(i)) for i in range(4)]
    assert [s.primitive_names for s in steps] == [("forward",), ("forward",), ("left",)] + [
        ("forward",)
    ]
    assert [s.extras["model_called"] for s in steps] == [True, False, False, True]
    assert len(model.calls) == 2
    assert steps[0].raw_output == "move forward 50 cm, turn left 15 degrees"
    assert steps[0].extras["expanded"] == ["forward", "forward", "left"]
    assert steps[1].raw_output == "" and steps[1].extras["queued_before"] == 2


def test_a_queued_stop_ends_the_episode_after_the_moves_before_it(make_policy: Any) -> None:
    policy, _ = make_policy(["move forward 25 cm, stop"])
    assert policy.act(_frame(0)).primitive_names == ("forward",)
    step = policy.act(_frame(1))
    assert step.stop_requested and not step.primitive_names


def test_on_the_wire_every_act_releases_one_primitive_of_the_upstream_size(
    make_policy: Any,
) -> None:
    policy, model = make_policy(["turn right 45 degrees, move forward 75 cm", "stop"])
    host = PolicyHost(policy)
    host.reset("go to the chair", episode_id="e1")
    replies = [host.act(_frame(i), frame_id=i, episode_id="e1") for i in range(7)]
    rows = [r["waypoint"]["waypoints"] for r in replies[:6]]
    assert all(len(r) == 1 for r in rows)
    assert [round(math.degrees(r[0]["yaw_rad"])) for r in rows[:3]] == [-15, -15, -15]
    assert [r[0]["forward_m"] for r in rows[3:]] == [0.25, 0.25, 0.25]
    # The server queue never holds a second primitive, so the policy sees every frame.
    assert all(r["extra"]["source"] == "inference" for r in replies)
    assert replies[6]["action_name"] == "stop"
    assert len(model.calls) == 2


def test_the_prompt_holds_eight_sampled_history_frames_and_the_current_one(
    make_policy: Any,
) -> None:
    policy, model = make_policy([])  # one primitive per reply: the model sees every frame
    for i in range(12):
        policy.act(_frame(i))
    first, last = _images(model.calls[0][0]), _images(model.calls[-1][0])
    # Decision 1 has no history yet: the current frame stands in for it.
    assert first == [_url(0), _url(0)]
    assert last == [_url(i) for i in uniform_sample_with_ends(list(range(11)), 8)] + [_url(11)]
    assert model.calls[-1][0][1]["content"][-1]["text"].startswith(
        " Your assigned task is: 'go to the chair'."
    )


def test_the_history_is_capped_at_max_history(make_policy: Any) -> None:
    policy, model = make_policy([], max_history=5)
    for i in range(9):
        policy.act(_frame(i))
    assert _images(model.calls[-1][0]) == [_url(i) for i in (4, 5, 6, 7)] + [_url(8)]


def test_requests_are_seeded_per_decision_unless_turned_off(make_policy: Any) -> None:
    policy, model = make_policy(["move forward 50 cm"])
    for i in range(3):
        policy.act(_frame(i))
    seeds = [seed for _, seed in model.calls]
    assert seeds == [request_seed("go to the chair", n, 20261021) for n in (1, 3)]
    policy, model = make_policy([], request_seed=False)
    policy.act(_frame(0))
    assert model.calls[0][1] is None


def test_reset_drops_a_half_spent_queue_and_the_history(make_policy: Any) -> None:
    policy, model = make_policy(["move forward 75 cm"])
    policy.act(_frame(0))
    policy.reset("next episode")
    policy.act(_frame(5))
    assert len(model.calls) == 2
    assert _images(model.calls[1][0]) == [_url(5), _url(5)]


def test_warmup_sends_one_grey_frame_before_the_first_episode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _Model([])
    monkeypatch.setattr(SimpleVLNPolicy, "_start_vllm", lambda self: model)
    SimpleVLNPolicy("ckpt")
    ((messages, seed),) = model.calls
    assert seed == 20261021 and len(_images(messages)) == 2
    assert "'Walk forward.'" in messages[1]["content"][-1]["text"]


def test_no_child_is_not_healthy(make_policy: Any) -> None:
    policy, _ = make_policy([])
    assert policy.healthy() is False
    policy.close()  # nothing to stop
