"""SimpleVLN on INSIGHT-Bench.

SimpleVLN (https://github.com/simplevln/SimpleVLN, arXiv 2610.23203) is a native
multimodal LLM that answers in words -- "move forward 75 cm, turn left 30 degrees"
-- and is served by vLLM through its OpenAI-compatible API. This policy starts that
server as a child process, in the model's own virtualenv, and keeps the decision
loop of upstream's ``SimpleVLN_Agent.act`` (``eval/vln/eval.py`` at 89b72a5):

* every frame the simulator renders enters the history;
* when no move is left over, the model is asked: up to 8 history frames sampled
  uniformly with both ends kept, then the current frame, then the instruction;
* the first two sub-actions of its reply are expanded into at most 3 primitives
  each -- forward 0.25 m, turn 15 deg, or stop -- and queued;
* each decision executes exactly one queued primitive; the model is asked again
  only once the queue is empty. A reply that does not parse becomes one random
  forward/left/right, as upstream;
* a queued stop ends the episode.

Upstream's rotation early stop reads the ground-truth distance to the goal, which
a policy cannot have, and is not used.

Build the environment with ``scripts/setup_simplevln_env.sh`` (Python 3.11,
vLLM 0.18.0), download the weights, then:

    MODEL_PATH=/path/to/SimpleVLN_Qwen35_9B_RL bash scripts/eval_simplevln.sh

The published INSIGHT-Bench run used ``honglyhly/SimpleVLN_Qwen35_9B_RL``. The
other SimpleVLN checkpoints load the same way; ``/health`` still reports this
``model_id``, so pass a different one only for your own comparison.

Sampling is upstream's (temperature 0.3, top_p 0.95, 512 tokens). Each request
also carries a seed derived from ``seed``, the instruction and the decision
number, and the random fallback is seeded per episode the same way, so a run is
repeatable on the same card and vLLM build. ``--opt request_seed=false`` sends no
seed, as upstream does.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Optional, Sequence

from insight_policy import Policy, Step

UPSTREAM_COMMIT = "89b72a59c8f7feb805c0918e43dd5bfbdd7c48cc"

# Upstream's action grammar: the size of one primitive, and how a reply expands.
FORWARD_M = 0.25
TURN_DEG = 15
HISTORY_FRAMES = 8
SELECT_SUB_ACTIONS = 2
MAX_REPEAT = 3
STOP, FORWARD, LEFT, RIGHT = 0, 1, 2, 3
PRIMITIVE_NAME = {FORWARD: "forward", LEFT: "left", RIGHT: "right"}

SYSTEM_PROMPT = "You are a visual language navigation model."
PROMPT_TAIL = (
    " Your assigned task is: '{}'. Analyze this series of images to decide your next move, "
    "which could involve turning left or right by a specific degree or moving forward a "
    "certain distance."
)
SERVED_NAME = "simplevln"
# The benchmark rig's frame, used for the warm-up request.
WARMUP_SIZE = (480, 270)

Complete = Callable[[List[Dict[str, Any]], Optional[int]], str]


def parse_sub_action(text: str) -> tuple[int | None, float | None]:
    """Upstream ``extract_result``: (action, amount) or (None, None)."""
    found = re.search(r"<answer>(.*?)</answer>", text)
    text = (found.group(1) if found else text).strip().lower()
    number = re.search(r"-?\d+", text)
    for word, action, default in (
        ("stop", STOP, None),
        ("forward", FORWARD, FORWARD_M * 100),
        ("left", LEFT, TURN_DEG),
        ("right", RIGHT, TURN_DEG),
    ):
        if word in text:
            if action == STOP:
                return STOP, None
            return action, float(number.group()) if number else default
    return None, None


def expand(output: str, rng: random.Random) -> tuple[list[int], int]:
    """Upstream's queue expansion of one reply: (primitives, random fallbacks)."""
    output = re.sub(r"<think>.*?</think>", "", output, flags=re.DOTALL).strip()
    queue: list[int] = []
    fallbacks = 0
    for text in output.split(", ")[:SELECT_SUB_ACTIONS]:
        action, amount = parse_sub_action(text)
        if action == STOP:
            queue.append(STOP)
        elif action is not None:
            unit = FORWARD_M * 100 if action == FORWARD else TURN_DEG
            queue.extend([action] * min(MAX_REPEAT, round(amount / unit)))
        if action is None or not queue:
            queue.append(rng.randint(FORWARD, RIGHT))
            fallbacks += 1
    return queue, fallbacks


def uniform_sample_with_ends(items: Sequence[Any], n: int) -> list[Any]:
    if len(items) <= n:
        return list(items)
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def jpeg_url(image: Any) -> str:
    """A PIL image as the data URL upstream sends (PIL's default JPEG quality)."""
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def build_messages(frames: Sequence[str], instruction: str) -> list[dict[str, Any]]:
    """Upstream's prompt. ``frames`` are data URLs, oldest first, the current one last."""
    history = frames[:-1] if len(frames) > 1 else frames[-1:]
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": "Imagine you are a robot programmed for navigation tasks. "
            "You have been given a video of historical observations",
        }
    ]
    content += [
        {"type": "image_url", "image_url": {"url": url}}
        for url in uniform_sample_with_ends(history, HISTORY_FRAMES)
    ]
    content.append({"type": "text", "text": "and an image of the current observation"})
    content.append({"type": "image_url", "image_url": {"url": frames[-1]}})
    content.append({"type": "text", "text": PROMPT_TAIL.format(instruction)})
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": content},
    ]


def request_seed(instruction: str, seq: int, base_seed: int | None) -> int | None:
    if base_seed is None:  # upstream sends no seed
        return None
    digest = hashlib.sha256(f"{base_seed}:{seq}:{instruction}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % (2**31)


def _post_json(url: str, payload: dict[str, Any], *, timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    # A localhost URL built from --opt child_port; never user-supplied.
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


class SimpleVLNPolicy(Policy):
    model_id: ClassVar[str] = "honglyhly/SimpleVLN_Qwen35_9B_RL"  # Hugging Face

    defaults: ClassVar[dict[str, Any]] = {
        # One primitive is upstream's 0.25 m or 15 deg, released one per decision.
        "forward_m": FORWARD_M,
        "turn_deg": float(TURN_DEG),
        "queue_feed_frames": False,
        "on_empty": "forward",
        # The benchmark rig is fed as rendered: no crop, no resize.
        # The vLLM child. Empty vllm_bin means the `vllm` next to this interpreter.
        "vllm_bin": "",
        "child_port": 22001,
        "gpu_memory_utilization": 0.45,
        "max_model_len": 32768,
        "child_startup_timeout_s": 1800.0,
        "child_stop_timeout_s": 30.0,
        # vLLM's ZMQ ipc socket path must fit in 107 bytes, so the child's TMPDIR
        # is kept short whatever this process was given.
        "child_tmpdir": "/tmp/svln",
        "request_timeout_s": 600.0,
        # Upstream sampling.
        "temperature": 0.3,
        "top_p": 0.95,
        "max_tokens": 512,
        # vLLM's --seed, and the base of every per-request seed.
        "seed": 20261021,
        "request_seed": True,
        # Frames kept per episode; the prompt samples 8 of them.
        "max_history": 200,
        # One request on a grey frame before /health answers: vLLM's first
        # multimodal request compiles and allocates, and outlasts a decision.
        "warmup": True,
    }

    def __init__(self, model_path: str, **options: Any) -> None:
        super().__init__(model_path, **options)
        self.base_seed: int | None = self.opt_int("seed") if self.opt_bool("request_seed") else None
        self.max_history = self.opt_int("max_history")
        self._proc: subprocess.Popen | None = None
        self._base = f"http://127.0.0.1:{self.opt_int('child_port')}"
        self.frames: list[str] = []
        self.pending: list[int] = []
        self.instruction = ""
        self.step = 0
        self.rng = random.Random()
        self.complete: Complete = self._start_vllm()
        if self.opt_bool("warmup"):
            self._warmup()

    # ---- the vLLM child ----------------------------------------------------------

    def _vllm_command(self) -> list[str]:
        vllm_bin = self.opt_str("vllm_bin") or str(Path(sys.executable).parent / "vllm")
        if not os.access(vllm_bin, os.X_OK):
            raise ValueError(f"vLLM executable not found: {vllm_bin}; set --opt vllm_bin=")
        return [
            vllm_bin, "serve", str(Path(self.model_path).resolve()),
            "--served-model-name", SERVED_NAME,
            "--host", "127.0.0.1", "--port", str(self.opt_int("child_port")),
            "--gpu-memory-utilization", str(self.opt_float("gpu_memory_utilization")),
            "--max-model-len", str(self.opt_int("max_model_len")),
            "--seed", str(self.opt_int("seed")),
        ]  # fmt: skip

    def _child_environment(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            PATH=os.pathsep.join([str(Path(sys.executable).parent), env.get("PATH", "")]),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HUB_OFFLINE="1",
            VLLM_USE_MODELSCOPE="false",
            TMPDIR=self.opt_str("child_tmpdir"),
        )
        Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
        return env

    def _start_vllm(self) -> Complete:
        command = self._vllm_command()
        print(json.dumps({"event": "vllm_start", "command": command}), file=sys.stderr, flush=True)
        # Fixed argv, no shell: the vLLM of this same virtualenv.
        self._proc = subprocess.Popen(command, env=self._child_environment())
        deadline = time.monotonic() + self.opt_float("child_startup_timeout_s")
        while not self._child_answers(timeout=5.0):
            if self._proc.poll() is not None:
                raise RuntimeError(f"vllm exited with {self._proc.returncode} before it was ready")
            if time.monotonic() > deadline:
                self.close()
                raise RuntimeError(
                    f"vllm did not answer within {self.opt_float('child_startup_timeout_s')}s"
                )
            time.sleep(5)

        url = self._base + "/v1/chat/completions"

        def complete(messages: list[dict[str, Any]], seed: int | None) -> str:
            payload: dict[str, Any] = {
                "messages": messages,
                "model": SERVED_NAME,
                "max_completion_tokens": self.opt_int("max_tokens"),
                "temperature": self.opt_float("temperature"),
                "top_p": self.opt_float("top_p"),
            }
            if seed is not None:
                payload["seed"] = seed
            reply = _post_json(url, payload, timeout=self.opt_float("request_timeout_s"))
            return reply["choices"][0]["message"].get("content") or ""

        return complete

    def _warmup(self) -> None:
        from PIL import Image

        image = Image.new("RGB", WARMUP_SIZE, (127, 127, 127))
        try:
            # Seeded on its own; no episode state is touched.
            self.complete(build_messages([jpeg_url(image)], "Walk forward."), self.base_seed)
        except BaseException:
            self.close()
            raise

    def _child_answers(self, *, timeout: float) -> bool:
        try:
            with urllib.request.urlopen(self._base + "/health", timeout=timeout) as response:
                return response.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def healthy(self) -> bool:
        """False once the vLLM child is gone or stops answering."""
        if self._proc is None or self._proc.poll() is not None:
            return False
        return self._child_answers(timeout=2.0)

    def close(self) -> None:
        """Stop the vLLM child, so the next run can have its port and its GPU memory."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=self.opt_float("child_stop_timeout_s"))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    # ---- the episode -------------------------------------------------------------

    def reset(self, instruction: str) -> None:
        self.instruction = instruction
        self.frames = []
        self.pending = []
        self.step = 0
        # Seeded per episode like the requests; unseeded when request_seed is off.
        self.rng = random.Random(request_seed(instruction, 0, self.base_seed))

    def act(self, rgb: Any) -> Step:
        from PIL import Image

        self.step += 1
        self.frames.append(jpeg_url(Image.fromarray(rgb).convert("RGB")))
        del self.frames[: -self.max_history]
        extras: dict[str, Any] = {"queued_before": len(self.pending)}
        raw = ""
        if not self.pending:
            seed = request_seed(self.instruction, self.step, self.base_seed)
            start = time.perf_counter()
            raw = self.complete(build_messages(self.frames, self.instruction), seed)
            self.pending, fallbacks = expand(raw, self.rng)
            extras.update(
                model_called=True,
                expanded=[PRIMITIVE_NAME.get(p, "stop") for p in self.pending],
                random_fallbacks=fallbacks,
                request_seed=seed,
                history_frames=len(self.frames),
                model_ms=(time.perf_counter() - start) * 1000.0,
            )
        else:
            extras["model_called"] = False
        primitive = self.pending.pop(0)
        if primitive == STOP:
            return Step.stop(raw_output=raw, extras=extras)
        return Step.primitives([PRIMITIVE_NAME[primitive]], raw_output=raw, extras=extras)

    def finish(self) -> None:
        # The weights stay loaded in the child for the next episode.
        self.frames = []
        self.pending = []

    def describe(self) -> dict[str, Any]:
        return {
            "upstream_commit": UPSTREAM_COMMIT,
            "checkpoint": Path(self.model_path).name,
            "server": "vllm",
            "child_port": self.opt_int("child_port"),
            "history_frames": HISTORY_FRAMES,
            "max_history": self.max_history,
            "sampling": {
                "temperature": self.opt_float("temperature"),
                "top_p": self.opt_float("top_p"),
                "max_tokens": self.opt_int("max_tokens"),
            },
            "base_seed": self.base_seed,
            "early_rotation_stop": "not used (upstream reads ground-truth distance)",
        }
