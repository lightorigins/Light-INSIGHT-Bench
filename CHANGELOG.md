# Changelog

## Unreleased

### A start pose that misses the floor no longer costs the whole episode

The start pose was snapped to the floor with the same window a mid-episode step
uses: 0.25 m up, 0.45 m down. That window exists to keep terrain following on the
current floor while walking, and there is no current floor yet at reset, so on a
start whose annotated height sits further off the surface than one stair riser it
only rejected. The pose was then returned unchanged, with nothing recorded, and
every later ground query took that unresolved height as its reference and missed
too -- so the translation was refused at every step and the camera spent its whole
budget turning on the spot, at a path length of exactly 0.

Two changes. The start pose now falls back to a wider search -- up to
`start_snap_down_m` (3 m) below and `start_snap_up_m` (1 m) above, taking whichever
surface is nearer the annotated height -- but **only after the ordinary step window
has already missed**, so an episode that resolves today resolves to the same height
as before and scores are unaffected. And the attempt is now reported:
`last_start_snap()` on the camera-walk backend, `metadata.start_snap` in the trace
(`step_window`, `widened`, `failed` or `not_attempted`, plus how far `z` moved), and
a log line whenever it is not the ordinary case.

Reading the report needs no migration: a backend that does not implement
`last_start_snap` is still a valid `CameraWalkBackend`, and its traces are byte-for-
byte what they were.

### One run across several cards

`run --shard I/N` (`SHARD=I/N` for the eval scripts) runs the I-th of N disjoint parts of
the suite, whole scene assets at a time, so N cards can share one `--run-dir`. A later
`run --resume` over that directory adopts every scored episode and returns the full result,
so combining needs no separate tool. A shard exits 0 when none of its episodes failed to
execute, labels its partial result with `episode_shard`, and keeps its own
`run-result.shard-I-of-N.json` and logs; the page and the evidence pack are built once, by
the combining run.

### INSIGHT-Bench v2: 1,026 episodes over 208 scenes

A second coordinate, `insight-bench-v2@1.0.0`, pins `insight_bench/v2/episodes.jsonl`
(SHA-256 `9db371d7…`), and a bare `run`, `check-data` and every `scripts/eval_*.sh` now
default to it. The file is v1 with 71 episodes removed and 189 instructions rewritten; the
dataset release lists each change in `insight_bench/v2/corrections.jsonl`. A rewrite
corrects the direction, ordinal or extremum words that did not single the target out from
the start pose (three also rename the object noun); a removal is an episode no such
change could repair. Every other field of every kept record is byte-identical to v1, so the
protocol, rig, budget and success radii do not move -- but the episode set does, and a v2
success rate is not comparable with a v1 one.

`insight-bench-v1@1.0.0` stays registered with its bytes unchanged: pass it by name to
reproduce a v1 number. `guides/scenes.md` now lists the 208 scenes of v2.

### LightNav-0.5

`policies/lightnav05` and `scripts/eval_lightnav05.sh` evaluate
[LightNav-0.5](https://github.com/lightorigins/LightNav-0.5) from its own virtualenv. Every
frame enters the model's history; the model is asked on one decision in `execute_chunk`
(default 3), and the decisions in between execute the next poses of its last plan,
re-expressed in the body frame the executor will have reached.

### The leaderboard is per version, and v2 is the default

`submissions/` is split by benchmark version: `submissions/v2/` holds the seven published
LightNav-0.5 rows (with SPL and NE), and the earlier rows moved, unchanged, to
`submissions/v1/`. `tools/build_leaderboard.py` writes one file per version,
`docs/data/leaderboard-v2.json` and `docs/data/leaderboard-v1.json`, and
`tools/verify_submission.py` scores a pack against the split its directory names. The site
opens on v2, can switch to v1, and shows SPL and NE. A published row may now carry
`adapter` -- a path under `policies/`, or `"coming-soon"` -- and may omit `code`.

The README now describes v2 only; the v1 composition, results, figures and this
repository's v1 measurement are archived in `results/insight-bench-v1.md`.

### Policies that emit several actions per call run again

Uni-NaVid and InternVLA-N1 return several actions at once and the server answers the next steps
from that queue without running the model; on those steps it reports the model's time as
`None`. The client converted every entry of `timings_ms` with `float()`, so the first queued step
raised and every episode of these two policies failed. The client now keeps `None` there, as it
already did for `inference_time_ms`, and a test parses such a reply.

### A submission with an evidence pack can now pass

`tools/verify_submission.py` read a field the verifier's report does not have, so it refused
every evidence pack, including the ones `insight-bench verify` accepts; no evidence-pack row
could have been added. It now reads `valid`, and a test runs a real pack through it. The
`submission` workflow no longer asks a pull request to carry the rebuilt
`docs/data/leaderboard-*.json` -- the `leaderboard` workflow rebuilds it after the merge, as the
submission guide says -- and checks instead that the board builds with the new rows. The site
shows a row's `python` and links its `weights`, which the guide promised.

### Documentation a first-time reader tripped on

A read-through by someone new to the project, following only the public documents, turned up
places where they and the code disagreed. The README now says that a run needs every scene the
suite references, smoke runs included; `check-data` is described as counting every missing scene
and naming the first 20; `SHARD` is documented as not combining with `MAX_EPISODES`; the v1
counts left in the guides are v2's; the evidence check is spelled
`isaaclab.sh -p -m insight_bench verify` like every other command; the site follows a changed
`#v1` in the address bar and resets its sort when the version changes; and `CONTRIBUTING.md`
gives the development install and the checks a pull request must pass. The repository and
dataset names are spelled the way GitHub and the Hub spell them (`Light-INSIGHT-Bench`), which
the Pages address needs; Isaac Lab 2.3.2 is named as the tested release; and comments no longer
cite design records that are not in this tree.

## 0.2.0

The SDK is now one thing: evaluate a navigation model on INSIGHT-Bench in Isaac
Sim, look at the run, and pack it for submission. Everything that served another
purpose was removed rather than kept "just in case", because every extra path
was a thing a reader had to understand before running the one path they wanted.

### The model side moved out of the package

A model is now hosted by `policies/`, a small standalone program with no
dependency on this package: the standard library plus numpy and pillow, parsing
under Python 3.8. That is what makes it installable in a model's own
environment, which is the whole point -- NaVid needs Python 3.8 and torch 2.0,
LightNav-0 needs Python 3.11 and torch 2.10, and Isaac Lab pins torch 2.7. None
of those can share an interpreter.

`insight_bench.policy_server` (FastAPI), `vln_runtime.policy.adapter`
(`VlnPolicyAdapter`, `PolicyDecision`, `PointingOutput`, `WaypointDelta`) and
`vln_runtime.policy.inproc` are gone with it. The HTTP contract on the wire is
unchanged, so a server written against 0.1.0 still works.

### One command per model

`scripts/eval_<model>.sh` starts the model in its own interpreter, waits for it,
runs the evaluation in Isaac Lab's interpreter, renders the page, packs the
evidence and cleans up. Seven models ship with a script; `eval_custom.sh` runs
yours.

### CLI

Six commands: `check-data`, `check-policy`, `run`, `vis`, `pack`, `verify`.
`catalog`, `validate` and `inspect` were removed -- they answered questions
about the registry that a user of one benchmark never asks.

`run` and `check-data` now require `--episodes` and `--scene-root`, because
every published suite needs both and defaulting them only moved the error later.
`run` gained `--max-episodes` for smoke-testing a setup: the result covers part
of the suite and says so in its own adapter metadata, so it cannot be mistaken
for a full measurement. `--adapter` and `--model-id` are gone; a run's model
identity comes from the policy server's `GET /health` and from nowhere else.

`check-data` is new. It reads the episode file, checks it against the digest the
coordinate pins, resolves every episode's scene against the scene root, and
names what is missing -- once per missing asset, not once per episode that
wanted it. It starts no simulator and downloads nothing.

### Benchmarks

The registry holds `insight-bench-v1@1.0.0` and nothing else. The `bench-tiny`
text fixture and the `env-check-sim` coloured-block tier are gone, with their
runners (`deterministic-json-v1`, `isaac-camera-walk-v1`) and the `ModelAdapter`
text protocol they existed for. The only runner is `objnav-http-policy-v1`.

`insight_bench`'s task config now declares its own measures, terminations and
scores instead of importing them from two suites that no longer exist. The term
functions behind them are byte-identical, so scores do not move.

### The report page

`vis` still writes one self-contained offline file, but it says less and shows
more of the run.

The metrics section is gone. It grew to a card per metric key, was cut to six
numbers, and is now removed entirely: a wall of run-level averages is not what
this page is read for, and the two that a reader does want are already in front
of them -- the success rate on the identity line, and every per-cell rate in the
matrix. `run-result.json` is untouched and still records every metric, including
the four the page no longer draws anywhere: `SR@1m/2m/3m`, `spl`,
`distance_to_goal` and the Wilson interval.

The per-suite Groups section is gone too. It restated counting metrics the
episode table already carries.

The episode table follows the layout of an earlier episode
browser: `#`, Episode, Scene, Suite, Result, Instr type, Scene class,
NE (m), Frames, with a counted checkbox multi-select filter on Suite, Result,
Instr type and Scene class, each sitting in its own column header. Every column
sorts in three states -- ascending, descending, back to the run's order -- and
every column can be dragged wider or narrower from its right edge. SPL, Path (m), Stopped and Stop step are no longer
columns. Instruction type and scene class stand where that browser puts a
difficulty column, which on this benchmark reads `LR_towards` on every episode;
the two keys that do vary are also the axes of the radars and the matrix above
the table, so filtering on them is what takes a reader from a matrix cell to the
episodes in it.

Relatedly, a column now needs two distinct *present* values to appear at all.
Counting cells instead of values made a missing entry a value of its own, so a
key every scored episode agreed on looked variable as soon as one episode lacked
it -- which is what any run with an errored episode looks like. That is how the
published run came to show a constant column behind a two-option filter.

Replay now covers the whole run. The cap was 200 episodes, which showed a
replay for under a fifth of a published 1097-episode run and read like missing
data; it is now a page-weight budget of 2000, and that run's page is 5.9 MB
with 1096 replays. The cap warning appears only when the cap applies.

The frame panel no longer draws a marker for the `apos`/`opos` pointing tokens.
The 48x27 grid decode behind it was never checked against a pointing policy
server, so the marker could be confidently wrong; the tokens and `raw_output`
are still shown verbatim, which is what the page can honestly say. Playback
also restarts from the beginning when play is pressed at the end of a replay,
instead of stopping again immediately.

### Packaging

One dependency set (numpy, pillow, pydantic, requests) and a `dev` extra. The
`vln`, `server` and `isaac` extras are gone: this package is installed into
Isaac Lab's interpreter and needs all of it there. `docs/` was removed; the
README is the documentation.

### Unchanged on purpose

`contracts.py`, `schemas/v1/*` and the evidence pack format are byte-compatible
with 0.1.0. A run result or evidence pack produced by either version validates
against the other, which is what lets a leaderboard accept both.
