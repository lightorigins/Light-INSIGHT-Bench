# Contributing

Bug reports and questions go to [issues](https://github.com/lightorigins/Light-INSIGHT-Bench/issues). A new leaderboard
row is a pull request under `submissions/v2/`; [guides/submission.md](guides/submission.md) covers it.

## Set up

The checks below need neither Isaac Lab nor a GPU. Run them on **Python 3.11 or newer**: the package itself runs on
3.10, but under 3.10 the strict `mypy` run reports type-stub errors from current numpy that 3.11 does not.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

`src/insight_bench/` is the run side and is installed into Isaac Lab's Python. `policies/` is the model side: it
imports nothing but the standard library, numpy and pillow, must parse under Python 3.8, and never imports
`insight_bench`. The two meet over the four HTTP endpoints described in [policies/README.md](policies/README.md).

## Before you open a pull request

Every one of these must pass. CI on a pull request runs only the submission and leaderboard checks, so run the
rest yourself.

```bash
ruff check . && ruff format --check .
mypy
pytest
python tools/export_schemas.py --check
python tools/refresh_registry_index.py --check
python tools/check_independence.py
python tools/build_leaderboard.py --check
python -m build && python tools/check_independence.py --dist
```

Seven tests in `tests/unit/test_vis.py` execute the report page's JavaScript and need `node` or `bun` on `PATH`;
without one they are skipped, not failed.

`policies/` is checked against its own floor, Python 3.8. This uses [uv](https://docs.astral.sh/uv/), which you
install separately; it fetches a 3.8 interpreter if you do not have one:

```bash
uv run --no-project --python 3.8 python -m compileall -q policies/
```

## Rules

- Never change the bytes behind a published coordinate (`insight-bench-v1@1.0.0`, `insight-bench-v2@1.0.0`).
  Publish a new version and update every SHA-256 pin.
- The wire models in `contracts.py` and their schemas under `src/insight_bench/schemas/` are byte-frozen: a renamed
  field silently changes everyone's scores.
- Add a versioned manifest rather than a benchmark-name conditional in Python.
- Nothing is uploaded or downloaded implicitly.
