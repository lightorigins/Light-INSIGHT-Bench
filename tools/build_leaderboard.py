"""Rebuild docs/data/leaderboard-<version>.json from submissions/<version>/.

One file per benchmark version: leaderboard-v2.json is the current board and
leaderboard-v1.json the archived one. Each file is generated, never hand-edited.
Every row traces to one file in submissions/<version>/: a published row, or a
row computed from a verified evidence pack.

    python3 tools/build_leaderboard.py --check   # CI: fail if any file is stale
    python3 tools/build_leaderboard.py --write   # regenerate them
    python3 tools/build_leaderboard.py --write --version v2   # just one

A verified row already in the file is reused when its evidence digest still
matches, so a rebuild does not re-download packs that have not changed.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))

# Below the sys.path line above, which is what makes it importable: this tool
# and verify_submission.py are siblings run as scripts, not a package.
from verify_submission import (
    INSTRUCTION_TYPES,
    SCENE_CLASSES,
    VERSIONS,
    Rejected,
    Version,
    load,
    row_for,
)

ROOT = Path(__file__).resolve().parent.parent
SUBMISSIONS = ROOT / "submissions"
DATA = ROOT / "docs" / "data"

#: The version the site opens on.
CURRENT = "v2"

#: Per-version header fields beyond what Version already states. ``cell_digits`` is
#: the precision the per-type cells were published at, so the page shows them as
#: published: v2 printed whole percents, v1 one decimal.
HEADERS: dict[str, dict[str, Any]] = {
    "v1": {
        "cell_digits": 1,
        "reference": "LightNav-0",
        "note": (
            "Archived. The v1 split: success rate over all 1,097 "
            "episodes, grouped by instruction type and by scene class."
        ),
    },
    "v2": {
        "cell_digits": 0,
        "reference": "LightNav-0.5",
        "note": (
            "Success rate over all 1,026 episodes, grouped by "
            "instruction type and by scene class, with SPL and terminal NE."
        ),
    },
}


def target(version: Version) -> Path:
    return DATA / f"leaderboard-{version.name}.json"


def header(version: Version) -> dict[str, Any]:
    return {
        "benchmark": "INSIGHT-Bench",
        "version": version.name,
        "current": version.name == CURRENT,
        "coordinate": version.coordinate,
        "episodes": version.episodes,
        "scenes": version.scenes,
        "metric": "success rate (%)",
        **HEADERS[version.name],
    }


def cached(previous: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Verified rows from a previous build, keyed by the pack digest they were computed from."""
    return {
        r["evidence_sha256"]: r
        for r in previous.get("rows", [])
        if r.get("provenance") == "evidence-pack" and r.get("evidence_sha256")
    }


def build(version: Version, previous: dict[str, Any], *, refresh: bool) -> dict[str, Any]:
    reuse = {} if refresh else cached(previous)
    rows = []
    for path in sorted((SUBMISSIONS / version.name).glob("*.json")):
        sub = load(path)
        digest = (sub.get("evidence") or {}).get("sha256")
        if digest and digest in reuse:
            rows.append(reuse[digest])
            continue
        with tempfile.TemporaryDirectory() as tmp:
            rows.append(row_for(sub, Path(tmp), version))

    rows.sort(key=lambda r: (-r["avg"], r["method"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i

    doc = header(version)
    doc["updated"] = previous.get("updated", "")
    doc["instruction_types"] = list(INSTRUCTION_TYPES)
    doc["scene_classes"] = list(SCENE_CLASSES)
    doc["rows"] = rows
    if "reproduction" in previous:
        doc["reproduction"] = previous["reproduction"]
    return doc


def render(doc: dict[str, Any]) -> str:
    return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="fail if the committed file is stale")
    mode.add_argument("--write", action="store_true", help="regenerate the file in place")
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="re-verify every evidence pack instead of reusing rows with an unchanged digest",
    )
    ap.add_argument("--updated", help="date stamp to record, e.g. 2026-09-08")
    ap.add_argument(
        "--version",
        choices=sorted(VERSIONS),
        action="append",
        help="only this version (repeatable); default every version",
    )
    args = ap.parse_args(argv)

    status = 0
    for name in args.version or sorted(VERSIONS):
        version = VERSIONS[name]
        path = target(version)
        rel = path.relative_to(ROOT)
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        try:
            doc = build(version, previous, refresh=args.refresh)
        except Rejected as exc:
            print(f"REJECTED {name}: {exc}", file=sys.stderr)
            status = 1
            continue
        # Only a board whose rows moved gets a new date: CI stamps every version
        # on every rebuild, and an archived board must keep the date it froze on.
        if args.updated and doc["rows"] != previous.get("rows"):
            doc["updated"] = args.updated

        text = render(doc)
        if args.check:
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current != text:
                print(
                    f"{rel} is stale: run 'python3 tools/build_leaderboard.py --write'",
                    file=sys.stderr,
                )
                status = 1
            else:
                print(f"{rel} is up to date ({len(doc['rows'])} rows)")
            continue

        path.write_text(text, encoding="utf-8")
        print(f"wrote {rel} ({len(doc['rows'])} rows)")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
