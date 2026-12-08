"""The leaderboard tools score each submission against the split its directory names."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import build_leaderboard  # noqa: E402
import verify_submission as vs  # noqa: E402


def _write(path: Path, sub: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sub), encoding="utf-8")
    return path


def _published(**extra: object) -> dict:
    metrics = {
        "instruction": {k: 10.0 for k in vs.INSTRUCTION_TYPES},
        "scene": {k: 10.0 for k in vs.SCENE_CLASSES},
        "avg": 10.0,
        "spl": 0.1,
        "ne_m": 4.0,
    }
    return {"method": "M", "provenance": "published", "reference": "r", "metrics": metrics, **extra}


def test_directory_names_the_version(tmp_path: Path) -> None:
    assert vs.version_of(tmp_path / "v2" / "m.json").coordinate == "insight-bench-v2@1.0.0"
    assert vs.version_of(tmp_path / "v1" / "m.json").episodes == 1097
    with pytest.raises(vs.Rejected):
        vs.version_of(tmp_path / "m.json")


def test_label_files_match_their_versions() -> None:
    for version in vs.VERSIONS.values():
        assert len(vs.labels(version)) == version.episodes


def test_published_row_may_omit_code_and_say_coming_soon(tmp_path: Path) -> None:
    sub = vs.load(_write(tmp_path / "v2" / "m.json", _published(adapter="coming-soon")))
    row = vs.row_for(sub, tmp_path, vs.VERSIONS["v2"])
    assert row["code"] is None and row["adapter"] == "coming-soon"
    assert (row["spl"], row["ne_m"]) == (0.1, 4.0)


@pytest.mark.parametrize("adapter", ["../evil", "https://example.com", "coming soon"])
def test_adapter_is_a_policies_path_or_coming_soon(tmp_path: Path, adapter: str) -> None:
    with pytest.raises(vs.Rejected):
        vs.load(_write(tmp_path / "v2" / "m.json", _published(adapter=adapter)))


def test_verified_row_still_needs_code(tmp_path: Path) -> None:
    sub = {"method": "M", "provenance": "evidence-pack", "evidence": {"url": "https://x/y.zip"}}
    with pytest.raises(vs.Rejected, match="code"):
        vs.load(_write(tmp_path / "v2" / "m.json", sub))


def test_v2_run_is_scored_over_1026_episodes() -> None:
    v2 = vs.VERSIONS["v2"]
    label_map = vs.labels(v2)
    episodes = [
        {"episode_id": eid, "status": "ok", "metrics": {"success": 1.0 if i % 2 == 0 else 0.0}}
        for i, eid in enumerate(sorted(label_map))
    ]
    run = {"benchmark_id": "insight-bench-v2", "benchmark_version": "1.0.0", "episodes": episodes}
    assert vs.score(run, label_map, v2)["avg"] == round(100.0 * 513 / 1026, 1)
    with pytest.raises(vs.Rejected, match=r"insight-bench-v2@1\.0\.0"):
        vs.score({**run, "benchmark_id": "insight-bench-v1"}, label_map, v2)


def test_committed_boards_are_current() -> None:
    assert build_leaderboard.main(["--check"]) == 0


def _zip_pack(tmp_path: Path, *, tamper: bool = False) -> tuple[Path, str]:
    import hashlib
    import zipfile

    sys.path.insert(0, str(ROOT / "tests"))
    from insight_bench.evidence import pack_evidence
    from support import write_run_result

    pack_evidence(write_run_result(tmp_path / "result.json"), tmp_path / "pack")
    if tamper:
        target = tmp_path / "pack" / "run-result.json"
        target.write_text(target.read_text(encoding="utf-8") + " ", encoding="utf-8")
    archive = tmp_path / "evidence-pack.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((tmp_path / "pack").rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(tmp_path / "pack").as_posix())
    return archive, hashlib.sha256(archive.read_bytes()).hexdigest()


def _verifier_outcome(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, tamper: bool) -> str:
    import shutil

    archive, digest = _zip_pack(tmp_path, tamper=tamper)

    def fake_fetch(url: str, into: Path) -> str:
        shutil.copyfile(archive, into)
        return digest

    monkeypatch.setattr(vs, "fetch", fake_fetch)
    work = tmp_path / "work"
    work.mkdir()
    sub = {"evidence": {"url": "https://example.org/evidence-pack.zip", "sha256": digest}}
    try:
        vs.verified_metrics(sub, work, vs.VERSIONS["v2"])
    except vs.Rejected as exc:
        return str(exc)
    return "accepted"


def test_a_pack_the_verifier_accepts_is_not_rejected_by_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The fixture run is not a full v2 run, so a later check may still refuse it;
    # what must not happen is the packaged verifier's own acceptance being read
    # as a rejection.
    assert "verify rejected" not in _verifier_outcome(tmp_path, monkeypatch, tamper=False)


def test_a_tampered_pack_is_rejected_by_the_verifier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert "verify rejected" in _verifier_outcome(tmp_path, monkeypatch, tamper=True)
