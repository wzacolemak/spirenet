"""Milestone checkpoints are due when the update count has crossed a multiple, not only when it equals one."""
from __future__ import annotations

import json
from pathlib import Path

from spire.train import maybe_update_best_checkpoint, milestone_index, prune_milestones


def test_milestone_index_counts_crossed_boundaries() -> None:
    assert [milestone_index(u, 500) for u in (0, 1, 499, 500, 501, 999, 1000, 1788)] == [0, 0, 0, 1, 1, 1, 2, 3]
    assert milestone_index(12345, 0) == 0  # off


def test_timed_saves_keep_one_milestone_per_crossing() -> None:
    # the learner saves every 10 minutes, about 73 updates apart: a save lands on an exact multiple almost never
    last, kept = milestone_index(818, 500), []
    for updates in range(818, 2400, 73):
        if milestone_index(updates, 500) > last:
            last = milestone_index(updates, 500)
            kept.append(updates)
    assert kept == [1037, 1548, 2059]
    assert not any(u % 500 == 0 for u in range(818, 2400, 73))  # the old rule would have kept none of them


def test_prune_milestones_keeps_latest_and_preserves_other_files(tmp_path: Path) -> None:
    preserved = ["latest.pt", "best.pt", "pre-scaleup-u231.pt", "crash-u000010.pt"]
    for name in preserved:
        (tmp_path / name).write_bytes(b"keep")
    milestones = [f"u{u:06d}.pt" for u in range(25, 200, 25)]  # 7 files: 25..175
    for name in milestones:
        (tmp_path / name).write_bytes(name.encode("ascii"))

    removed = prune_milestones(tmp_path, 5)
    assert [p.name for p in removed] == ["u000025.pt", "u000050.pt"]
    for name in ("u000025.pt", "u000050.pt"):
        assert not (tmp_path / name).exists()
    for name in milestones[2:] + preserved:
        assert (tmp_path / name).is_file()


def test_maybe_update_best_checkpoint(tmp_path: Path) -> None:
    ckpt = tmp_path / "latest.pt"
    ckpt.write_bytes(b"v1")
    best_pt = tmp_path / "best.pt"
    best_json = tmp_path / "best.json"

    low_outcomes = {
        "IRONCLAD+DEFECT|A10": {"wins": 60, "n": 100},
        "IRONCLAD+SILENT|A5": {"wins": 40, "n": 50},
    }
    assert maybe_update_best_checkpoint(ckpt, low_outcomes, updates=100, samples_seen=1000, min_games=200) is None
    assert not best_pt.exists()

    good_outcomes = {
        "IRONCLAD+DEFECT|A10": {"wins": 60, "n": 120},
        "IRONCLAD+SILENT|A5": {"wins": 63, "n": 70},
        "IRONCLAD+REGENT|A0": {"wins": 19, "n": 20},
    }
    meta1 = maybe_update_best_checkpoint(ckpt, good_outcomes, updates=125, samples_seen=2000, min_games=200)
    assert meta1 is not None
    assert meta1["tier"] == 2
    assert meta1["updates"] == 125
    assert best_pt.read_bytes() == b"v1"
    loaded1 = json.loads(best_json.read_text(encoding="utf-8"))
    assert loaded1["score"] == meta1["score"]

    # Lower score must not replace best.pt
    ckpt.write_bytes(b"v2-worse")
    worse_outcomes = {
        "IRONCLAD+DEFECT|A10": {"wins": 50, "n": 120},
        "IRONCLAD+SILENT|A5": {"wins": 60, "n": 70},
        "IRONCLAD+REGENT|A0": {"wins": 19, "n": 20},
    }
    assert maybe_update_best_checkpoint(ckpt, worse_outcomes, updates=150, samples_seen=2500, min_games=200) is None
    assert best_pt.read_bytes() == b"v1"

    # Higher score replaces atomically
    ckpt.write_bytes(b"v3-better")
    better_outcomes = {
        "IRONCLAD+DEFECT|A10": {"wins": 72, "n": 120},
        "IRONCLAD+SILENT|A5": {"wins": 65, "n": 70},
        "IRONCLAD+REGENT|A0": {"wins": 20, "n": 20},
    }
    meta2 = maybe_update_best_checkpoint(ckpt, better_outcomes, updates=175, samples_seen=3000, min_games=200)
    assert meta2 is not None and meta2["score"] > meta1["score"]
    assert best_pt.read_bytes() == b"v3-better"
    loaded2 = json.loads(best_json.read_text(encoding="utf-8"))
    assert loaded2["updates"] == 175
    assert loaded2["samples_seen"] == 3000
