"""Tests for apps/backfill_eval.py: it fills in exactly the evaluation graphs a run lacks."""

import importlib.util
from pathlib import Path

from so101ik.training import eval_summary

APP = Path(__file__).resolve().parent.parent / "apps" / "backfill_eval.py"


def load_app():
    """Import the app script as a module (apps/ isn't a package)."""
    spec = importlib.util.spec_from_file_location("backfill_eval", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def test_backfill_knows_every_graph_the_evaluation_makes():
    """SUMMARY_KEYS lists exactly eval_summary's keys, so no new graph is silently skipped."""
    app = load_app()
    row = {
        "target_x": 0.2,
        "reached": True,
        "held": True,
        "final_pos_mm": 1.0,
        "flips_per_s": 0.0,
        "hand_swing_mm": 0.1,
        "time_to_reach_s": 1.0,
        "time_to_settle_s": 1.0,
    }

    assert set(app.SUMMARY_KEYS) == set(eval_summary([row]))


def test_missing_tags_skips_graphs_already_logged_near_the_step():
    """A graph logged at the checkpoint's step, or a rollout after it, isn't computed again."""
    app = load_app()
    step = 100_000_000
    logged = {
        "eval/held_pct": [step + 30_000],               # the run's own log, end of that rollout
        "eval_voxel/held_pct": [step],                  # an earlier backfill
        "eval/hand_swing_mm": [step - 2_000_000],       # only at the previous checkpoint
    }

    missing = app.missing_tags(step, logged)

    assert "eval/held_pct" not in missing
    assert "eval_voxel/held_pct" not in missing
    assert "eval/hand_swing_mm" in missing
    assert "eval_voxel/reached_behind_pct" in missing
