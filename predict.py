#!/usr/bin/env python3
"""Predict run vs. pass for ONE game situation, with input validation.

    python predict.py --down 3 --ydstogo 7 --yardline-100 45 --qtr 4 \
        --game-seconds 420 --half-seconds 420 --score-diff -4 \
        --off-timeouts 2 --def-timeouts 3

Trains the situation-only gradient boosting model on the 2016-2023 plays (the
training + validation seasons; the 2024-2025 test seasons are never used) the
first time it runs. Impossible input (a 5th down, a clock that does not match the
quarter, ...) produces a clear error message and exit code 2 instead of a
meaningless answer.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from data import SITUATION_FEATURES, DataError, load_processed, load_seasons  # noqa: E402
from models import make_hgb  # noqa: E402

DEFAULT_PROCESSED = ROOT / "data" / "processed" / "plays_cleaned.csv.gz"
TRAIN_THROUGH_SEASON = 2023


class InputError(ValueError):
    """The requested game situation is impossible or malformed."""


def _number(name: str, value) -> float:
    if value is None:
        raise InputError(f"Missing value for {name}.")
    if isinstance(value, bool):
        raise InputError(f"{name} must be a number, not a true/false value.")
    try:
        x = float(value)
    except (TypeError, ValueError) as err:
        raise InputError(f"{name} must be a number (got {value!r}).") from err
    if not math.isfinite(x):
        raise InputError(f"{name} must be a finite number (got {value!r}).")
    return x


def validate_situation(s: dict) -> dict:
    """Return a cleaned copy of ``s`` or raise InputError explaining the problem."""
    required = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
                "half_seconds_remaining", "score_differential",
                "posteam_timeouts_remaining", "defteam_timeouts_remaining"]
    missing = [k for k in required if k not in s or s[k] is None]
    if missing:
        raise InputError(f"Missing values: {missing}")
    c = {k: _number(k, s[k]) for k in required}

    if c["down"] not in (1, 2, 3):
        raise InputError("down must be 1, 2 or 3 (the model was not trained on 4th downs).")
    if not 1 <= c["yardline_100"] <= 99:
        raise InputError("yardline_100 (yards from the opponent's end zone) must be 1-99.")
    if not 1 <= c["ydstogo"] <= 99 or c["ydstogo"] > c["yardline_100"] + 0.0001:
        raise InputError("ydstogo must be at least 1 and cannot exceed yardline_100.")
    if c["qtr"] not in (1, 2, 3, 4):
        raise InputError("qtr must be 1-4 (overtime is not supported; the model was trained on regulation play).")
    if not 0 <= c["game_seconds_remaining"] <= 3600:
        raise InputError("game_seconds_remaining must be between 0 and 3600.")
    if not 0 <= c["half_seconds_remaining"] <= 1800:
        raise InputError("half_seconds_remaining must be between 0 and 1800.")

    # The two clocks and the quarter describe the same moment, so they must agree.
    q = int(c["qtr"])
    lo, hi = (4 - q) * 900, (5 - q) * 900
    if not lo <= c["game_seconds_remaining"] <= hi:
        raise InputError(f"In quarter {q}, game_seconds_remaining must be between {lo} and {hi}.")
    expected_half = c["game_seconds_remaining"] - 1800 if q <= 2 else c["game_seconds_remaining"]
    if abs(c["half_seconds_remaining"] - expected_half) > 1e-9:
        raise InputError(f"In quarter {q} with {c['game_seconds_remaining']:g} seconds left in the game, "
                         f"half_seconds_remaining must be {expected_half:g}.")

    if not -80 <= c["score_differential"] <= 80:
        raise InputError("score_differential looks unrealistic (expected -80 to 80).")
    for k in ("posteam_timeouts_remaining", "defteam_timeouts_remaining"):
        if c[k] not in (0, 1, 2, 3):
            raise InputError(f"{k} must be 0, 1, 2 or 3.")

    out = {k: int(v) if k in ("down", "qtr") else v for k, v in c.items()}
    out["goal_to_go"] = int(c["yardline_100"] <= c["ydstogo"] + 0.0001)
    out["is_home"] = int(bool(s.get("is_home", 0)))
    return out


def load_training_frame(raw_dir: Path, processed: Path = DEFAULT_PROCESSED) -> pd.DataFrame:
    """Plays from 2016 through 2023: the committed processed table if present, else a download."""
    if processed.exists():
        df, _ = load_processed(processed)
    else:
        df, _ = load_seasons(list(range(2016, TRAIN_THROUGH_SEASON + 1)), raw_dir)
    df = df[df["season"] <= TRAIN_THROUGH_SEASON]
    if df.empty:
        raise DataError("No training plays available.")
    return df


def tuned_params() -> dict:
    """Hyperparameters chosen on the validation season, if results.json exists."""
    path = ROOT / "results" / "results.json"
    try:
        best = json.loads(path.read_text())["tuning"]["best"]["gbm_situation"]
        return {"learning_rate": float(best["learning_rate"]), "max_leaf_nodes": int(best["max_leaf_nodes"])}
    except (OSError, KeyError, ValueError, TypeError):
        return {"learning_rate": 0.1, "max_leaf_nodes": 15}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--down", type=float, required=True)
    ap.add_argument("--ydstogo", type=float, required=True)
    ap.add_argument("--yardline-100", type=float, required=True)
    ap.add_argument("--qtr", type=float, required=True)
    ap.add_argument("--game-seconds", type=float, required=True)
    ap.add_argument("--half-seconds", type=float, required=True)
    ap.add_argument("--score-diff", type=float, required=True)
    ap.add_argument("--off-timeouts", type=float, default=3)
    ap.add_argument("--def-timeouts", type=float, default=3)
    ap.add_argument("--home", action="store_true", help="the offense is the home team")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED)
    args = ap.parse_args(argv)

    try:
        situation = validate_situation({
            "down": args.down, "ydstogo": args.ydstogo, "yardline_100": args.yardline_100,
            "qtr": args.qtr, "game_seconds_remaining": args.game_seconds,
            "half_seconds_remaining": args.half_seconds, "score_differential": args.score_diff,
            "posteam_timeouts_remaining": args.off_timeouts,
            "defteam_timeouts_remaining": args.def_timeouts, "is_home": int(args.home),
        })
    except InputError as err:
        print(f"Invalid input: {err}", file=sys.stderr)
        return 2

    try:
        df = load_training_frame(args.raw_dir, args.processed)
    except DataError as err:
        print(f"Could not load training data: {err}", file=sys.stderr)
        return 1
    model = make_hgb(False, seed=0, **tuned_params()).fit(df, df["is_pass"].to_numpy())
    p = float(model.predict_proba(pd.DataFrame([situation])[SITUATION_FEATURES])[0])
    print(f"P(pass) = {p:.1%}   ->   predicted play: {'PASS' if p >= 0.5 else 'RUN'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
