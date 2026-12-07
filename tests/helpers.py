"""Shared helpers: a synthetic play-by-play generator that mimics the real file layout.

The synthetic data deliberately includes the messy rows found in the real data
(punts, penalty-nullified plays, kneel-downs, playoff games, overtime, 4th downs)
so the cleaning code is exercised end to end without any network access.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from data import USECOLS  # noqa: E402


def make_season(season: int, n_games: int = 60, plays_per_game: int = 70, seed: int = 0) -> pd.DataFrame:
    """Synthetic season. Pass probability is driven mainly by ``ydstogo``.

    Because ``ydstogo`` is by construction the dominant signal, any correct
    feature-importance code must rank it first.
    """
    rng = np.random.default_rng(seed + season)
    rows = []
    for g in range(n_games):
        game_id = f"{season}_{g:03d}_AAA_BBB"
        home = rng.choice(["home", "away"])
        for _ in range(plays_per_game):
            qtr = int(rng.choice([1, 2, 3, 4], p=[0.24, 0.26, 0.24, 0.26]))
            game_sec = int(rng.integers((4 - qtr) * 900, (5 - qtr) * 900 + 1))
            half_sec = game_sec - 1800 if qtr <= 2 else game_sec
            down = int(rng.choice([1, 2, 3, 4], p=[0.38, 0.30, 0.22, 0.10]))
            yardline = int(rng.integers(1, 100))
            ydstogo = int(min(yardline, rng.integers(1, 16)))
            score = int(rng.integers(-21, 22))
            shotgun = int(rng.random() < 0.5)
            p_pass = 1 / (1 + np.exp(-0.9 * (ydstogo - 6) - 0.02 * (-score) + 0.3 * shotgun))
            kind = rng.random()
            if kind < 0.05:
                play_type, scramble = "punt", 0
            elif kind < 0.08:
                play_type, scramble = "no_play", int(rng.random() < 0.5)  # penalty-nullified
            elif kind < 0.10:
                play_type, scramble = "qb_kneel", 0
            elif rng.random() < p_pass:
                play_type, scramble = "pass", 0
            else:
                play_type, scramble = "run", int(rng.random() < 0.05)  # scrambles are tagged "run"
            season_type = "POST" if g >= n_games - 3 else "REG"
            if rng.random() < 0.01:  # a few overtime plays
                qtr, game_sec, half_sec = 5, int(rng.integers(1, 601)), None
                half_sec = game_sec
            rows.append({
                "game_id": game_id, "season": season, "week": 1 + g % 17, "season_type": season_type,
                "play_type": play_type, "qb_scramble": scramble, "posteam": "AAA", "posteam_type": home,
                "down": down, "ydstogo": ydstogo, "yardline_100": yardline, "qtr": qtr,
                "game_seconds_remaining": game_sec, "half_seconds_remaining": half_sec,
                "score_differential": score,
                "posteam_timeouts_remaining": int(rng.integers(0, 4)),
                "defteam_timeouts_remaining": int(rng.integers(0, 4)),
                "goal_to_go": int(yardline <= ydstogo), "shotgun": shotgun,
                "no_huddle": int(rng.random() < 0.1),
            })
    return pd.DataFrame(rows)[USECOLS]


def write_season(df: pd.DataFrame, raw_dir: Path, season: int) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"play_by_play_{season}.csv.gz"
    df.to_csv(path, index=False, compression="gzip")
    return path
