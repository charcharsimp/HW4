"""Unit tests for data cleaning, baselines, metrics and input validation.

Run:  python -m unittest discover -s tests -v
No network access or downloaded data is needed.
"""
import gzip
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import data  # noqa: E402
import evaluate  # noqa: E402
import models  # noqa: E402
from predict import InputError, validate_situation  # noqa: E402


def make_raw(**overrides) -> pd.DataFrame:
    """A tiny raw play-by-play frame with one row per interesting case."""
    rows = [
        # 0: ordinary 1st-down run
        dict(play_type="run", down=1, qb_scramble=0, season_type="REG"),
        # 1: ordinary 2nd-down pass
        dict(play_type="pass", down=2, qb_scramble=0, season_type="REG"),
        # 2: scramble (call was a pass even though the play is tagged a run)
        dict(play_type="run", down=3, qb_scramble=1, season_type="REG"),
        # 3: 4th down -> excluded
        dict(play_type="pass", down=4, qb_scramble=0, season_type="REG"),
        # 4: punt -> excluded
        dict(play_type="punt", down=4, qb_scramble=0, season_type="REG"),
        # 5: QB kneel -> excluded
        dict(play_type="qb_kneel", down=1, qb_scramble=0, season_type="REG"),
        # 6: playoff game -> excluded
        dict(play_type="pass", down=1, qb_scramble=0, season_type="POST"),
        # 7: missing a required feature -> dropped
        dict(play_type="pass", down=1, qb_scramble=0, season_type="REG", ydstogo=np.nan),
    ]
    base = dict(game_id="g1", season=2023, week=1, posteam="KC", posteam_type="home",
                ydstogo=10, yardline_100=60, qtr=2, game_seconds_remaining=2000,
                half_seconds_remaining=200, score_differential=3,
                posteam_timeouts_remaining=3, defteam_timeouts_remaining=3,
                goal_to_go=0, shotgun=1, no_huddle=0)
    df = pd.DataFrame([{**base, **r} for r in rows])
    for k, v in overrides.items():
        df[k] = v
    return df


class CleaningTests(unittest.TestCase):
    def test_filters_and_label(self):
        cleaned, report = data.clean_pbp(make_raw())
        self.assertEqual(len(cleaned), 3)  # rows 0, 1, 2 survive
        self.assertEqual(cleaned["is_pass"].tolist(), [0, 1, 1])  # scramble counts as a pass
        self.assertEqual(report["rows_raw"], 8)
        self.assertEqual(report["dropped_missing_values"], 1)
        self.assertEqual(report["rows_final"], 3)

    def test_no_label_leak_into_features(self):
        cleaned, _ = data.clean_pbp(make_raw())
        for forbidden in ("is_pass", "play_type", "qb_scramble"):
            self.assertNotIn(forbidden, data.SITUATION_FEATURES + data.FORMATION_FEATURES)
        self.assertIn("is_pass", cleaned.columns)

    def test_missing_columns_raise_data_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "play_by_play_1999.csv.gz"
            pd.DataFrame({"game_id": ["a"], "season": [1999]}).to_csv(path, index=False, compression="gzip")
            with self.assertRaises(data.DataError):
                data.load_season(path)

    def test_corrupt_gzip_is_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.csv.gz"
            bad.write_bytes(b"this is not gzip")
            self.assertFalse(data._is_valid_gzip(bad))
            good = Path(tmp) / "good.csv.gz"
            with gzip.open(good, "wb") as fh:
                fh.write(b"a,b\n1,2\n")
            self.assertTrue(data._is_valid_gzip(good))
            with self.assertRaises(data.DataError):
                data.load_season(bad)


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "down": [1, 2, 3, 3, 2], "ydstogo": [10, 8, 5, 1, 2],
            "yardline_100": [70, 50, 30, 10, 5],
            "half_seconds_remaining": [900, 900, 900, 900, 60],
            "score_differential": [0, 0, 0, 0, -3],
        })

    def test_hand_rule(self):
        pred = models.HandRule().predict(self.df).tolist()
        # 10 to go -> pass; 8 to go -> pass; 3rd & 5 -> pass; 3rd & 1 -> run; trailing late -> pass
        self.assertEqual(pred, [1, 1, 1, 0, 1])
        self.assertIsNone(models.HandRule().predict_proba(self.df))

    def test_majority(self):
        m = models.AlwaysPass().fit(self.df, np.array([1, 1, 1, 0, 0]))
        self.assertTrue((m.predict(self.df) == 1).all())

    def test_lookup_unseen_cell_falls_back_to_overall_rate(self):
        train = self.df.copy()
        y = np.array([1, 1, 1, 0, 0])
        m = models.LookupTable().fit(train, y)
        unseen = pd.DataFrame({"down": [1], "ydstogo": [30], "yardline_100": [95]})
        p = m.predict_proba(unseen)
        self.assertAlmostEqual(float(p[0]), y.mean())
        self.assertTrue(np.all((m.predict_proba(self.df) >= 0) & (m.predict_proba(self.df) <= 1)))


class GameScriptLookupTests(unittest.TestCase):
    def test_game_script_changes_the_prediction(self):
        # Same down/distance/field zone; only the score margin differs.
        n = 200
        base = dict(down=[1] * n, ydstogo=[10] * n, yardline_100=[60] * n,
                    half_seconds_remaining=[900] * n, qtr=[4] * n)
        train = pd.DataFrame({**base, "score_differential": [-14] * 100 + [14] * 100})
        y = np.array([1] * 100 + [0] * 100)  # trailing -> pass, leading -> run
        m = models.LookupTableGameScript().fit(train, y)
        test = pd.DataFrame({**{k: [v[0]] * 2 for k, v in base.items()}, "score_differential": [-14, 14]})
        self.assertEqual(m.predict(test).tolist(), [1, 0])
        # The plain lookup cannot tell these two situations apart.
        plain = models.LookupTable().fit(train, y)
        self.assertEqual(len(set(plain.predict(test).tolist())), 1)


class EvaluationTests(unittest.TestCase):
    def test_metrics_without_probabilities(self):
        y = np.array([1, 0, 1, 1])
        out = evaluate.classification_metrics(y, np.array([1, 0, 0, 1]))
        self.assertAlmostEqual(out["accuracy"], 0.75)
        self.assertIsNone(out["roc_auc"])
        self.assertIsNone(out["log_loss"])

    def test_paired_bootstrap_identical_models_have_zero_difference(self):
        games = np.repeat(np.arange(30), 10)
        v = np.random.default_rng(0).integers(0, 2, 300).astype(float)
        res = evaluate.paired_bootstrap_diff(games, v, v, n_boot=200)
        self.assertEqual(res["diff"], 0.0)
        self.assertFalse(res["excludes_zero"])

    def test_bootstrap_interval_contains_the_mean(self):
        games = np.repeat(np.arange(50), 20)
        v = np.random.default_rng(1).integers(0, 2, 1000).astype(float)
        ci = evaluate.bootstrap_ci(games, v, n_boot=500)
        self.assertLessEqual(ci["lo"], ci["mean"])
        self.assertGreaterEqual(ci["hi"], ci["mean"])

    def test_extreme_probabilities_do_not_produce_infinite_loss(self):
        loss = evaluate.per_play_log_loss(np.array([1, 0]), np.array([0.0, 1.0]))
        self.assertTrue(np.isfinite(loss).all())


class InputValidationTests(unittest.TestCase):
    GOOD = dict(down=3, ydstogo=7, yardline_100=45, qtr=4, game_seconds_remaining=420,
                half_seconds_remaining=420, score_differential=-4,
                posteam_timeouts_remaining=2, defteam_timeouts_remaining=3)

    def test_valid_input_passes(self):
        out = validate_situation(dict(self.GOOD))
        self.assertEqual(out["down"], 3)
        self.assertEqual(out["goal_to_go"], 0)

    def test_goal_to_go_is_derived(self):
        out = validate_situation({**self.GOOD, "yardline_100": 5, "ydstogo": 5})
        self.assertEqual(out["goal_to_go"], 1)

    def test_bad_inputs_are_rejected(self):
        bad_cases = [
            {"down": 4}, {"down": 0}, {"qtr": 5}, {"ydstogo": 0}, {"ydstogo": 60},
            {"game_seconds_remaining": -1}, {"half_seconds_remaining": 1000, "game_seconds_remaining": 500},
            {"score_differential": 200}, {"posteam_timeouts_remaining": 4},
            {"down": float("nan")}, {"down": "abc"}, {"yardline_100": 100},
        ]
        for patch in bad_cases:
            with self.subTest(patch=patch), self.assertRaises(InputError):
                validate_situation({**self.GOOD, **patch})

    def test_missing_key_is_rejected(self):
        incomplete = dict(self.GOOD)
        del incomplete["qtr"]
        with self.assertRaises(InputError):
            validate_situation(incomplete)


if __name__ == "__main__":
    unittest.main()
