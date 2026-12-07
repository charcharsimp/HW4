"""Edge-case tests found during a code review.

Several of these were written to reproduce bugs in the first version of the code
(each is marked "regression:"). Run:  python -m unittest discover -s tests -v
"""
import gzip
import http.server
import socketserver
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import helpers  # noqa: E402,F401  (also sets sys.path)

import data  # noqa: E402
import evaluate  # noqa: E402
import models  # noqa: E402
import predict  # noqa: E402
from helpers import make_season, write_season  # noqa: E402
from test_pipeline import make_raw  # noqa: E402


# ----------------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------------
class CleaningEdgeCases(unittest.TestCase):
    def test_regression_penalty_nullified_scramble_is_not_a_play(self):
        """A scramble wiped out by a penalty is play_type 'no_play' and must be excluded.

        The first version let the qb_scramble flag pull 582 such rows into the data,
        labeled as passes.
        """
        raw = make_raw()
        raw.loc[0, ["play_type", "qb_scramble", "down"]] = ["no_play", 1, 2]
        cleaned, _ = data.clean_pbp(raw)
        self.assertNotIn("no_play", cleaned.get("play_type", pd.Series(dtype=str)).tolist())
        self.assertEqual(len(cleaned), 2)  # rows 1 and 2 remain; row 0 is gone

    def test_regression_overtime_is_excluded(self):
        """Overtime clocks restart (<= 900 s) and the validator rejects qtr 5, so training must too."""
        raw = make_raw()
        raw.loc[0, "qtr"] = 5
        cleaned, _ = data.clean_pbp(raw)
        self.assertTrue((cleaned["qtr"] <= 4).all())
        self.assertEqual(len(cleaned), 2)

    def test_scramble_tagged_run_is_labeled_pass(self):
        cleaned, _ = data.clean_pbp(make_raw())
        self.assertEqual(cleaned["is_pass"].tolist(), [0, 1, 1])

    def test_two_point_conversion_with_missing_down_is_excluded(self):
        raw = make_raw()
        raw.loc[0, "down"] = np.nan
        cleaned, _ = data.clean_pbp(raw)
        self.assertEqual(len(cleaned), 2)

    def test_empty_input_does_not_crash(self):
        cleaned, report = data.clean_pbp(make_raw().iloc[0:0])
        self.assertTrue(cleaned.empty)
        self.assertEqual(report["rows_final"], 0)

    def test_missing_game_id_is_dropped_not_propagated(self):
        raw = make_raw()
        raw.loc[0, "game_id"] = np.nan
        cleaned, report = data.clean_pbp(raw)
        self.assertEqual(report["dropped_missing_values"], 2)  # the NaN game_id and the NaN ydstogo row
        self.assertFalse(cleaned["game_id"].isna().any())

    def test_cleaned_frame_has_no_missing_model_inputs(self):
        df = pd.concat([make_season(2022, n_games=8), make_season(2023, n_games=8)])
        cleaned, _ = data.clean_pbp(df)
        needed = data.SITUATION_FEATURES + data.FORMATION_FEATURES + ["is_pass"]
        self.assertFalse(cleaned[needed].isna().any().any())
        self.assertTrue(set(cleaned["down"]) <= {1, 2, 3})
        self.assertTrue(set(cleaned["is_pass"]) <= {0, 1})

    def test_report_counts_decrease_monotonically(self):
        df = make_season(2022, n_games=10)
        _, r = data.clean_pbp(df)
        chain = [r["rows_raw"], r["after_regular_season"], r["after_run_or_pass"],
                 r["after_regulation_only"], r["after_downs_1_to_3"], r["rows_final"]]
        self.assertEqual(chain, sorted(chain, reverse=True))


# ----------------------------------------------------------------------------
# Splitting
# ----------------------------------------------------------------------------
class PathArgumentTests(unittest.TestCase):
    """Regression: public data functions crashed with AttributeError when given a str instead of a Path."""

    def test_functions_accept_plain_string_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = Path(tmp) / "raw"
            write_season(make_season(2021, n_games=6, plays_per_game=40), raw_dir, 2021)
            df, report = data.load_seasons([2021], str(raw_dir))
            self.assertGreater(len(df), 0)
            out = str(Path(tmp) / "proc" / "plays.csv.gz")
            data.save_processed(df, out, report)
            df2, report2 = data.load_processed(out)
            self.assertEqual(len(df2), len(df))
            self.assertEqual(report2["loaded"], report["loaded"])
            self.assertEqual(len(data.load_season(str(raw_dir / "play_by_play_2021.csv.gz"))),
                             len(data.load_season(raw_dir / "play_by_play_2021.csv.gz")))

    def test_missing_processed_file_given_as_string_is_a_clean_error(self):
        with self.assertRaises(data.DataError):
            data.load_processed("/nonexistent/plays.csv.gz")


class SplitTests(unittest.TestCase):
    def setUp(self):
        frames = [make_season(y, n_games=6) for y in (2020, 2021, 2022, 2023)]
        self.df, _ = data.clean_pbp(pd.concat(frames, ignore_index=True))

    def test_split_is_chronological_and_disjoint(self):
        tr, va, te = data.split_by_season(self.df, [2020, 2021], [2022], [2023])
        self.assertLess(tr["season"].max(), va["season"].min())
        self.assertLess(va["season"].max(), te["season"].min())
        self.assertFalse(set(tr["game_id"]) & set(te["game_id"]))
        self.assertEqual(len(tr) + len(va) + len(te), len(self.df))

    def test_overlapping_seasons_are_rejected(self):
        with self.assertRaises(data.DataError):
            data.split_by_season(self.df, [2020, 2021], [2021], [2023])

    def test_test_before_train_is_rejected(self):
        with self.assertRaises(data.DataError):
            data.split_by_season(self.df, [2022, 2023], [2021], [2020])

    def test_empty_split_is_rejected(self):
        with self.assertRaises(data.DataError):
            data.split_by_season(self.df, [2020, 2021], [2022], [2030])

    def test_single_class_split_is_rejected(self):
        one_class = self.df.copy()
        one_class.loc[one_class["season"] == 2023, "is_pass"] = 1
        with self.assertRaises(data.DataError):
            data.split_by_season(one_class, [2020, 2021], [2022], [2023])

    def test_game_shared_between_splits_is_rejected(self):
        leaky = self.df.copy()
        leaky.loc[leaky["season"] == 2023, "game_id"] = leaky.loc[leaky["season"] == 2020, "game_id"].iloc[0]
        with self.assertRaises(data.DataError):
            data.split_by_season(leaky, [2020, 2021], [2022], [2023])


# ----------------------------------------------------------------------------
# Downloading (against a real local HTTP server, no internet needed)
# ----------------------------------------------------------------------------
GOOD_BODY = gzip.compress(b"a,b\n" + b"1,2\n" * 50000)


class _Handler(http.server.BaseHTTPRequestHandler):
    flaky_hits = 0

    def log_message(self, *a):
        pass

    def do_GET(self):
        name = self.path.rsplit("/", 1)[-1]
        if "2002" in name:
            self.send_error(404)
        elif "2003" in name:  # connection dies halfway through the body
            self.send_response(200)
            self.send_header("Content-Length", str(len(GOOD_BODY)))
            self.end_headers()
            self.wfile.write(GOOD_BODY[: len(GOOD_BODY) // 2])
            self.wfile.flush()
            self.close_connection = True
        elif "2004" in name:  # fails once with HTTP 500, then works
            type(self).flaky_hits += 1
            if type(self).flaky_hits == 1:
                self.send_error(500)
            else:
                self._ok()
        elif "2005" in name:  # server answers 200 but the body is not gzip at all
            body = b"<html>rate limited</html>"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._ok()

    def _ok(self):
        self.send_response(200)
        self.send_header("Content-Length", str(len(GOOD_BODY)))
        self.end_headers()
        self.wfile.write(GOOD_BODY)


class DownloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        socketserver.TCPServer.allow_reuse_address = True
        cls.server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Handler)
        cls.server.daemon_threads = True
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.server.server_address[1]}/play_by_play_{{season}}.csv.gz"
        # bypass any proxy settings in the environment for localhost
        cls._old_opener = urllib.request._opener
        urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        urllib.request._opener = cls._old_opener

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        _Handler.flaky_hits = 0
        self._patches = [mock.patch.object(data, "BASE_URL", self.url), mock.patch.object(data.time, "sleep")]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self.tmp.cleanup()

    def test_successful_download(self):
        path = data.download_season(2001, self.dir)
        self.assertTrue(path.exists())
        self.assertTrue(data._is_valid_gzip(path))

    def test_missing_season_returns_none(self):
        self.assertIsNone(data.download_season(2002, self.dir))

    def test_regression_truncated_download_raises_data_error_and_leaves_no_partial_file(self):
        """The first version crashed with http.client.IncompleteRead instead of retrying."""
        with self.assertRaises(data.DataError):
            data.download_season(2003, self.dir, retries=2)
        self.assertEqual(list(self.dir.iterdir()), [])  # no .part and no half file

    def test_transient_server_error_is_retried(self):
        path = data.download_season(2004, self.dir, retries=3)
        self.assertIsNotNone(path)
        self.assertEqual(_Handler.flaky_hits, 2)

    def test_non_gzip_response_is_rejected(self):
        with self.assertRaises(data.DataError):
            data.download_season(2005, self.dir, retries=1)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_regression_truncated_cached_file_is_detected_and_replaced(self):
        """A cache cut off after its first 4 KB used to pass the validity check."""
        cached = self.dir / "play_by_play_2001.csv.gz"
        cached.write_bytes(GOOD_BODY[: len(GOOD_BODY) // 2])
        self.assertFalse(data._is_valid_gzip(cached))
        path = data.download_season(2001, self.dir)
        self.assertTrue(data._is_valid_gzip(path))

    def test_valid_cache_is_not_downloaded_again(self):
        cached = self.dir / "play_by_play_2002.csv.gz"  # server would 404 this season
        cached.write_bytes(GOOD_BODY)
        self.assertEqual(data.download_season(2002, self.dir), cached)


# ----------------------------------------------------------------------------
# Input validation for predict.py
# ----------------------------------------------------------------------------
GOOD = dict(down=2, ydstogo=7, yardline_100=45, qtr=2, game_seconds_remaining=2000,
            half_seconds_remaining=200, score_differential=-4,
            posteam_timeouts_remaining=2, defteam_timeouts_remaining=3)


class ValidatorEdgeCases(unittest.TestCase):
    def ok(self, **patch):
        return predict.validate_situation({**GOOD, **patch})

    def bad(self, **patch):
        with self.assertRaises(predict.InputError, msg=str(patch)):
            predict.validate_situation({**GOOD, **patch})

    def test_boundaries_that_are_legal(self):
        self.ok(qtr=1, game_seconds_remaining=3600, half_seconds_remaining=1800)  # opening kickoff
        self.ok(qtr=2, game_seconds_remaining=1800, half_seconds_remaining=0)
        self.ok(qtr=3, game_seconds_remaining=1800, half_seconds_remaining=1800)
        self.ok(qtr=4, game_seconds_remaining=0, half_seconds_remaining=0)
        self.ok(ydstogo=45, yardline_100=45)  # goal-to-go style: distance equals yards to the end zone
        self.ok(yardline_100=1, ydstogo=1)

    def test_regression_quarter_and_clock_must_agree(self):
        """The first version accepted e.g. 1st quarter with 100 seconds left in the game."""
        self.bad(qtr=1, game_seconds_remaining=100, half_seconds_remaining=0)
        self.bad(qtr=4, game_seconds_remaining=3000, half_seconds_remaining=3000)
        self.bad(qtr=3, game_seconds_remaining=1000, half_seconds_remaining=500)  # half must equal game in 3rd qtr
        self.bad(qtr=2, game_seconds_remaining=2000, half_seconds_remaining=500)  # should be 200

    def test_overtime_is_rejected_consistently_with_training_data(self):
        self.bad(qtr=5, game_seconds_remaining=300, half_seconds_remaining=300)

    def test_weird_numbers(self):
        self.bad(ydstogo=float("inf"))
        self.bad(game_seconds_remaining=float("inf"))
        self.bad(score_differential=float("-inf"))
        self.bad(down=True)  # a boolean is not a down
        self.bad(down=[3])
        self.bad(down="")
        self.bad(down=None)
        self.bad(ydstogo=-3)

    def test_numeric_strings_are_accepted(self):
        out = self.ok(down="2", ydstogo="7")
        self.assertEqual(out["down"], 2)

    def test_validator_never_mutates_its_input(self):
        original = dict(GOOD)
        predict.validate_situation(original)
        self.assertEqual(original, GOOD)

    def test_cli_exit_codes(self):
        argv = ["--down", "5", "--ydstogo", "7", "--yardline-100", "45", "--qtr", "2",
                "--game-seconds", "2000", "--half-seconds", "200", "--score-diff", "-4"]
        with mock.patch("sys.stderr"):
            self.assertEqual(predict.main(argv), 2)
        good = list(argv)
        good[1] = "2"
        with mock.patch.object(predict, "load_training_frame", side_effect=data.DataError("no data")), \
                mock.patch("sys.stderr"):
            self.assertEqual(predict.main(good), 1)

    @unittest.skipUnless((Path(__file__).resolve().parents[1] / "data" / "raw" / "play_by_play_2023.csv.gz").exists(),
                         "real data not downloaded")
    def test_validator_accepts_real_regulation_plays(self):
        raw = data.load_season(Path(__file__).resolve().parents[1] / "data" / "raw" / "play_by_play_2023.csv.gz")
        clean, _ = data.clean_pbp(raw)
        cols = ["down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining", "half_seconds_remaining",
                "score_differential", "posteam_timeouts_remaining", "defteam_timeouts_remaining", "is_home"]
        rejected = 0
        for row in clean.sample(5000, random_state=1)[cols].to_dict("records"):
            try:
                predict.validate_situation(row)
            except predict.InputError:
                rejected += 1
        self.assertEqual(rejected, 0)


# ----------------------------------------------------------------------------
# Metrics and bootstrap
# ----------------------------------------------------------------------------
class EvaluationEdgeCases(unittest.TestCase):
    def test_single_class_labels_do_not_crash_metrics(self):
        out = evaluate.classification_metrics(np.ones(10), np.ones(10), np.full(10, 0.9))
        self.assertIsNone(out["roc_auc"])  # undefined with one class
        self.assertEqual(out["accuracy"], 1.0)

    def test_bootstrap_is_deterministic_for_a_seed(self):
        games = np.repeat(np.arange(40), 25)
        v = np.random.default_rng(3).random(1000)
        a = evaluate.bootstrap_ci(games, v, n_boot=300, seed=7)
        b = evaluate.bootstrap_ci(games, v, n_boot=300, seed=7)
        self.assertEqual(a, b)

    def test_paired_bootstrap_detects_a_clearly_better_model(self):
        games = np.repeat(np.arange(60), 20)
        better = np.ones(1200)
        worse = np.random.default_rng(0).integers(0, 2, 1200).astype(float)
        res = evaluate.paired_bootstrap_diff(games, better, worse, n_boot=300)
        self.assertGreater(res["diff"], 0.3)
        self.assertTrue(res["excludes_zero"])

    def test_missing_game_ids_are_an_error_not_silent_garbage(self):
        games = np.array(["g1", "g1", None, "g2"], dtype=object)
        with self.assertRaises(ValueError):
            evaluate.bootstrap_ci(games, np.array([1.0, 0.0, 1.0, 1.0]), n_boot=10)

    def test_clustered_interval_is_wider_than_naive_for_correlated_games(self):
        """Why we resample games: plays in a game share an outcome here, so the CI must be wide."""
        rng = np.random.default_rng(0)
        game_effect = rng.random(80) < 0.5
        games = np.repeat(np.arange(80), 30)
        v = np.repeat(game_effect, 30).astype(float)
        ci = evaluate.bootstrap_ci(games, v, n_boot=500)
        naive_halfwidth = 1.96 * np.sqrt(v.mean() * (1 - v.mean()) / len(v))
        self.assertGreater((ci["hi"] - ci["lo"]) / 2, 3 * naive_halfwidth)

    def test_slices_skip_tiny_groups_and_masks_align(self):
        df = pd.concat([make_season(2022, n_games=30)], ignore_index=True)
        cleaned, _ = data.clean_pbp(df)
        y = cleaned["is_pass"].to_numpy()
        for name, mask in evaluate.situation_slices(cleaned).items():
            self.assertEqual(len(mask), len(cleaned), name)
        table = evaluate.slice_table(cleaned, y, {"p": y}, min_n=10**9)
        self.assertTrue(table.empty)
        table = evaluate.slice_table(cleaned, y, {"p": y}, min_n=1)
        self.assertTrue((table["p"] == 1.0).all())  # perfect "predictions" score 100% everywhere


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
class ModelEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frames = [make_season(y, n_games=25) for y in (2021, 2022)]
        cls.df, _ = data.clean_pbp(pd.concat(frames, ignore_index=True))
        cls.y = cls.df["is_pass"].to_numpy()

    def test_lookup_handles_zero_negative_huge_and_missing_distance(self):
        m = models.LookupTable().fit(self.df, self.y)
        odd = pd.DataFrame({"down": [1, 1, 2, 3], "ydstogo": [0, -5, 500, np.nan],
                            "yardline_100": [50, 50, 50, 50]})
        p = m.predict_proba(odd)
        self.assertTrue(np.isfinite(p).all())
        self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_lookup_shrinks_sparse_cells_toward_the_overall_rate(self):
        train = pd.DataFrame({"down": [1, 2, 2, 2, 2], "ydstogo": [10, 5, 5, 5, 5], "yardline_100": [50] * 5})
        m = models.LookupTable(shrink=20).fit(train, np.array([1, 0, 0, 0, 0]))
        p_sparse = float(m.predict_proba(train.iloc[[0]])[0])  # one sample, which was a pass
        self.assertLess(p_sparse, 0.6)  # not 1.0: a single play must not decide the cell
        self.assertGreater(p_sparse, m.global_)

    def test_hand_rule_with_missing_values_defaults_to_run(self):
        odd = pd.DataFrame({"down": [np.nan], "ydstogo": [np.nan], "half_seconds_remaining": [np.nan],
                            "score_differential": [np.nan]})
        self.assertEqual(models.HandRule().predict(odd).tolist(), [0])

    def test_ml_models_return_valid_probabilities(self):
        for make in (models.make_logreg, models.make_hgb):
            m = make(False).fit(self.df, self.y)
            p = m.predict_proba(self.df.head(200))
            self.assertEqual(p.shape, (200,))
            self.assertTrue(((p >= 0) & (p <= 1)).all())

    def test_logistic_regression_tolerates_an_unseen_quarter(self):
        m = models.make_logreg(False).fit(self.df, self.y)
        row = self.df.head(3).copy()
        row["qtr"] = 5
        self.assertTrue(np.isfinite(m.predict_proba(row)).all())

    def test_boosting_is_deterministic_for_a_seed(self):
        a = models.make_hgb(False, seed=1).fit(self.df, self.y).predict_proba(self.df.head(100))
        b = models.make_hgb(False, seed=1).fit(self.df, self.y).predict_proba(self.df.head(100))
        np.testing.assert_array_equal(a, b)

    def test_models_do_not_use_the_label_or_outcome_columns(self):
        """Corrupting every non-feature column must not change a prediction."""
        m = models.make_hgb(False).fit(self.df, self.y)
        base = m.predict_proba(self.df.head(100))
        tampered = self.df.head(100).copy()
        for col in ("is_pass", "game_id", "season", "week", "posteam", "play_type", "qb_scramble"):
            if col in tampered:
                tampered[col] = 12345 if col in ("is_pass", "season", "week", "qb_scramble") else "x"
        np.testing.assert_array_equal(base, m.predict_proba(tampered))

    def test_formation_model_uses_formation_but_situation_model_does_not(self):
        sit = models.make_hgb(False).fit(self.df, self.y)
        form = models.make_hgb(True).fit(self.df, self.y)
        flipped = self.df.head(300).copy()
        flipped["shotgun"] = 1 - flipped["shotgun"]
        np.testing.assert_array_equal(sit.predict_proba(self.df.head(300)), sit.predict_proba(flipped))
        self.assertFalse(np.allclose(form.predict_proba(self.df.head(300)), form.predict_proba(flipped)))


if __name__ == "__main__":
    unittest.main()
