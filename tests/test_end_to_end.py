"""End-to-end tests: the whole pipeline on synthetic data, plus homework-requirement checks.

Everything runs offline. The synthetic label depends mostly on ``ydstogo``, so a correct
pipeline must (a) beat the majority baseline, (b) rank ``ydstogo`` as the top feature,
and (c) score at chance when the labels are shuffled.
"""
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import helpers  # noqa: E402,F401
from helpers import make_season, write_season  # noqa: E402

import build_site  # noqa: E402
import data  # noqa: E402
import figures  # noqa: E402
import run_experiment  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        base = Path(cls.tmp.name)
        cls.raw = base / "raw"
        for year in (2021, 2022, 2023, 2024):
            write_season(make_season(year, n_games=60), cls.raw, year)
        cls.processed = base / "processed" / "plays_cleaned.csv.gz"
        cls.out = base / "out"
        cls.rc = run_experiment.main(["--quick", "--raw-dir", str(cls.raw), "--out-dir", str(cls.out),
                                      "--processed", str(cls.processed), "--n-boot", "60"])
        cls.results = json.loads((cls.out / "results.json").read_text()) if cls.rc == 0 else {}
        cls.metrics = {t["key"]: t for t in cls.results.get("test_metrics", [])}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_run_succeeds_and_writes_every_output(self):
        self.assertEqual(self.rc, 0)
        for name in ("results.json", "test_metrics.csv", "slices.csv"):
            self.assertTrue((self.out / name).stat().st_size > 0, name)
        for name in ("model_comparison", "calibration", "failure_slices", "importance"):
            png = self.out / "figures" / f"{name}.png"
            self.assertEqual(png.read_bytes()[:8], PNG_MAGIC, name)

    def test_splits_are_chronological_and_disjoint(self):
        sp = self.results["splits"]
        self.assertLess(max(sp["train"]["seasons"]), min(sp["validation"]["seasons"]))
        self.assertLess(max(sp["validation"]["seasons"]), min(sp["test"]["seasons"]))
        self.assertEqual(sp["test"]["seasons"], [2024])

    def test_all_eight_methods_are_reported_with_sane_numbers(self):
        self.assertEqual(set(self.metrics), {"majority", "rule", "lookup", "lookup_script", "logreg_situation",
                                             "gbm_situation", "logreg_formation", "gbm_formation"})
        for key, m in self.metrics.items():
            self.assertTrue(0 <= m["accuracy"] <= 1, key)
            self.assertLessEqual(m["acc_ci"]["lo"], m["accuracy"], key)
            self.assertGreaterEqual(m["acc_ci"]["hi"], m["accuracy"], key)
            if key == "rule":
                self.assertIsNone(m["log_loss"])  # a rule has no probabilities
            else:
                self.assertTrue(0 <= m["roc_auc"] <= 1 and m["log_loss"] > 0, key)

    def test_majority_baseline_has_chance_auc_and_matches_the_class_rate(self):
        m = self.metrics["majority"]
        self.assertAlmostEqual(m["roc_auc"], 0.5)
        self.assertAlmostEqual(m["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(m["accuracy"], max(self.results["splits"]["test"]["pass_rate"],
                                                  1 - self.results["splits"]["test"]["pass_rate"]), places=6)

    def test_pipeline_finds_the_planted_signal(self):
        self.assertGreater(self.metrics["gbm_situation"]["accuracy"], self.metrics["majority"]["accuracy"] + 0.05)
        self.assertGreater(self.metrics["gbm_situation"]["roc_auc"], 0.7)

    def test_regression_importance_labels_are_aligned_with_features(self):
        """The first version attached importances to the wrong feature names."""
        imp = self.results["importance"]
        self.assertEqual({x["feature"] for x in imp}, set(data.SITUATION_FEATURES))
        self.assertEqual(len(imp), len(data.SITUATION_FEATURES))
        self.assertEqual(imp[0]["feature"], "ydstogo")  # the planted driver must rank first
        self.assertGreater(imp[0]["log_loss_increase"], 5 * imp[-1]["log_loss_increase"] + 1e-9)
        for x in imp:
            self.assertEqual(x["label"], run_experiment.PRETTY[x["feature"]])

    def test_label_shuffle_control_is_at_chance(self):
        ctrl = self.results["sanity"]["label_shuffle_control"]
        self.assertLess(abs(ctrl["accuracy"] - self.metrics["majority"]["accuracy"]), 0.04)
        self.assertLess(ctrl["roc_auc"], 0.58)

    def test_data_report_matches_the_modelling_frame(self):
        per = self.results["data_report"]["per_season"]
        total_final = sum(v["rows_final"] for v in per.values())
        sp = self.results["splits"]
        self.assertEqual(total_final, sum(sp[k]["n_plays"] for k in ("train", "validation", "test")))
        for v in per.values():
            self.assertGreater(v["rows_raw"], v["rows_final"])

    def test_processed_file_is_clean_and_complete(self):
        df = pd.read_csv(self.processed)
        total = sum(v["rows_final"] for v in self.results["data_report"]["per_season"].values())
        self.assertEqual(len(df), total)
        self.assertTrue(df["qtr"].between(1, 4).all())
        self.assertTrue(df["down"].isin([1, 2, 3]).all())
        self.assertTrue(df["is_pass"].isin([0, 1]).all())
        for forbidden in ("play_type", "qb_scramble", "season_type", "posteam"):
            self.assertNotIn(forbidden, df.columns)

    def test_rerunning_from_the_processed_file_gives_identical_results(self):
        """Offline reproducibility: no raw files, no network, same numbers."""
        with tempfile.TemporaryDirectory() as tmp:
            out2 = Path(tmp) / "out2"
            rc = run_experiment.main(["--quick", "--use-processed", "--raw-dir", str(Path(tmp) / "empty"),
                                      "--out-dir", str(out2), "--processed", str(self.processed), "--n-boot", "60"])
            self.assertEqual(rc, 0)
            self.assertEqual((self.out / "test_metrics.csv").read_text(), (out2 / "test_metrics.csv").read_text())
            r2 = json.loads((out2 / "results.json").read_text())
            self.assertEqual(r2["comparisons"], self.results["comparisons"])
            self.assertEqual(r2["importance"], self.results["importance"])

    def test_results_record_per_season_data_checks(self):
        """The website's 'why trust the data' section is computed from these, not typed in."""
        checks = self.results["data_checks"]
        self.assertEqual(sorted(checks), ["2021", "2022", "2023", "2024"])
        for season, c in checks.items():
            self.assertGreater(c["games"], 0)
            self.assertTrue(0 < c["pass_rate"] < 1)
            self.assertEqual(c["plays"], self.results["data_report"]["per_season"][season]["rows_final"])

    def test_offline_rerun_keeps_the_raw_file_fingerprints(self):
        """Regression: an offline rerun used to overwrite data_hashes with {} (no raw files present)."""
        hashes = self.results["data_hashes"]
        self.assertEqual(sorted(hashes), ["2021", "2022", "2023", "2024"])
        with tempfile.TemporaryDirectory() as tmp:
            out2 = Path(tmp) / "out2"
            rc = run_experiment.main(["--quick", "--use-processed", "--raw-dir", str(Path(tmp) / "empty"),
                                      "--out-dir", str(out2), "--processed", str(self.processed), "--n-boot", "60"])
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads((out2 / "results.json").read_text())["data_hashes"], hashes)

    def test_missing_processed_file_is_a_clean_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = run_experiment.main(["--quick", "--use-processed", "--processed", str(Path(tmp) / "nope.csv.gz"),
                                      "--out-dir", str(Path(tmp) / "o")])
            self.assertEqual(rc, 1)

    def test_download_failure_is_a_clean_failure_not_a_traceback(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(data, "download_season", side_effect=data.DataError("offline")):
            rc = run_experiment.main(["--quick", "--raw-dir", str(Path(tmp) / "r"), "--out-dir", str(Path(tmp) / "o"),
                                      "--processed", str(Path(tmp) / "p.csv.gz")])
            self.assertEqual(rc, 1)

    def test_site_builder_refuses_to_publish_claims_the_numbers_do_not_support(self):
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            build_site.build(self.results, "")

    def test_empty_slice_table_does_not_crash_the_figure(self):
        empty = pd.DataFrame(columns=["slice", "n_plays", "pass_rate", "lookup", "gbm"])
        with tempfile.TemporaryDirectory() as tmp:
            figures.slice_dumbbell(empty, "lookup", "gbm", "a", "b", Path(tmp) / "f.png")
            self.assertTrue((Path(tmp) / "f.png").exists())


# ----------------------------------------------------------------------------
# The published page and repository, checked against the homework requirements
# ----------------------------------------------------------------------------
REAL = ROOT / "results" / "results.json"


@unittest.skipUnless(REAL.exists(), "results/results.json not generated yet")
class HomeworkRequirements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads(REAL.read_text())
        cls.html = build_site.build(cls.results, "https://github.com/someone/somerepo")

    def test_page_has_no_unrendered_placeholders_or_nan(self):
        text = re.sub(r"<style>.*?</style>", "", self.html, flags=re.S)
        for bad in ("{pct(", "{tm[", "{c[", "{sp[", "{r[", "nan%", ">nan<", ">None<", "None%"):
            self.assertNotIn(bad, text, bad)

    def test_every_image_referenced_by_the_page_exists_in_docs(self):
        srcs = re.findall(r'<img src="([^"]+)"', self.html)
        self.assertGreaterEqual(len(srcs), 4)
        for s in srcs:
            self.assertTrue((ROOT / "docs" / s).exists(), s)

    def test_page_covers_every_item_the_assignment_asks_for(self):
        """HW4: problem, why AI/ML, data+source link, model choice vs alternative, evaluation on unseen data,
        measures, comparison with non-AI approach, where it fails, error handling, limitations, reproducibility."""
        h = self.html.lower()
        required = {
            "problem": "the problem and why it is an ai/ml problem",
            "can it be done without ai": "can it be done without ai",
            "data source link": "https://github.com/nflverse/nflverse-data",
            "how data was used / labels": "labels.",
            "input/output/labels": "what the ai solution takes in and produces",
            "model choice vs alternative": "why gradient boosting over logistic regression",
            "tradeoffs": "weaknesses",
            "held-out evaluation": "held-out test seasons",
            "appropriate measures": "which measures, and why",
            "non-ai comparison": "the non-ai approaches i compared against",
            "where it fails": "where it still fails",
            "error handling": "how the code handles errors and unexpected inputs",
            "limitations": "limitations",
            "conclusions": "conclusions",
            "reproduce": "code, data and how to reproduce",
        }
        for item, needle in required.items():
            self.assertIn(needle, h, item)

    def test_page_reports_the_test_set_as_never_used_for_development(self):
        self.assertIn("used once", self.html)
        cfg = self.results["config"]
        self.assertTrue(set(cfg["test_seasons"]).isdisjoint(cfg["train_seasons"] + cfg["validation_seasons"]))

    def test_page_headline_numbers_match_results_json(self):
        tm = {t["key"]: t for t in self.results["test_metrics"]}
        for key in ("majority", "lookup_script", "gbm_situation", "gbm_formation"):
            self.assertIn(build_site.pct(tm[key]["accuracy"]), self.html, key)

    def test_test_count_on_the_page_is_the_real_count(self):
        shown = int(re.search(r"(\d+) automated tests", self.html).group(1))
        actual = unittest.TestLoader().discover(str(ROOT / "tests")).countTestCases()
        self.assertEqual(shown, actual)

    def test_repo_url_validation(self):
        self.assertEqual(build_site.validate_repo_url(""), "")
        self.assertEqual(build_site.validate_repo_url("https://github.com/a/b"), "https://github.com/a/b")
        for bad in ("javascript:alert(1)", "http://evil.example/x", "https://evil.example/a/b",
                    "https://github.com/a/b\"><script>", "github.com/a/b"):
            with self.assertRaises(ValueError, msg=bad):
                build_site.validate_repo_url(bad)

    def test_check_claims_catches_a_regression(self):
        broken = json.loads(json.dumps(self.results))
        for t in broken["test_metrics"]:
            if t["key"] == "gbm_situation":
                t["accuracy"] = 0.5
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            build_site.build(broken, "")


class RepositoryHygiene(unittest.TestCase):
    TEXT_SUFFIXES = {".py", ".md", ".txt", ".json", ".html", ".csv", ".gitignore", ".toml", ".cfg", ".yml", ".yaml"}

    def _repo_files(self):
        for p in ROOT.rglob("*"):
            rel = p.relative_to(ROOT)
            if p.is_file() and not any(part in {"raw", "__pycache__", ".git", "results_quick"} for part in rel.parts):
                yield p

    def test_no_secrets_or_keys_in_the_repository(self):
        """HW4: the public repo must not contain API/secret keys."""
        patterns = [r"sk-ant-[A-Za-z0-9_-]{10,}", r"AKIA[0-9A-Z]{16}", r"ghp_[A-Za-z0-9]{20,}",
                    r"github_pat_[A-Za-z0-9_]{20,}", r"BEGIN (RSA|OPENSSH|EC) PRIVATE KEY",
                    r"(?i)(api[_-]?key|secret|token|password)\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"]
        for p in self._repo_files():
            if p.suffix.lower() in self.TEXT_SUFFIXES or p.name in {".gitignore"}:
                if p.name == "test_end_to_end.py":
                    continue  # this file contains the patterns themselves
                txt = p.read_text(errors="ignore")
                for pat in patterns:
                    self.assertIsNone(re.search(pat, txt), f"{p.relative_to(ROOT)} matches {pat}")
        self.assertFalse((ROOT / ".env").exists())

    def test_page_has_a_code_data_and_tests_section_with_real_paths(self):
        page = (ROOT / "docs" / "index.html").read_text()
        self.assertIn('id="reproduce"', page)
        self.assertIn("Code, data and how to reproduce", page)
        self.assertIn('href="#reproduce"', page)  # linked from the top of the page and the menu
        paths = re.findall(r'data-path="([^"]+)"', page)
        self.assertGreaterEqual(len(paths), 7)
        for path in paths:
            self.assertTrue((ROOT / path).exists(), path)
        for needed in ("data/processed/plays_cleaned.csv.gz", "tests/", "src/", "run_experiment.py", "README.md"):
            self.assertIn(needed, paths)

    def test_start_here_guide_points_at_real_files(self):
        guide = (ROOT / "START_HERE_for_teaching_team.md").read_text()
        paths = set(re.findall(r"`([\w./-]+(?:/|\.(?:py|json|csv|png|md|html|gz|pdf|txt)))`", guide))
        self.assertGreater(len(paths), 10)
        for token in paths:
            self.assertTrue((ROOT / token).exists(), token)
        for needed in ("run_experiment.py", "data/processed/plays_cleaned.csv.gz", "tests/", "requirements.txt"):
            self.assertIn(needed, guide)

    def test_every_path_named_in_the_readme_exists(self):
        readme = (ROOT / "README.md").read_text()
        skip = ("data/raw", "results_quick", "<")
        for token in set(re.findall(r"`([\w./-]+\.(?:py|json|csv|png|txt|md|html|gz))`", readme)):
            if any(s in token for s in skip) or token.startswith("play_by_play"):
                continue
            self.assertTrue((ROOT / token).exists() or (ROOT / "src" / token).exists(), token)

    def test_evaluation_data_is_committed_not_ignored(self):
        """HW4 asks for the evaluation data/test cases to be submitted with the code."""
        gitignore = (ROOT / ".gitignore").read_text().splitlines()
        self.assertNotIn("data/processed/", gitignore)
        self.assertTrue((ROOT / "data" / "processed" / "plays_cleaned.csv.gz").exists())
        self.assertTrue((ROOT / "results" / "results.json").exists())

    def test_page_explains_calculation_data_reliability_and_why_interesting(self):
        """Requested for the site: a drop-down with the calculation steps, why the data is reliable, why interesting."""
        page = (ROOT / "docs" / "index.html").read_text()
        low = page.lower()
        for needle in ("how the results were calculated", "why i trust this data source",
                       "why this was an interesting thing to analyze", 'id="calc-steps"',
                       "show the step-by-step calculation", 'href="#calc-steps"'):
            self.assertIn(needle, low, needle)
        # the steps sit inside a closed <details> (a drop-down) and use this run's real numbers
        block = page[page.index('<details class="btn" id="calc-steps"'):]
        block = block[:block.index("</details>")]
        self.assertNotIn(" open", block.split(">", 1)[0])
        res = json.loads((ROOT / "results" / "results.json").read_text())
        gbm = next(t for t in res["test_metrics"] if t["key"] == "gbm_situation")
        n = res["splits"]["test"]["n_plays"]
        self.assertIn(f"{round(gbm['accuracy'] * n):,} / {n:,}", block)
        self.assertIn(f"{res['config']['n_boot']:,}", block)
        self.assertEqual(block.count("<li><b>"), 11)  # eleven numbered steps

    def test_pages_folder_is_served_as_is_without_jekyll(self):
        """Regression: GitHub's Jekyll step can fail the Pages deployment; .nojekyll skips it."""
        self.assertTrue((ROOT / "docs" / ".nojekyll").exists())
        self.assertTrue((ROOT / ".nojekyll").exists())
        self.assertTrue((ROOT / "docs" / "index.html").exists())

    def test_page_finds_its_own_github_link_when_served_from_github_pages(self):
        page = (ROOT / "docs" / "index.html").read_text()
        self.assertIn("github\\.io", page)
        self.assertIn('id="repo-btn"', page)
        self.assertIn("a.gh[data-path]", page)
        self.assertIn('id="code-link"', page)

    def test_site_builder_writes_the_nojekyll_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "site"
            with mock.patch.object(sys, "argv", ["build_site.py", "--out", str(out)]):
                build_site.main()
            self.assertTrue((out / ".nojekyll").exists())
            self.assertTrue((out / "index.html").exists())

    def test_every_file_is_under_githubs_100mb_limit(self):
        for p in self._repo_files():
            self.assertLess(p.stat().st_size, 95 * 1024 * 1024, str(p))

    def test_readme_documents_the_required_sections(self):
        r = (ROOT / "README.md").read_text().lower()
        for needle in ("reproduce", "data", "pip install", "python run_experiment.py", "no api keys",
                       "unittest", "--use-processed"):
            self.assertIn(needle, r, needle)


if __name__ == "__main__":
    unittest.main()
