#!/usr/bin/env python3
"""Run the full experiment and write every number/figure used on the webpage.

    python run_experiment.py            # full run (about 10 seasons, a few minutes)
    python run_experiment.py --quick    # small smoke test (4 seasons)

Data split (by SEASON, never random, so the model is always tested on the future):
    train       2016-2022   fit models
    validation  2023        choose hyperparameters
    test        2024-2025   touched once, at the very end
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import figures  # noqa: E402
from data import (  # noqa: E402
    DataError, FORMATION_FEATURES, SITUATION_FEATURES, load_processed, load_seasons,
    save_processed, split_by_season,
)
from evaluate import (  # noqa: E402
    bootstrap_ci, classification_metrics, paired_bootstrap_diff,
    per_play_log_loss, slice_table,
)
from models import (  # noqa: E402
    AlwaysPass, HandRule, LookupTable, LookupTableGameScript, make_hgb, make_logreg,
)

LOG = logging.getLogger("experiment")
SEED = 0
DEFAULT_PROCESSED = ROOT / "data" / "processed" / "plays_cleaned.csv.gz"

PRETTY = {
    "down": "Down", "ydstogo": "Yards to go", "yardline_100": "Yards from end zone",
    "qtr": "Quarter", "game_seconds_remaining": "Seconds left in game",
    "half_seconds_remaining": "Seconds left in half", "score_differential": "Score difference",
    "posteam_timeouts_remaining": "Offense timeouts", "defteam_timeouts_remaining": "Defense timeouts",
    "goal_to_go": "Goal-to-go", "is_home": "Offense is home team",
    "shotgun": "Shotgun formation", "no_huddle": "No-huddle",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tune(make, grid, tr, va, ytr, yva):
    """Pick the setting with the lowest VALIDATION log loss."""
    records = []
    for params in grid:
        model = make(**params).fit(tr, ytr)
        ll = float(log_loss(yva, np.clip(model.predict_proba(va), 1e-12, 1 - 1e-12)))
        records.append({"params": params, "val_log_loss": ll})
        LOG.info("  %s -> val log loss %.4f", params, ll)
    best = min(records, key=lambda r: r["val_log_loss"])
    return best["params"], records


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="small, fast smoke test")
    ap.add_argument("--raw-dir", type=Path, default=ROOT / "data" / "raw")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--processed", type=Path, default=None,
                    help=f"cleaned model-ready table (default: {DEFAULT_PROCESSED.relative_to(ROOT)})")
    ap.add_argument("--use-processed", action="store_true",
                    help="read the committed cleaned table instead of downloading (works offline)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    if args.quick:
        train_s, val_s, test_s = [2021, 2022], [2023], [2024]
        out = args.out_dir or ROOT / "results_quick"
    else:
        train_s, val_s, test_s = list(range(2016, 2023)), [2023], [2024, 2025]
        out = args.out_dir or ROOT / "results"
    fig_dir = out / "figures"
    out.mkdir(parents=True, exist_ok=True)

    wanted = train_s + val_s + test_s
    # The cleaned, model-ready table is committed with the code. Quick runs only read it
    # (never overwrite it), so a smoke test cannot clobber the full dataset.
    processed = args.processed or (None if args.quick else DEFAULT_PROCESSED)
    try:
        if args.use_processed:
            processed = args.processed or DEFAULT_PROCESSED
            df, full_report = load_processed(processed)
            df = df[df["season"].isin(wanted)].reset_index(drop=True)
            used = sorted(int(s) for s in df["season"].unique())
            data_report = {"loaded": used,
                           "per_season": {s: v for s, v in full_report["per_season"].items() if int(s) in used}}
            # Fingerprints of the raw files behind the processed table travel with it (sidecar
            # report), so an offline rerun does not lose them.
            raw_hashes = {s: h for s, h in full_report.get("raw_sha256", {}).items() if int(s) in used}
        else:
            df, data_report = load_seasons(wanted, args.raw_dir)
            raw_hashes = {str(s): sha256(args.raw_dir / f"play_by_play_{s}.csv.gz")
                          for s in data_report["loaded"]
                          if (args.raw_dir / f"play_by_play_{s}.csv.gz").exists()}
            if processed is not None:
                save_processed(df, processed, {**data_report, "raw_sha256": raw_hashes})
        tr, va, te = split_by_season(df, train_s, val_s, test_s)
    except DataError as err:
        LOG.error("Data problem: %s", err)
        return 1
    ytr, yva, yte = (p["is_pass"].to_numpy() for p in (tr, va, te))
    trva = pd.concat([tr, va], ignore_index=True)
    ytrva = trva["is_pass"].to_numpy()
    LOG.info("plays: train=%d val=%d test=%d", len(tr), len(va), len(te))

    # ---- 1. tune the ML models on the validation season -------------------
    tuning, best = {}, {}
    lr_grid = [{"C": c} for c in (0.01, 0.1, 1.0, 10.0)]
    hgb_grid = [{"learning_rate": lr, "max_leaf_nodes": leaves}
                for lr, leaves in itertools.product((0.05, 0.1), (15, 31, 63))]
    for use_form in (False, True):
        tag = "formation" if use_form else "situation"
        LOG.info("Tuning logistic regression (%s)", tag)
        best[f"logreg_{tag}"], tuning[f"logreg_{tag}"] = tune(
            lambda uf=use_form, **p: make_logreg(uf, **p), lr_grid, tr, va, ytr, yva)
        LOG.info("Tuning gradient boosting (%s)", tag)
        best[f"gbm_{tag}"], tuning[f"gbm_{tag}"] = tune(
            lambda uf=use_form, **p: make_hgb(uf, seed=SEED, **p), hgb_grid, tr, va, ytr, yva)

    # ---- 2. refit on train+validation, evaluate ONCE on test --------------
    lineup = [
        ("majority", "baseline", AlwaysPass()),
        ("rule", "baseline", HandRule()),
        ("lookup", "baseline", LookupTable()),
        # Added after seeing the first results, because the simple lookup ignores
        # score and clock and so was an unfairly weak opponent. Bands are fixed, not tuned.
        ("lookup_script", "baseline", LookupTableGameScript()),
        ("logreg_situation", "logreg", make_logreg(False, **best["logreg_situation"])),
        ("gbm_situation", "gbm", make_hgb(False, seed=SEED, **best["gbm_situation"])),
        ("logreg_formation", "logreg", make_logreg(True, **best["logreg_formation"])),
        ("gbm_formation", "gbm", make_hgb(True, seed=SEED, **best["gbm_formation"])),
    ]
    fitted, preds, probas, test_rows = {}, {}, {}, []
    preds_name = {"lookup": "Lookup table", "lookup_script": "Lookup table + game script"}
    games = te["game_id"].to_numpy()
    for key, kind, model in lineup:
        model.fit(trva, ytrva)
        fitted[key] = model
        preds[key] = model.predict(te)
        probas[key] = model.predict_proba(te)
        met = classification_metrics(yte, preds[key], probas[key])
        correct = (preds[key] == yte).astype(float)
        acc_ci = bootstrap_ci(games, correct, args.n_boot, SEED)
        ll_ci = (bootstrap_ci(games, per_play_log_loss(yte, probas[key]), args.n_boot, SEED)
                 if probas[key] is not None else None)
        test_rows.append({"key": key, "kind": kind, "name": model.name, **met,
                          "acc_ci": acc_ci, "logloss_ci": ll_ci})
        LOG.info("TEST %-28s acc=%.4f", model.name, met["accuracy"])

    # ---- 3. paired comparisons (same plays, resampled games) --------------
    def acc_vec(k):
        return (preds[k] == yte).astype(float)

    def acc_cmp(a, b):
        return paired_bootstrap_diff(games, acc_vec(a), acc_vec(b), args.n_boot, SEED)

    def ll_cmp(a, b):
        return paired_bootstrap_diff(games, per_play_log_loss(yte, probas[a]),
                                     per_play_log_loss(yte, probas[b]), args.n_boot, SEED)

    comparisons = {
        "gbm_vs_majority_accuracy": acc_cmp("gbm_situation", "majority"),
        "gbm_vs_rule_accuracy": acc_cmp("gbm_situation", "rule"),
        "gbm_vs_lookup_accuracy": acc_cmp("gbm_situation", "lookup"),
        "gbm_vs_lookup_script_accuracy": acc_cmp("gbm_situation", "lookup_script"),
        "gbm_vs_logreg_accuracy": acc_cmp("gbm_situation", "logreg_situation"),
        "logreg_vs_lookup_script_accuracy": acc_cmp("logreg_situation", "lookup_script"),
        "formation_gain_accuracy": acc_cmp("gbm_formation", "gbm_situation"),
        # log loss: a NEGATIVE difference means the first model is better
        "gbm_vs_lookup_logloss": ll_cmp("gbm_situation", "lookup"),
        "gbm_vs_lookup_script_logloss": ll_cmp("gbm_situation", "lookup_script"),
        "logreg_vs_lookup_script_logloss": ll_cmp("logreg_situation", "lookup_script"),
        "gbm_vs_logreg_logloss": ll_cmp("gbm_situation", "logreg_situation"),
        "formation_gain_logloss": ll_cmp("gbm_formation", "gbm_situation"),
    }

    # ---- 4. stability across test seasons ---------------------------------
    per_season = []
    for season in sorted(te["season"].unique()):
        m = (te["season"] == season).to_numpy()
        per_season.append({
            "season": int(season), "n_plays": int(m.sum()),
            "majority": float((preds["majority"][m] == yte[m]).mean()),
            "rule": float((preds["rule"][m] == yte[m]).mean()),
            "lookup": float((preds["lookup"][m] == yte[m]).mean()),
            "lookup_script": float((preds["lookup_script"][m] == yte[m]).mean()),
            "logreg_situation": float((preds["logreg_situation"][m] == yte[m]).mean()),
            "gbm_situation": float((preds["gbm_situation"][m] == yte[m]).mean()),
            "gbm_formation": float((preds["gbm_formation"][m] == yte[m]).mean()),
        })

    # ---- 5. where does it fail? -------------------------------------------
    # The failure-analysis figure compares against whichever non-AI lookup scored
    # higher overall on the test seasons (in practice the game-script version).
    strongest = max(("lookup", "lookup_script"), key=lambda k: (preds[k] == yte).mean())
    slices = slice_table(te, yte, {"lookup": preds["lookup"], "lookup_script": preds["lookup_script"],
                                   "gbm": preds["gbm_situation"]})
    slices_form = slice_table(te, yte, {"gbm_formation": preds["gbm_formation"]})
    slices = slices.merge(slices_form[["slice", "gbm_formation"]], on="slice")

    # ---- 6. calibration & feature importance -------------------------------
    curves = {}
    for label, key in (("Gradient boosting", "gbm_situation"), ("Logistic regression", "logreg_situation")):
        obs, pred = calibration_curve(yte, probas[key], n_bins=10, strategy="quantile")
        curves[label] = (pred, obs)
    cal_summary = {label: {"pred": c[0].tolist(), "obs": c[1].tolist()} for label, c in curves.items()}

    rng = np.random.default_rng(SEED)
    sample = te.iloc[rng.choice(len(te), size=min(20000, len(te)), replace=False)]
    # Pass ONLY the model's feature columns, in the same order as the names we
    # attach below. (Passing the whole frame returns one importance per column of
    # the frame, which would silently mislabel the results.)
    X_imp = sample[SITUATION_FEATURES]
    imp = permutation_importance(fitted["gbm_situation"].pipeline, X_imp, sample["is_pass"].to_numpy(),
                                 scoring="neg_log_loss", n_repeats=5, random_state=SEED)
    assert len(imp.importances_mean) == len(SITUATION_FEATURES)
    importance = sorted(
        ({"feature": f, "label": PRETTY[f], "log_loss_increase": float(m), "sd": float(s)}
         for f, m, s in zip(SITUATION_FEATURES, imp.importances_mean, imp.importances_std)),
        key=lambda r: -r["log_loss_increase"])

    # ---- 6b. sanity control: scrambled labels must give chance-level results ---
    # If the pipeline leaked the answer or the metrics were buggy, a model trained
    # on randomly shuffled labels would still look good on the test seasons.
    shuffled = np.random.default_rng(SEED + 1).permutation(ytrva)
    control = make_hgb(False, seed=SEED, **best["gbm_situation"]).fit(trva, shuffled)
    control_metrics = classification_metrics(yte, control.predict(te), control.predict_proba(te))
    LOG.info("Label-shuffle control: acc=%.4f auc=%.4f (expect ~majority, ~0.5)",
             control_metrics["accuracy"], control_metrics["roc_auc"])

    # ---- 7. figures ---------------------------------------------------------
    figures.model_comparison(
        [{"name": r["name"], "kind": r["kind"], "acc": r["acc_ci"], "logloss": r["logloss_ci"]}
         for r in test_rows], fig_dir / "model_comparison.png")
    figures.calibration(curves, fig_dir / "calibration.png")
    if slices.empty:
        LOG.warning("No situation slice has enough plays; skipping the failure-analysis figure.")
    else:
        figures.slice_dumbbell(slices, strongest, "gbm", f"{preds_name[strongest]} (non-AI)",
                               "Gradient boosting", fig_dir / "failure_slices.png")
    figures.importance_bars([r["label"] for r in importance],
                            [r["log_loss_increase"] for r in importance], fig_dir / "importance.png")

    # ---- 8. save everything ---------------------------------------------------
    def split_info(part, y):
        return {"n_plays": int(len(part)), "n_games": int(part["game_id"].nunique()),
                "pass_rate": float(y.mean()), "seasons": sorted(int(s) for s in part["season"].unique())}

    results = {
        "config": {"train_seasons": train_s, "validation_seasons": val_s, "test_seasons": test_s,
                   "seed": SEED, "n_boot": args.n_boot, "quick": args.quick,
                   "situation_features": SITUATION_FEATURES, "formation_features": FORMATION_FEATURES},
        "versions": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        # Fingerprints of the exact input files, so a later re-run can tell if nflverse revised the data.
        "data_hashes": raw_hashes,
        "processed_sha256": sha256(processed) if processed is not None and processed.exists() else None,
        "data_report": data_report,
        # Sanity checks on the kept data, computed here so the webpage can quote them.
        "data_checks": {str(season): {"games": int(g["game_id"].nunique()), "plays": int(len(g)),
                                      "pass_rate": float(g["is_pass"].mean())}
                        for season, g in df.groupby("season")},
        "splits": {"train": split_info(tr, ytr), "validation": split_info(va, yva), "test": split_info(te, yte)},
        "tuning": {"best": best, "all": tuning},
        "test_metrics": test_rows,
        "comparisons": comparisons,
        "per_season": per_season,
        "slices": slices.to_dict(orient="records"),
        "slice_baseline": strongest,
        "importance": importance,
        "calibration": cal_summary,
        "sanity": {"label_shuffle_control": control_metrics},
    }
    # allow_nan=False: fail loudly rather than write NaN, which is not valid JSON.
    (out / "results.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    pd.DataFrame([{k: v for k, v in r.items() if k not in ("acc_ci", "logloss_ci")} for r in test_rows]
                 ).to_csv(out / "test_metrics.csv", index=False)
    slices.to_csv(out / "slices.csv", index=False)
    LOG.info("Done. Results are in %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
