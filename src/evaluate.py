"""Metrics, uncertainty estimates and failure-analysis slices."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, brier_score_loss, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)

EPS = 1e-12


def classification_metrics(y, pred, proba=None) -> dict:
    """Threshold metrics always; probability metrics only if probabilities exist."""
    y = np.asarray(y)
    has_both_classes = len(np.unique(y)) == 2
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # sklearn warns (but does not fail) on one-class input
        return _metrics(y, pred, proba, has_both_classes)


def _metrics(y, pred, proba, has_both_classes) -> dict:
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        # Balanced accuracy and macro-F1 treat runs and passes equally. The pass-class
        # F1 alone is misleading here: "always pass" already scores ~0.75 on it.
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "precision_pass": float(precision_score(y, pred, zero_division=0)),
        "recall_pass": float(recall_score(y, pred, zero_division=0)),
        "f1_pass": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": None, "log_loss": None, "brier": None,
    }
    if proba is not None:
        p = np.clip(proba, EPS, 1 - EPS)
        out["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
        out["brier"] = float(brier_score_loss(y, p))
        # ROC-AUC is undefined with a single class (sklearn would return NaN, which
        # is not valid JSON). With constant predictions it is a well-defined 0.5.
        out["roc_auc"] = float(roc_auc_score(y, p)) if has_both_classes else None
    return out


def per_play_log_loss(y, proba) -> np.ndarray:
    p = np.clip(proba, EPS, 1 - EPS)
    y = np.asarray(y)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def _game_sums(game_ids, values):
    if pd.isna(game_ids).any():
        raise ValueError("game_ids contains missing values; every play needs a game to resample by.")
    codes, uniques = pd.factorize(game_ids)
    n_games = len(uniques)
    sums = np.bincount(codes, weights=values, minlength=n_games)
    counts = np.bincount(codes, minlength=n_games)
    return sums, counts


def bootstrap_ci(game_ids, values, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% CI for a per-play mean, resampling whole GAMES.

    Plays within one game are not independent (same teams, same weather, same
    game plan), so resampling single plays would give intervals that are too
    narrow. Resampling games respects that dependence.
    """
    values = np.asarray(values, dtype=float)
    sums, counts = _game_sums(game_ids, values)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(1) / counts[idx].sum(1)
    return {"mean": float(sums.sum() / counts.sum()),
            "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5))}


def paired_bootstrap_diff(game_ids, values_a, values_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """95% CI for mean(a) - mean(b) on the SAME plays, resampling games."""
    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)
    sums_a, counts = _game_sums(game_ids, a)
    sums_b, _ = _game_sums(game_ids, b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_boot, len(counts)))
    diffs = (sums_a[idx].sum(1) - sums_b[idx].sum(1)) / counts[idx].sum(1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"diff": float((sums_a.sum() - sums_b.sum()) / counts.sum()),
            "lo": float(lo), "hi": float(hi),
            "excludes_zero": bool(lo > 0 or hi < 0)}


# --------------------------------------------------------------------------
# Failure analysis
# --------------------------------------------------------------------------
def situation_slices(df: pd.DataFrame) -> dict[str, pd.Series]:
    """Named groups of plays where we expect the model to behave differently."""
    q4 = df["qtr"] == 4
    return {
        "1st down, 10 to go": (df["down"] == 1) & (df["ydstogo"] == 10),
        "2nd & short (1-3)": (df["down"] == 2) & (df["ydstogo"] <= 3),
        "2nd & long (8+)": (df["down"] == 2) & (df["ydstogo"] >= 8),
        "3rd & short (1-3)": (df["down"] == 3) & (df["ydstogo"] <= 3),
        "3rd & medium (4-7)": (df["down"] == 3) & df["ydstogo"].between(4, 7),
        "3rd & long (8+)": (df["down"] == 3) & (df["ydstogo"] >= 8),
        "Red zone (inside the 20)": df["yardline_100"] <= 20,
        "Backed up (own 20 or less)": df["yardline_100"] >= 80,
        "Last 2 min of a half": df["half_seconds_remaining"] <= 120,
        "4th qtr, trailing by 9+": q4 & (df["score_differential"] <= -9),
        "4th qtr, leading by 9+": q4 & (df["score_differential"] >= 9),
    }


def slice_table(df: pd.DataFrame, y: np.ndarray, preds: dict[str, np.ndarray],
                min_n: int = 200) -> pd.DataFrame:
    """Accuracy of each prediction set within each situation slice."""
    rows = []
    y = np.asarray(y)
    for name, mask in situation_slices(df).items():
        m = mask.to_numpy()
        if m.sum() < min_n:
            continue
        row = {"slice": name, "n_plays": int(m.sum()), "pass_rate": float(y[m].mean())}
        for label, pred in preds.items():
            row[label] = float((pred[m] == y[m]).mean())
        rows.append(row)
    return pd.DataFrame(rows)
