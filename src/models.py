"""Non-AI baselines and ML models for predicting run vs. pass.

Every model exposes the same small interface so the evaluation code can treat
them identically:

    model.fit(df, y)
    model.predict_proba(df)  -> P(pass) as a 1-D array, or None if the model
                                only gives hard yes/no predictions
    model.predict(df)        -> 0/1 array (1 = pass)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import FORMATION_FEATURES, SITUATION_FEATURES


def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    """Extra columns that help the *linear* model (trees can learn these alone)."""
    out = df.copy()
    out["log_ydstogo"] = np.log1p(out["ydstogo"])
    out["score_diff_clip"] = out["score_differential"].clip(-21, 21)
    late_half = out["half_seconds_remaining"] <= 120
    trailing = out["score_differential"] < 0
    out["late_trailing"] = (late_half & trailing).astype(int)
    return out


# --------------------------------------------------------------------------
# Non-AI baselines
# --------------------------------------------------------------------------
class AlwaysPass:
    """Predict the most common class in the training data (no features used)."""
    name = "Always predict the majority class"

    def fit(self, df, y):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, df):
        return np.full(len(df), self.rate_)

    def predict(self, df):
        return np.full(len(df), int(self.rate_ >= 0.5))


class HandRule:
    """A fixed, hand-written football rule of thumb. It is NOT fit to data.

    Pass if there is a long way to go, if it is 3rd and 4+, or if the offense
    is trailing with two minutes or less left in a half. Otherwise run.
    These thresholds were chosen from football common sense before looking at
    any results and were never tuned.
    """
    name = "Hand-written rule of thumb"

    def fit(self, df, y):
        return self

    def predict_proba(self, df):
        return None  # a rule gives a decision, not a probability

    def predict(self, df):
        long_way = df["ydstogo"] >= 7
        third_and_long = (df["down"] == 3) & (df["ydstogo"] >= 4)
        desperate = (df["half_seconds_remaining"] <= 120) & (df["score_differential"] < 0)
        return (long_way | third_and_long | desperate).astype(int).to_numpy()


class LookupTable:
    """Historical pass rate for the same down / distance / field zone.

    This is the strongest non-AI approach we consider: a coach's scouting table.
    It "learns" only by counting, with shrinkage toward the overall rate in
    sparse cells.
    """
    name = "Historical lookup table (down, distance, field zone)"
    _BINS = [0, 1, 2, 3, 5, 7, 10, 15, 100]

    def __init__(self, shrink: float = 20.0):
        self.shrink = shrink

    def _keys(self, df: pd.DataFrame) -> pd.Series:
        dist = pd.cut(df["ydstogo"], bins=self._BINS, labels=False)
        zone = np.select([df["yardline_100"] <= 20, df["yardline_100"] >= 80], [0, 2], default=1)
        return df["down"].astype(int).astype(str) + "|" + dist.astype(str) + "|" + pd.Series(zone, index=df.index).astype(str)

    def fit(self, df, y):
        y = pd.Series(np.asarray(y), index=df.index)
        self.global_ = float(y.mean())
        grouped = y.groupby(self._keys(df)).agg(["sum", "count"])
        self.table_ = (grouped["sum"] + self.shrink * self.global_) / (grouped["count"] + self.shrink)
        return self

    def predict_proba(self, df):
        p = self._keys(df).map(self.table_)
        return p.fillna(self.global_).to_numpy(dtype=float)  # unseen cell -> overall rate

    def predict(self, df):
        return (self.predict_proba(df) >= 0.5).astype(int)


class LookupTableGameScript(LookupTable):
    """The lookup table above, plus the "game script": score margin and clock.

    A smart coach adjusts for being ahead or behind late in a game, so this is
    the fair non-AI opponent for the ML models. Bands were fixed in advance
    and never tuned:
      score:  trailing by 9+ | trailing by 1-8 | tied or leading by 1-8 | leading by 9+
      phase:  last 2 minutes of a half | rest of the 4th quarter | everything else
    """
    name = "Lookup table + game script (score, clock)"

    def _keys(self, df: pd.DataFrame) -> pd.Series:
        score = np.select(
            [df["score_differential"] <= -9, df["score_differential"] < 0, df["score_differential"] <= 8],
            [0, 1, 2], default=3)
        phase = np.select([df["half_seconds_remaining"] <= 120, df["qtr"] == 4], [0, 1], default=2)
        return (super()._keys(df) + "|" + pd.Series(score, index=df.index).astype(str)
                + "|" + pd.Series(phase, index=df.index).astype(str))


# --------------------------------------------------------------------------
# Machine learning models
# --------------------------------------------------------------------------
class SklearnModel:
    """Thin wrapper so sklearn pipelines match the interface above."""

    def __init__(self, name: str, pipeline: Pipeline, engineer: bool):
        self.name = name
        self.pipeline = pipeline
        self.engineer = engineer

    def _prep(self, df):
        return add_engineered(df) if self.engineer else df

    def fit(self, df, y):
        self.pipeline.fit(self._prep(df), np.asarray(y))
        return self

    def predict_proba(self, df):
        return self.pipeline.predict_proba(self._prep(df))[:, 1]

    def predict(self, df):
        return (self.predict_proba(df) >= 0.5).astype(int)


_LR_NUMERIC = [
    "ydstogo", "log_ydstogo", "yardline_100", "game_seconds_remaining",
    "half_seconds_remaining", "score_diff_clip", "posteam_timeouts_remaining",
    "defteam_timeouts_remaining", "goal_to_go", "is_home", "late_trailing",
]
_LR_CATEGORICAL = ["down", "qtr"]


def make_logreg(use_formation: bool, C: float = 1.0) -> SklearnModel:
    numeric = _LR_NUMERIC + (FORMATION_FEATURES if use_formation else [])
    pre = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), _LR_CATEGORICAL),
    ])
    pipe = Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=2000))])
    suffix = " + formation" if use_formation else ""
    return SklearnModel(f"Logistic regression{suffix}", pipe, engineer=True)


def make_hgb(use_formation: bool, learning_rate: float = 0.1,
             max_leaf_nodes: int = 31, seed: int = 0) -> SklearnModel:
    feats = SITUATION_FEATURES + (FORMATION_FEATURES if use_formation else [])
    pre = ColumnTransformer([("keep", "passthrough", feats)])
    clf = HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes,
        max_iter=500, early_stopping=True, n_iter_no_change=20,
        validation_fraction=0.1, random_state=seed,
    )
    suffix = " + formation" if use_formation else ""
    return SklearnModel(f"Gradient boosting{suffix}", Pipeline([("pre", pre), ("clf", clf)]), engineer=False)
