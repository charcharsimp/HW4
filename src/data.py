"""Download, validate and clean nflverse play-by-play data.

Source: https://github.com/nflverse/nflverse-data/releases/tag/pbp
        (play-by-play produced by the nflfastR project, MIT license)
"""
from __future__ import annotations

import gzip
import http.client
import json
import logging
import shutil
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

import pandas as pd

LOG = logging.getLogger(__name__)

BASE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/"
    "play_by_play_{season}.csv.gz"
)

# Only these columns are read from the 370+ available, which keeps memory small.
USECOLS = [
    "game_id", "season", "week", "season_type", "play_type", "qb_scramble",
    "posteam", "posteam_type", "down", "ydstogo", "yardline_100", "qtr",
    "game_seconds_remaining", "half_seconds_remaining", "score_differential",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining", "goal_to_go",
    "shotgun", "no_huddle",
]

# Columns without which the pipeline cannot run at all.
REQUIRED = [c for c in USECOLS if c not in ("posteam", "week")]

# Pre-snap information only. Nothing here describes what happened ON the play.
SITUATION_FEATURES = [
    "down", "ydstogo", "yardline_100", "qtr", "game_seconds_remaining",
    "half_seconds_remaining", "score_differential",
    "posteam_timeouts_remaining", "defteam_timeouts_remaining",
    "goal_to_go", "is_home",
]
FORMATION_FEATURES = ["shotgun", "no_huddle"]

# The cleaned, model-ready table that is committed with the code (the "evaluation data").
PROCESSED_COLUMNS = (["game_id", "season", "week"] + SITUATION_FEATURES + FORMATION_FEATURES + ["is_pass"])


class DataError(RuntimeError):
    """Raised when data is missing, corrupt, or not in the expected shape."""


# --------------------------------------------------------------------------
# Downloading
# --------------------------------------------------------------------------
def _is_valid_gzip(path: Path) -> bool:
    """True only if the WHOLE file decompresses and passes gzip's CRC check.

    Reading just the first few KB is not enough: a download cut off halfway
    still starts with perfectly valid gzip data.
    """
    try:
        with gzip.open(path, "rb") as fh:
            while fh.read(1 << 20):
                pass
        return True
    except (OSError, EOFError, gzip.BadGzipFile, zlib.error):
        return False


def download_season(season: int, raw_dir: Path, retries: int = 3,
                    timeout: int = 120, backoff: float = 2.0) -> Path | None:
    """Download one season to ``raw_dir`` (cached). Returns None if unpublished.

    Network errors and incomplete or corrupt downloads are retried with backoff.
    The file is written to a temporary name and only renamed once it has been
    fully verified, so a failed transfer never leaves a half file behind.
    """
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / f"play_by_play_{season}.csv.gz"
    if dest.exists():
        if _is_valid_gzip(dest):
            return dest
        LOG.warning("Cached file for %s is corrupt or incomplete; downloading again.", season)
        dest.unlink()

    url = BASE_URL.format(season=season)
    part = dest.with_suffix(".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            LOG.info("Downloading %s (attempt %d)", url, attempt)
            with urllib.request.urlopen(url, timeout=timeout) as resp, open(part, "wb") as out:
                expected = resp.headers.get("Content-Length")
                shutil.copyfileobj(resp, out)
            size = part.stat().st_size
            if expected is not None and size != int(expected):
                raise DataError(f"Incomplete download for {season}: got {size} of {expected} bytes.")
            if not _is_valid_gzip(part):
                raise DataError(f"Downloaded file for {season} is not a valid gzip file.")
            part.replace(dest)
            return dest
        except urllib.error.HTTPError as err:
            if err.code == 404:
                LOG.warning("Season %s is not published (HTTP 404); skipping.", season)
                return None
            last_err = err
        except (urllib.error.URLError, http.client.HTTPException, TimeoutError, DataError, OSError) as err:
            last_err = err
        finally:
            if part.exists():
                part.unlink()
        if attempt < retries:
            time.sleep(backoff ** attempt)
    raise DataError(f"Could not download season {season} after {retries} tries: {last_err}")


# --------------------------------------------------------------------------
# Reading and cleaning
# --------------------------------------------------------------------------
def load_season(path: Path) -> pd.DataFrame:
    """Read one season file and check that the columns we need are present."""
    path = Path(path)
    try:
        df = pd.read_csv(path, usecols=lambda c: c in USECOLS, low_memory=False)
    except (OSError, EOFError, zlib.error, pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        raise DataError(f"Could not read {path.name}: {err}") from err
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"{path.name} is missing required columns: {missing}")
    return df


def clean_pbp(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Keep regulation-time regular-season run/pass plays on downs 1-3 and build the label.

    Returns the cleaned frame and a report of how many rows each step removed,
    which is shown on the webpage so nothing is dropped silently.
    """
    report = {"rows_raw": int(len(df))}

    df = df[df["season_type"] == "REG"]
    report["after_regular_season"] = int(len(df))

    # Only plays that counted. Penalty-nullified plays are tagged "no_play" and are
    # excluded even when the quarterback happened to be scrambling.
    df = df[df["play_type"].isin(["run", "pass"])]
    report["after_run_or_pass"] = int(len(df))

    # Overtime is excluded: the clocks restart (at most 900 s) and the rules differ,
    # so those plays do not mean the same thing as regulation plays with the same clock.
    df = df[df["qtr"].between(1, 4)]
    report["after_regulation_only"] = int(len(df))

    # 4th downs are excluded: teams only run/pass on 4th down when they choose
    # to go for it, a selected sample very different from normal play calling.
    df = df[df["down"].isin([1, 2, 3])]
    report["after_downs_1_to_3"] = int(len(df))

    df = df.copy()
    # nflfastR tags scrambles as runs, but the play CALL was a pass.
    is_scramble = df["qb_scramble"].fillna(0).astype(int) == 1
    df["is_pass"] = ((df["play_type"] == "pass") | is_scramble).astype(int)
    df["is_home"] = (df["posteam_type"] == "home").astype(int)
    for col in ("goal_to_go", "shotgun", "no_huddle"):
        df[col] = df[col].fillna(0).astype(int)

    needed = SITUATION_FEATURES + FORMATION_FEATURES + ["is_pass", "game_id"]
    before = len(df)
    df = df.dropna(subset=needed)
    report["dropped_missing_values"] = int(before - len(df))
    report["rows_final"] = int(len(df))

    df["down"] = df["down"].astype(int)
    df["qtr"] = df["qtr"].astype(int)
    return df.reset_index(drop=True), report


def load_seasons(seasons: list[int], raw_dir: Path) -> tuple[pd.DataFrame, dict]:
    """Download (if needed), load and clean several seasons."""
    raw_dir = Path(raw_dir)
    frames, reports, loaded = [], {}, []
    for season in seasons:
        path = download_season(season, raw_dir)
        if path is None:
            continue
        cleaned, rep = clean_pbp(load_season(path))
        if cleaned.empty:
            LOG.warning("Season %s has no usable plays; skipping.", season)
            continue
        frames.append(cleaned)
        reports[str(season)] = rep
        loaded.append(season)
    if not frames:
        raise DataError("No seasons could be loaded.")
    df = pd.concat(frames, ignore_index=True)[PROCESSED_COLUMNS]
    return df, {"per_season": reports, "loaded": loaded}


# --------------------------------------------------------------------------
# The committed, model-ready table (so results can be reproduced offline)
# --------------------------------------------------------------------------
def _report_path(path: Path) -> Path:
    return path.parent / (path.name.split(".")[0] + ".report.json")


def save_processed(df: pd.DataFrame, path: Path, report: dict) -> None:
    """Write the cleaned table (gzip, fixed timestamp so the bytes are reproducible) + its filter report."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df[PROCESSED_COLUMNS].to_csv(path, index=False, compression={"method": "gzip", "mtime": 0})
    _report_path(path).write_text(json.dumps(report, indent=2, sort_keys=True))


def load_processed(path: Path) -> tuple[pd.DataFrame, dict]:
    """Load the table written by :func:`save_processed`, validating shape and values."""
    path = Path(path)
    if not path.exists() or not _report_path(path).exists():
        raise DataError(f"Processed data not found: expected {path} and {_report_path(path).name}. "
                        "Run without --use-processed once to create them.")
    try:
        df = pd.read_csv(path)
        report = json.loads(_report_path(path).read_text())
    except (OSError, EOFError, zlib.error, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as err:
        raise DataError(f"Could not read processed data {path.name}: {err}") from err
    missing = [c for c in PROCESSED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"{path.name} is missing columns: {missing}")
    if df[PROCESSED_COLUMNS].isna().any().any():
        raise DataError(f"{path.name} contains missing values.")
    if not df["is_pass"].isin([0, 1]).all() or not df["down"].isin([1, 2, 3]).all() \
            or not df["qtr"].between(1, 4).all():
        raise DataError(f"{path.name} contains values outside the expected ranges.")
    return df[PROCESSED_COLUMNS], report


# --------------------------------------------------------------------------
# Splitting
# --------------------------------------------------------------------------
def split_by_season(df: pd.DataFrame, train: list[int], val: list[int], test: list[int]):
    """Split by season, in time order, and verify nothing can leak between the parts.

    Raises DataError if the seasons overlap or are out of order, if any part is
    empty or contains a single class, or if any game appears in two parts.
    """
    for name, seasons in (("train", train), ("validation", val), ("test", test)):
        if not seasons:
            raise DataError(f"No {name} seasons were given.")
    if len(set(train) | set(val) | set(test)) != len(train) + len(val) + len(test):
        raise DataError("Train, validation and test seasons must not overlap.")
    if not (max(train) < min(val) and max(val) < min(test)):
        raise DataError("Seasons must be in time order: train < validation < test.")

    parts = {name: df[df["season"].isin(seasons)].reset_index(drop=True)
             for name, seasons in (("train", train), ("validation", val), ("test", test))}
    for name, part in parts.items():
        if part.empty:
            raise DataError(f"The {name} split is empty (no plays for those seasons).")
        if part["is_pass"].nunique() < 2:
            raise DataError(f"The {name} split contains only one class; it cannot be evaluated.")
    games = {name: set(part["game_id"]) for name, part in parts.items()}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        shared = games[a] & games[b]
        if shared:
            raise DataError(f"{len(shared)} game(s) appear in both the {a} and {b} splits.")
    return parts["train"], parts["validation"], parts["test"]
