"""Static figures for the webpage (matplotlib, light surface, colorblind-safe)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Validated reference palette (blue / orange are categorical slots 1 and 2).
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def model_comparison(rows: list[dict], path: Path):
    """Dot-and-whisker plot of test accuracy and log loss with 95% CIs.

    rows: dicts with keys name, kind ('baseline'|'logreg'|'gbm'), acc, logloss
    (each {mean, lo, hi} or None).
    """
    color = {"baseline": GRAY, "logreg": ORANGE, "gbm": BLUE}
    rows = sorted(rows, key=lambda r: r["acc"]["mean"])  # best ends up on top
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, key, title, _note in (
        (axes[0], "acc", "Accuracy (higher is better)", ""),
        (axes[1], "logloss", "Log loss (lower is better)", ""),
    ):
        for i, r in enumerate(rows):
            m = r[key]
            if m is None:
                ax.text(0.5, i, "n/a (rule gives no probability)", transform=ax.get_yaxis_transform(),
                        va="center", ha="left", fontsize=8, color=INK2)
                continue
            ax.hlines(i, m["lo"], m["hi"], color=color[r["kind"]], linewidth=2)
            ax.plot(m["mean"], i, "o", color=color[r["kind"]], markersize=8,
                    markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(f"{m['mean']:.3f}", (m["hi"], i), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK)
        ax.set_title(title, fontsize=10.5, color=INK, loc="left")
        _style(ax)
    axes[0].set_yticks(range(len(rows)))
    axes[0].set_yticklabels([r["name"] for r in rows], fontsize=9, color=INK)
    fig.tight_layout()
    _save(fig, path)


def calibration(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path):
    """Reliability diagram: predicted P(pass) vs. observed pass rate."""
    colors = {"Gradient boosting": BLUE, "Logistic regression": ORANGE}
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1.2, linestyle=(0, (4, 3)))
    for name, (pred, obs) in curves.items():
        ax.plot(pred, obs, "o-", color=colors.get(name, BLUE), linewidth=2, markersize=6,
                markeredgecolor="white", markeredgewidth=1.2, label=name)
    ax.set_xlabel("Predicted probability of a pass", fontsize=9.5, color=INK2)
    ax.set_ylabel("Observed share of passes", fontsize=9.5, color=INK2)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    ax.text(0.98, 0.04, "dashed line = perfectly calibrated", ha="right", fontsize=8, color=INK2)
    _save(fig, path)


def slice_dumbbell(table, baseline_col: str, model_col: str, baseline_label: str,
                   model_label: str, path: Path):
    """Accuracy by situation: baseline vs. model, sorted by the gap."""
    t = table.copy()
    t["gap"] = t[model_col] - t[baseline_col]
    t = t.sort_values("gap")
    fig, ax = plt.subplots(figsize=(8.2, 0.45 * len(t) + 1.6))
    for i, (_, r) in enumerate(t.iterrows()):
        ax.hlines(i, r[baseline_col], r[model_col], color=AXIS, linewidth=2, zorder=1)
        ax.plot(r[baseline_col], i, "o", color=GRAY, markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, zorder=2, label=baseline_label if i == 0 else None)
        ax.plot(r[model_col], i, "o", color=BLUE, markersize=8, markeredgecolor="white",
                markeredgewidth=1.5, zorder=2, label=model_label if i == 0 else None)
    ax.set_yticks(range(len(t)))
    ax.set_yticklabels([f"{r['slice']}  (n={int(r['n_plays']):,})" for _, r in t.iterrows()],
                       fontsize=9, color=INK)
    ax.set_xlabel("Accuracy on held-out test seasons", fontsize=9.5, color=INK2)
    _style(ax)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2)
    _save(fig, path)


def importance_bars(names: list[str], values: list[float], path: Path):
    """Permutation importance: how much log loss worsens when a feature is shuffled."""
    order = np.argsort(values)
    fig, ax = plt.subplots(figsize=(5.2, 0.34 * len(names) + 1.2))
    ax.barh(np.arange(len(names)), np.array(values)[order], color=BLUE, height=0.55)
    ax.set_yticks(np.arange(len(names)))
    ax.set_yticklabels(np.array(names)[order], fontsize=9, color=INK)
    ax.set_xlabel("Increase in log loss when shuffled", fontsize=9.5, color=INK2)
    _style(ax)
    _save(fig, path)
