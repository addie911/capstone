"""Model evaluation charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.metrics import precision_recall_curve, roc_curve

from aurora.models.metrics import calibration_table, confusion
from aurora.viz.style import COLORS, FIG_SIZE, FIG_SIZE_WIDE, apply_style


def _save(fig: plt.Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _footer(fig: plt.Figure) -> None:
    fig.text(0.99, 0.01, "Northfield University - Student Success", ha="right", va="bottom",
             fontsize=7, color=COLORS["muted"])


def roc_pr_curves(y_true, y_prob, path: str | Path) -> Path:
    apply_style()
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob).astype(float)
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_WIDE)
    axes[0].plot(fpr, tpr, color=COLORS["primary"], linewidth=2)
    axes[0].plot([0, 1], [0, 1], color=COLORS["muted"], linestyle="--", linewidth=1)
    axes[0].set_title("ROC curve")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[1].plot(recall, precision, color=COLORS["accent"], linewidth=2)
    axes[1].axhline(y.mean(), color=COLORS["muted"], linestyle="--", linewidth=1,
                    label=f"Base rate {y.mean():.1%}")
    axes[1].set_title("Precision-recall curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()
    fig.suptitle("Held-out test performance", fontsize=13, fontweight="bold", color=COLORS["text"])
    _footer(fig)
    return _save(fig, path)


def calibration_plot(y_true, y_prob, path: str | Path) -> Path:
    apply_style()
    table = calibration_table(y_true, y_prob, bins=10)
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    ax.plot([0, 1], [0, 1], color=COLORS["muted"], linestyle="--", linewidth=1, label="Perfect calibration")
    ax.plot(table["predicted"], table["observed"], marker="o", color=COLORS["primary"], linewidth=2, label="Model")
    ax.fill_between(table["predicted"], table["predicted"], table["observed"], color=COLORS["accent"], alpha=0.15)
    ax.set_title("Calibration by predicted-probability decile")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed at-risk rate")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend(loc="upper left")
    _footer(fig)
    return _save(fig, path)


def confusion_plot(y_true, y_prob, threshold: float, path: str | Path) -> Path:
    apply_style()
    counts = confusion(y_true, y_prob, threshold)
    matrix = np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    image = ax.imshow(matrix, cmap="Blues")
    labels = [["True negative", "False positive"], ["False negative", "True positive"]]
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i, j]:,}\n{labels[i][j]}", ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() * 0.55 else COLORS["text"], fontsize=9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted on track", "Predicted at risk"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual on track", "Actual at risk"])
    ax.grid(False)
    ax.set_title(f"Confusion matrix at threshold {threshold:.2f}")
    _footer(fig)
    return _save(fig, path)


def threshold_tradeoff(table: pd.DataFrame, chosen: float, path: str | Path) -> Path:
    apply_style()
    fig, ax = plt.subplots(figsize=FIG_SIZE_WIDE)
    for column, color in (("precision", COLORS["primary"]), ("recall", COLORS["accent"]), ("f2", COLORS["ok"])):
        ax.plot(table["threshold"], table[column], marker="o", markersize=3, color=color, label=column.title())
    ax.axvline(chosen, color=COLORS["risk"], linestyle="--", linewidth=1.2)
    ax.text(chosen + 0.01, 0.02, f"Chosen t={chosen:.2f}", color=COLORS["risk"], fontsize=8)
    ax.set_title("Precision, recall and F2 across thresholds (validation)")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()
    _footer(fig)
    return _save(fig, path)


def feature_importance_plot(importance: pd.DataFrame, path: str | Path, top: int = 20) -> Path:
    apply_style()
    frame = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    ax.barh(frame["feature"], frame["importance_mean"], color=COLORS["primary"],
            xerr=frame.get("importance_std"), error_kw={"ecolor": COLORS["muted"], "linewidth": 0.8})
    ax.set_title(f"Top {min(top, len(importance))} features by permutation importance (test)")
    ax.set_xlabel("Drop in PR-AUC when shuffled")
    _footer(fig)
    return _save(fig, path)


def decile_lift_plot(lift: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_SIZE_WIDE)
    axes[0].bar(lift["decile"].astype(str), lift["precision"], color=COLORS["primary"])
    axes[0].axhline(lift["positives"].sum() / lift["n"].sum(), color=COLORS["accent"], linestyle="--",
                    label="Base rate")
    axes[0].set_title("Precision by risk decile (1 = highest risk)")
    axes[0].set_xlabel("Decile")
    axes[0].set_ylabel("At-risk rate")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1.0))
    axes[0].legend()
    axes[1].plot(lift["decile"], lift["cumulative_recall"], marker="o", color=COLORS["ok"])
    axes[1].set_title("Cumulative recall captured by decile")
    axes[1].set_xlabel("Decile")
    axes[1].set_ylabel("Share of all at-risk students")
    axes[1].yaxis.set_major_formatter(PercentFormatter(1.0))
    _footer(fig)
    return _save(fig, path)


def risk_distribution(y_true, y_prob, threshold: float, path: str | Path) -> Path:
    apply_style()
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob).astype(float)
    fig, ax = plt.subplots(figsize=FIG_SIZE)
    bins = np.linspace(0, 1, 41)
    ax.hist(p[y == 0], bins=bins, color=COLORS["ok"], alpha=0.65, label="On track")
    ax.hist(p[y == 1], bins=bins, color=COLORS["risk"], alpha=0.75, label="At risk")
    ax.axvline(threshold, color=COLORS["text"], linestyle="--", linewidth=1.2)
    ax.set_title("Predicted risk by true outcome (test)")
    ax.set_xlabel("Predicted probability of being at risk")
    ax.set_ylabel("Students")
    ax.legend()
    _footer(fig)
    return _save(fig, path)


def slice_plot(slices: pd.DataFrame, path: str | Path) -> Path:
    apply_style()
    frame = slices.sort_values("recall")
    fig, ax = plt.subplots(figsize=(7.6, max(3.0, 0.35 * len(frame))))
    y = np.arange(len(frame))
    ax.barh(y - 0.2, frame["recall"], height=0.38, color=COLORS["primary"], label="Recall")
    ax.barh(y + 0.2, frame["precision"], height=0.38, color=COLORS["accent"], label="Precision")
    ax.set_yticks(y)
    ax.set_yticklabels(frame["slice"], fontsize=8)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_title("Performance by cohort slice (test)")
    ax.legend(loc="lower right")
    _footer(fig)
    return _save(fig, path)
