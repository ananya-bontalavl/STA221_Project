from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CONDITIONS = ["clean", "rotated", "gaussian_noise", "gaussian_blur", "brightness_contrast"]
COND_LABEL = {
    "clean": "Clean",
    "rotated": "Rotated",
    "gaussian_noise": "Gaussian noise",
    "gaussian_blur": "Gaussian blur",
    "brightness_contrast": "Brightness/contrast",
}
MODELS = ["resnet18", "efficientnet_b0", "vit"]
MODEL_LABEL = {"resnet18": "ResNet-18", "efficientnet_b0": "EfficientNet-B0", "vit": "ViT-B/16"}

# Categorical slots in fixed order (validated: adjacent CVD dE >= 11.8; the 3
# model colours also pass all-pairs). Every bar carries a value label because
# slots 2-5 sit below 3:1 contrast on white.
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
COND_COLOR = dict(zip(CONDITIONS, PALETTE))
MODEL_COLOR = dict(zip(MODELS, PALETTE[:3]))

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"
# Sequential blue ramp (100 -> 700) for magnitudes; orange ramp for "accuracy lost".
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list(
    "seq_orange", ["#ffffff", "#fde0cf", "#f9b48c", "#f47230", "#c4531a", "#8a3609"])

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.edgecolor": "#bbbbbb", "axes.titleweight": "bold", "axes.titlesize": 12,
    "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "legend.frameon": False, "font.size": 9, "savefig.dpi": 200, "savefig.bbox": "tight",
})


# --------------------------------------------------------------------- helpers
def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def ink_for(value: float, threshold: float = 0.55) -> str:
    return "#ffffff" if value >= threshold else TEXT


def pct_text(frac: float, count: int) -> str:
    if count == 0:
        return ""
    p = 100 * frac
    return "<1" if p < 1 else f"{p:.0f}"


def row_normalise(cm: np.ndarray) -> np.ndarray:
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)


def draw_cm(ax: plt.Axes, cm: np.ndarray, classes: list[str], title: str,
            show_ylabels: bool = True, fontsize: float = 7.5) -> plt.cm.ScalarMappable:
    norm = row_normalise(cm)
    im = ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1)
    k = len(classes)
    for i in range(k):
        for j in range(k):
            t = pct_text(norm[i, j], cm[i, j])
            if t:
                ax.text(j, i, t, ha="center", va="center", fontsize=fontsize, color=ink_for(norm[i, j]))
    ax.set_xticks(range(k), classes, rotation=45, ha="right")
    ax.set_yticks(range(k), classes if show_ylabels else [])
    ax.set_xlabel("Predicted class")
    if show_ylabels:
        ax.set_ylabel("True class")
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"{title}  ·  acc {acc:.1%}")
    ax.set_xticks(np.arange(-.5, k), minor=True)
    ax.set_yticks(np.arange(-.5, k), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    return im


def bar_labels(ax: plt.Axes, bars, values, fmt="{:.1%}", fontsize=8, rotation=0, pad=0.008) -> None:
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + pad, fmt.format(v),
                ha="center", va="bottom", fontsize=fontsize, color=TEXT, rotation=rotation)


# ------------------------------------------------------------ per-model plots
def plot_model(key: str, cms: dict, summary: pd.DataFrame, per_class: pd.DataFrame,
               classes: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    name = MODEL_LABEL.get(key, key)
    conds = [c for c in CONDITIONS if c in cms]

    # 1. one confusion matrix per condition
    for c in conds:
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        im = draw_cm(ax, np.array(cms[c]), classes, f"{name} — {COND_LABEL[c]}", fontsize=8.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Share of true class (%)")
        cb.set_ticks([0, .25, .5, .75, 1], labels=["0", "25", "50", "75", "100"])
        cb.outline.set_visible(False)
        fig.savefig(out / f"cm_{c}.png")
        plt.close(fig)

    # 1b. all five side by side
    fig, axes = plt.subplots(1, len(conds), figsize=(5.0 * len(conds), 5.6), constrained_layout=True)
    for i, (ax, c) in enumerate(zip(np.atleast_1d(axes), conds)):
        im = draw_cm(ax, np.array(cms[c]), classes, COND_LABEL[c], show_ylabels=i == 0, fontsize=7)
    cb = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01)
    cb.set_label("Share of true class (%)")
    cb.outline.set_visible(False)
    fig.suptitle(f"{name} — confusion matrices (row-normalised, %)", fontsize=14, fontweight="bold")
    fig.savefig(out / "cm_all_conditions.png")
    plt.close(fig)

    # 2. super confusion matrix: rows = (true class, condition), cols = predicted class
    k, m = len(classes), len(conds)
    big = np.zeros((k * m, k), dtype=int)
    for ci, cls in enumerate(classes):
        for mi, c in enumerate(conds):
            big[ci * m + mi] = np.array(cms[c])[ci]
    norm = row_normalise(big)
    fig, ax = plt.subplots(figsize=(9.5, 0.27 * k * m + 2.2))
    im = ax.imshow(norm, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for r in range(k * m):
        for j in range(k):
            t = pct_text(norm[r, j], big[r, j])
            if t:
                ax.text(j, r, t, ha="center", va="center", fontsize=6.5, color=ink_for(norm[r, j]))
        # highlight the diagonal cell (the correct class) of each row
        ci = r // m
        ax.add_patch(plt.Rectangle((ci - .5, r - .5), 1, 1, fill=False, edgecolor=TEXT, linewidth=0.9))
    ax.set_yticks(range(k * m), [COND_LABEL[c] for _ in classes for c in conds], fontsize=7)
    ax.set_xticks(range(k), classes, rotation=45, ha="right")
    ax.xaxis.set_ticks_position("top")
    ax.xaxis.set_label_position("top")
    plt.setp(ax.get_xticklabels(), ha="left", rotation=45)
    ax.set_xlabel("Predicted class")
    for ci, cls in enumerate(classes):  # class block labels + separators
        ax.text(-3.6, ci * m + (m - 1) / 2, cls, ha="right", va="center", fontsize=9,
                fontweight="bold", color=TEXT, transform=ax.transData, clip_on=False)
        if ci:
            ax.axhline(ci * m - .5, color=TEXT, linewidth=1.4)
    ax.set_xticks(np.arange(-.5, k), minor=True)
    ax.grid(which="minor", axis="x", color=SURFACE, linewidth=1)
    ax.tick_params(which="minor", length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Share of (true class, condition) row (%)")
    cb.set_ticks([0, .25, .5, .75, 1], labels=["0", "25", "50", "75", "100"])
    cb.outline.set_visible(False)
    ax.set_title(f"{name} — super confusion matrix (true class × condition vs. predicted)\n"
                 "outlined cell = correct class", fontsize=12, pad=12)
    fig.savefig(out / "super_confusion_matrix.png")
    plt.close(fig)

    # 3. accuracy per condition
    s = summary[summary.model == key].set_index("condition").loc[conds]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    x = np.arange(len(conds))
    err = np.vstack([s.accuracy - s.acc_ci_low, s.acc_ci_high - s.accuracy])
    bars = ax.bar(x, s.accuracy, width=0.62, color=[COND_COLOR[c] for c in conds],
                  edgecolor=SURFACE, linewidth=1)
    ax.errorbar(x, s.accuracy, yerr=err, fmt="none", ecolor=TEXT_2, elinewidth=1, capsize=3)
    bar_labels(ax, bars, s.accuracy, pad=0.025)
    ax.set_xticks(x, [COND_LABEL[c] for c in conds])
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{name} — test accuracy by condition (n = {int(s.n.iloc[0])}, 95% CI)")
    style_axes(ax)
    fig.savefig(out / "accuracy_by_condition.png")
    plt.close(fig)

    # 4a. per-class accuracy grouped by condition
    pc = per_class[per_class.model == key].pivot(index="class", columns="condition", values="accuracy")
    pc = pc.loc[classes, conds]
    fig, ax = plt.subplots(figsize=(15, 5.2))
    w = 0.8 / len(conds)
    for i, c in enumerate(conds):
        xs = np.arange(k) + (i - (len(conds) - 1) / 2) * w
        bars = ax.bar(xs, pc[c], width=w, color=COND_COLOR[c], edgecolor=SURFACE, linewidth=1,
                      label=COND_LABEL[c])
        bar_labels(ax, bars, pc[c], fmt="{:.0%}", fontsize=6.5, rotation=90, pad=0.012)
    ax.set_xticks(range(k), classes, rotation=20, ha="right")
    ax.set_ylim(0, 1.14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Per-class accuracy (recall)")
    ax.set_title(f"{name} — per-class accuracy by condition")
    ax.legend(ncol=len(conds), loc="upper center", bbox_to_anchor=(0.5, -0.2))
    style_axes(ax)
    fig.savefig(out / "accuracy_by_class.png")
    plt.close(fig)

    # 4b. same numbers as a heatmap (easier to scan)
    plot_heatmap(pc.T.rename(index=COND_LABEL), f"{name} — per-class accuracy (%)",
                 out / "accuracy_by_class_heatmap.png", xlabel="True class", ylabel="Condition")


def plot_heatmap(df: pd.DataFrame, title: str, path: Path, xlabel: str = "", ylabel: str = "",
                 cmap=BLUES, vmin: float = 0, vmax: float = 1, row_groups: int | None = None,
                 cbar_label: str = "Accuracy (%)") -> None:
    h, w = df.shape
    fig, ax = plt.subplots(figsize=(1.0 * w + 3.2, 0.48 * h + 2.0))
    im = ax.imshow(df.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(h):
        for j in range(w):
            v = df.values[i, j]
            ax.text(j, i, f"{100 * v:.1f}", ha="center", va="center", fontsize=8,
                    color=ink_for((v - vmin) / (vmax - vmin)))
    ax.set_xticks(range(w), df.columns, rotation=30, ha="right")
    ax.set_yticks(range(h), df.index)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(-.5, w), minor=True)
    ax.set_yticks(np.arange(-.5, h), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    if row_groups:
        for r in range(row_groups, h, row_groups):
            ax.axhline(r - .5, color=TEXT, linewidth=1.4)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label(cbar_label)
    cb.formatter = plt.FuncFormatter(lambda v, _: f"{100 * v:.0f}")
    cb.update_ticks()
    cb.outline.set_visible(False)
    ax.set_title(title)
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------- comparison plots
def plot_comparison(summary: pd.DataFrame, per_class: pd.DataFrame, classes: list[str], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    models = [m for m in MODELS if m in set(summary.model)]
    conds = [c for c in CONDITIONS if c in set(summary.condition)]
    nm = len(models)

    acc = summary.pivot(index="condition", columns="model", values="accuracy").loc[conds, models]
    lo = summary.pivot(index="condition", columns="model", values="acc_ci_low").loc[conds, models]
    hi = summary.pivot(index="condition", columns="model", values="acc_ci_high").loc[conds, models]
    table = acc.rename(index=COND_LABEL, columns=MODEL_LABEL)
    table.to_csv(out / "accuracy_by_condition.csv", float_format="%.4f")

    # A. accuracy by condition, models side by side
    fig, ax = plt.subplots(figsize=(11, 5))
    w = 0.8 / nm
    for i, m in enumerate(models):
        xs = np.arange(len(conds)) + (i - (nm - 1) / 2) * w
        bars = ax.bar(xs, acc[m], width=w, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=1,
                      label=MODEL_LABEL[m])
        ax.errorbar(xs, acc[m], yerr=np.vstack([acc[m] - lo[m], hi[m] - acc[m]]), fmt="none",
                    ecolor=TEXT_2, elinewidth=0.9, capsize=2)
        bar_labels(ax, bars, acc[m], fontsize=7.5, pad=0.02)
    ax.set_xticks(range(len(conds)), [COND_LABEL[c] for c in conds])
    ax.set_ylim(0, 1.1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Accuracy")
    ax.set_title("Test accuracy by condition — model comparison (95% CI)")
    ax.legend(ncol=nm, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    style_axes(ax)
    fig.savefig(out / "accuracy_by_condition.png")
    plt.close(fig)

    # B. accuracy drop relative to clean
    corrupt = [c for c in conds if c != "clean"]
    if "clean" in conds and corrupt:
        drop = acc.loc["clean"] - acc.loc[corrupt]
        fig, ax = plt.subplots(figsize=(10, 4.8))
        for i, m in enumerate(models):
            xs = np.arange(len(corrupt)) + (i - (nm - 1) / 2) * w
            bars = ax.bar(xs, drop[m], width=w, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=1,
                          label=MODEL_LABEL[m])
            bar_labels(ax, bars, drop[m], fmt="{:.1%}", fontsize=7.5, pad=0.01)
        ax.set_xticks(range(len(corrupt)), [COND_LABEL[c] for c in corrupt])
        ax.set_ylim(0, max(0.05, float(drop.values.max())) * 1.15)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.0f} pp"))
        ax.set_ylabel("Accuracy lost vs. clean (percentage points)")
        ax.set_title("Robustness — accuracy drop from clean test set (lower is better)")
        ax.legend(ncol=nm, loc="upper center", bbox_to_anchor=(0.5, -0.08))
        style_axes(ax)
        fig.savefig(out / "accuracy_drop_by_condition.png")
        plt.close(fig)

    # C. per-class accuracy, one panel per condition (horizontal grouped bars)
    pc = per_class.pivot_table(index=["condition", "class"], columns="model", values="accuracy")
    pc.rename(columns=MODEL_LABEL).to_csv(out / "accuracy_by_class.csv", float_format="%.4f")
    k = len(classes)
    fig, axes = plt.subplots(1, len(conds), figsize=(4.3 * len(conds), 7.2), sharey=True,
                             constrained_layout=True)
    h = 0.8 / nm
    for ax, c in zip(np.atleast_1d(axes), conds):
        d = pc.loc[c].loc[classes]
        for i, m in enumerate(models):
            ys = np.arange(k) + (i - (nm - 1) / 2) * h
            bars = ax.barh(ys, d[m], height=h, color=MODEL_COLOR[m], edgecolor=SURFACE, linewidth=1,
                           label=MODEL_LABEL[m])
            for b, v in zip(bars, d[m]):
                ax.text(b.get_width() + 0.015, b.get_y() + b.get_height() / 2, f"{v:.0%}",
                        va="center", fontsize=6.5, color=TEXT)
        ax.set_yticks(range(k), classes)
        ax.invert_yaxis()
        ax.set_xlim(0, 1.2)
        ax.set_xticks([0, .25, .5, .75, 1], ["0", "25", "50", "75", "100%"])
        ax.set_title(COND_LABEL[c])
        style_axes(ax, grid_axis="x")
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=nm, loc="lower center", bbox_to_anchor=(0.5, -0.05))
    fig.suptitle("Per-class accuracy by condition — model comparison", fontsize=14, fontweight="bold")
    fig.savefig(out / "accuracy_by_class.png")
    plt.close(fig)

    # D. one heatmap: rows = condition x model, cols = class
    rows = [(c, m) for c in conds for m in models]
    grid = pd.DataFrame([pc.loc[c].loc[classes, m].values for c, m in rows], columns=classes,
                        index=[f"{COND_LABEL[c]} · {MODEL_LABEL[m]}" for c, m in rows])
    plot_heatmap(grid, "Per-class accuracy (%) — all models and conditions",
                 out / "accuracy_by_class_heatmap.png", xlabel="True class", row_groups=nm)

    # E. compact overview heatmap: model x condition
    plot_heatmap(table.T, "Overall accuracy (%) — model × condition", out / "accuracy_heatmap.png",
                 xlabel="Condition")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-dir", type=Path, default=Path("outputs/evaluation"))
    args = ap.parse_args()

    summary = pd.read_csv(args.eval_dir / "summary.csv")
    per_class = pd.read_csv(args.eval_dir / "per_class.csv")
    cm_data = json.loads((args.eval_dir / "confusion_matrices.json").read_text())
    classes = cm_data["classes"]

    for key, cms in cm_data["matrices"].items():
        plot_model(key, cms, summary, per_class, classes, args.eval_dir / key / "plots")
        print(f"[ok] {MODEL_LABEL.get(key, key)} plots -> {args.eval_dir / key / 'plots'}")
    plot_comparison(summary, per_class, classes, args.eval_dir / "comparison")
    print(f"[ok] comparison plots -> {args.eval_dir / 'comparison'}")


if __name__ == "__main__":
    main()
