"""Turn results/*.csv into the three README figures and results/tables.md.

Run after scripts/run_experiments.py. Reads only the committed CSVs, so the
figures can be regenerated in seconds without refitting anything.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from molprop.applicability import SIMILARITY_BIN_LABELS  # noqa: E402
from molprop.models import PRETTY_MODEL_NAMES  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS = REPO_ROOT / "results"

DATASET_TITLES = {
    "esol": "ESOL solubility (n = 1117)",
    "lipo": "Lipophilicity logD (n = 4200)",
}
DATASET_UNITS = {"esol": "RMSE (log mol/L)", "lipo": "RMSE (log units)"}
SPLIT_ORDER = ["random", "scaffold", "cluster"]
SPLIT_LABELS = {
    "random": "random",
    "scaffold": "scaffold",
    "cluster": "cluster",
}
MODEL_ORDER = ["mean", "ridge", "random_forest", "gradient_boosting"]
SHORT_MODEL = {
    "mean": "train mean",
    "ridge": "ridge",
    "random_forest": "random\nforest",
    "gradient_boosting": "gradient\nboosting",
}

# Blue / orange / grey: safe under deuteranopia and in greyscale, and each
# split also gets its own hatch so colour is never the only cue (rule 4.7).
SPLIT_COLOURS = {"random": "#9EB8D9", "scaffold": "#6B6B6B", "cluster": "#C25E00"}
SPLIT_HATCH = {"random": "", "scaffold": "///", "cluster": "..."}
SPLIT_MARKER = {"random": "o", "scaffold": "s", "cluster": "^"}
SPLIT_DASH = {"random": (0, (1, 1)), "scaffold": (0, (4, 2)), "cluster": "-"}
META_GREY = "#6B6B6B"

BASE, SMALL, TINY = 9, 8, 7


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": BASE,
            "axes.titlesize": BASE,
            "axes.labelsize": BASE,
            "legend.fontsize": SMALL,
            "xtick.labelsize": TINY,
            "ytick.labelsize": TINY,
            "axes.titlelocation": "left",
            "axes.titleweight": "regular",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "legend.frameon": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def panel_letter(ax, letter: str) -> None:
    ax.text(
        -0.14, 1.04, letter, transform=ax.transAxes,
        fontsize=BASE + 1, fontweight="bold", va="bottom", ha="left",
    )


def figure_rmse_by_split(summary: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    width = 0.26
    for ax, dataset, letter in zip(axes, ["esol", "lipo"], "ab"):
        sub = summary[summary["dataset"] == dataset]
        x = np.arange(len(MODEL_ORDER))
        for k, split in enumerate(SPLIT_ORDER):
            rows = sub[sub["split"] == split].set_index("model").reindex(MODEL_ORDER)
            ax.bar(
                x + (k - 1) * width, rows["rmse_mean"], width,
                yerr=rows["rmse_std"], capsize=2,
                color=SPLIT_COLOURS[split], hatch=SPLIT_HATCH[split],
                edgecolor="black", linewidth=0.5,
                error_kw={"elinewidth": 0.8, "ecolor": "black"},
                label=SPLIT_LABELS[split] if letter == "a" else None,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT_MODEL[m] for m in MODEL_ORDER])
        ax.set_ylabel(DATASET_UNITS[dataset])
        ax.set_title(DATASET_TITLES[dataset])
        ax.margins(y=0.12)
        panel_letter(ax, letter)
    axes[0].text(
        0.02, 0.97, "↓ lower = better", transform=axes[0].transAxes,
        fontsize=TINY, color=META_GREY, va="top", ha="left",
    )
    axes[0].legend(title="split", loc="upper right", ncol=1, title_fontsize=SMALL)
    fig.suptitle(
        "How much of a model's skill survives a harder split?",
        x=0.01, ha="left", fontsize=BASE,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out)
    plt.close(fig)


def figure_error_vs_similarity(bins: pd.DataFrame, out: Path, model: str) -> None:
    fig, axes = plt.subplots(
        2, 2, figsize=(7.2, 4.6), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.18},
    )
    xs = np.arange(len(SIMILARITY_BIN_LABELS))
    for col, (dataset, letter) in enumerate(zip(["esol", "lipo"], "ab")):
        top, bottom = axes[0, col], axes[1, col]
        sub = bins[(bins["dataset"] == dataset) & (bins["model"] == model)]
        for split in SPLIT_ORDER:
            rows = sub[sub["split"] == split].set_index("bin").reindex(
                SIMILARITY_BIN_LABELS
            )
            keep = rows["n"] >= 20  # don't draw a point from a handful of molecules
            top.plot(
                xs[keep.to_numpy()], rows.loc[keep, "rmse"],
                marker=SPLIT_MARKER[split], linestyle=SPLIT_DASH[split],
                color=SPLIT_COLOURS[split], markersize=4, linewidth=1.4,
                markeredgecolor="black", markeredgewidth=0.4,
                label=SPLIT_LABELS[split] if col == 0 else None,
            )
            bottom.plot(
                xs, rows["n"].fillna(0),
                marker=SPLIT_MARKER[split], linestyle=SPLIT_DASH[split],
                color=SPLIT_COLOURS[split], markersize=3.5, linewidth=1.2,
                markeredgecolor="black", markeredgewidth=0.4,
            )
        top.set_title(DATASET_TITLES[dataset])
        top.set_ylabel(DATASET_UNITS[dataset])
        top.margins(y=0.12)
        panel_letter(top, letter)
        bottom.set_yscale("log")
        bottom.set_ylabel("test molecules\n(all 5 seeds)")
        bottom.set_xticks(xs)
        bottom.set_xticklabels(SIMILARITY_BIN_LABELS)
        bottom.margins(y=0.2)
    axes[0, 0].text(
        0.02, 0.07, "↓ lower = better", transform=axes[0, 0].transAxes,
        fontsize=TINY, color=META_GREY, va="bottom", ha="left",
    )
    axes[0, 0].legend(title="split", loc="upper right", title_fontsize=SMALL)
    fig.suptitle(
        f"{PRETTY_MODEL_NAMES[model]}: error against distance from the training set",
        x=0.01, ha="left", fontsize=BASE,
    )
    fig.supxlabel(
        "Tanimoto similarity to the nearest training molecule", fontsize=BASE, y=0.01
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.945))
    fig.savefig(out)
    plt.close(fig)


def figure_cutoff(cutoff: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    grouped = (
        cutoff.groupby(["dataset", "cutoff"])
        .agg(
            rmse_mean=("rmse", "mean"),
            rmse_std=("rmse", "std"),
            similarity=("mean_nn_similarity", "mean"),
            n_groups=("n_groups", "first"),
        )
        .reset_index()
    )
    colours = {"esol": "#C25E00", "lipo": "#1F4E79"}
    markers = {"esol": "o", "lipo": "s"}
    for ax, (field, ylabel, letter) in zip(
        axes,
        [
            ("rmse_mean", "RMSE of gradient boosting", "a"),
            ("similarity", "mean Tanimoto similarity\nto nearest training molecule", "b"),
        ],
    ):
        for dataset in ["esol", "lipo"]:
            rows = grouped[grouped["dataset"] == dataset]
            if field == "rmse_mean":
                ax.errorbar(
                    rows["cutoff"], rows[field], yerr=rows["rmse_std"],
                    marker=markers[dataset], color=colours[dataset],
                    capsize=2, linewidth=1.4, markersize=4,
                    markeredgecolor="black", markeredgewidth=0.4,
                )
            else:
                ax.plot(
                    rows["cutoff"], rows[field], marker=markers[dataset],
                    color=colours[dataset], linewidth=1.4, markersize=4,
                    markeredgecolor="black", markeredgewidth=0.4,
                )
            ax.annotate(
                DATASET_TITLES[dataset].split(" (")[0],
                (rows["cutoff"].iloc[-1], rows[field].iloc[-1]),
                xytext=(4, 0), textcoords="offset points",
                fontsize=SMALL, color=colours[dataset], va="center",
            )
        ax.set_xlabel("Butina cutoff (Tanimoto distance)")
        ax.set_ylabel(ylabel)
        ax.axvline(0.65, color=META_GREY, linewidth=0.8, linestyle=(0, (2, 2)))
        ax.margins(x=0.18, y=0.15)
        panel_letter(ax, letter)
    axes[0].text(
        0.02, 0.97, "cutoff used\nin the table", transform=axes[0].transAxes,
        fontsize=TINY, color=META_GREY, va="top", ha="left",
    )
    fig.suptitle(
        "Cutoff sensitivity: Lipophilicity gets harder, ESOL does not\n(gradient boosting, 5 seeds, mean ± sd)",
        x=0.01, ha="left", fontsize=BASE,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(out)
    plt.close(fig)


def significance(runs: pd.DataFrame) -> pd.DataFrame:
    """Welch t-test of each harder split against the random split, over seeds.

    Five seeds is few, so this is a sanity check and not a strong test; it is
    here so that no claim of "significantly worse" in the README rests on
    eyeballing error bars.
    """
    rows = []
    for (dataset, model), group in runs.groupby(["dataset", "model"]):
        reference = group[group["split"] == "random"]["rmse"]
        for split in ["scaffold", "cluster"]:
            other = group[group["split"] == split]["rmse"]
            t, p = stats.ttest_ind(other, reference, equal_var=False)
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "split": split,
                    "rmse_random": reference.mean(),
                    "rmse_split": other.mean(),
                    "welch_t": t,
                    "p_value": p,
                }
            )
    return pd.DataFrame(rows)


def markdown_tables(summary: pd.DataFrame, bins: pd.DataFrame, runs: pd.DataFrame,
                    split_stats: pd.DataFrame, sig: pd.DataFrame) -> str:
    lines: list[str] = []
    for dataset in ["esol", "lipo"]:
        unit = "log mol/L" if dataset == "esol" else "log units"
        lines.append(f"\n### {DATASET_TITLES[dataset]} — RMSE ({unit}), mean ± sd over 5 seeds\n")
        lines.append("| Model | random | scaffold | cluster | scaffold vs random | cluster vs random |")
        lines.append("|---|---|---|---|---|---|")
        sub = summary[summary["dataset"] == dataset]
        for model in MODEL_ORDER:
            cells = []
            changes = []
            for split in SPLIT_ORDER:
                row = sub[(sub["split"] == split) & (sub["model"] == model)].iloc[0]
                cells.append(f"{row['rmse_mean']:.3f} ± {row['rmse_std']:.3f}")
                if split != "random":
                    changes.append(f"{row['rmse_change_pct']:+.0f} %")
            lines.append(
                f"| {PRETTY_MODEL_NAMES[model]} | " + " | ".join(cells) + " | "
                + " | ".join(changes) + " |"
            )
        lines.append(f"\n_R² on the same runs (mean over seeds):_\n")
        lines.append("| Model | random | scaffold | cluster |")
        lines.append("|---|---|---|---|")
        for model in MODEL_ORDER:
            cells = [
                f"{sub[(sub['split'] == s) & (sub['model'] == model)].iloc[0]['r2_mean']:.3f}"
                for s in SPLIT_ORDER
            ]
            lines.append(f"| {PRETTY_MODEL_NAMES[model]} | " + " | ".join(cells) + " |")

    lines.append("\n### Split statistics\n")
    lines.append("| Dataset | Split | Groups | Largest group | Molecules in singleton groups | Mean nearest-neighbour similarity of test set |")
    lines.append("|---|---|---|---|---|---|")
    sim = (
        runs.groupby(["dataset", "split"])["mean_nn_similarity"].mean().to_dict()
    )
    for dataset in ["esol", "lipo"]:
        for split in SPLIT_ORDER:
            if split == "random":
                lines.append(
                    f"| {dataset} | random | — | — | — | {sim[(dataset, split)]:.3f} |"
                )
                continue
            row = split_stats[
                (split_stats["dataset"] == dataset) & (split_stats["split"] == split)
            ].iloc[0]
            lines.append(
                f"| {dataset} | {split} | {row['n_groups']} | {row['largest_group']} | "
                f"{100 * row['fraction_in_singletons']:.0f} % | {sim[(dataset, split)]:.3f} |"
            )

    lines.append("\n### Welch t-test against the random split (5 seeds)\n")
    lines.append("| Dataset | Model | Split | RMSE (random) | RMSE (split) | p |")
    lines.append("|---|---|---|---|---|---|")
    for _, row in sig.sort_values(["dataset", "model", "split"]).iterrows():
        lines.append(
            f"| {row['dataset']} | {PRETTY_MODEL_NAMES[row['model']]} | {row['split']} | "
            f"{row['rmse_random']:.3f} | {row['rmse_split']:.3f} | {row['p_value']:.4f} |"
        )

    lines.append("\n### Error against similarity to the nearest training molecule\n")
    lines.append("Gradient boosting, all three splits and all five seeds pooled.\n")
    lines.append("| Dataset | Similarity bin | Test molecules | RMSE | Bias |")
    lines.append("|---|---|---|---|---|")
    gb = bins[bins["model"] == "gradient_boosting"]
    for dataset in ["esol", "lipo"]:
        sub = gb[gb["dataset"] == dataset].groupby("bin", observed=False).agg(
            n=("n", "sum"),
            rmse=("rmse", lambda s: np.nan),
        )
        pooled = (
            gb[gb["dataset"] == dataset]
            .assign(sse=lambda d: d["rmse"] ** 2 * d["n"], bias_sum=lambda d: d["bias"] * d["n"])
            .groupby("bin", observed=False)
            .agg(n=("n", "sum"), sse=("sse", "sum"), bias_sum=("bias_sum", "sum"))
        )
        for label in SIMILARITY_BIN_LABELS:
            row = pooled.loc[label]
            if row["n"] == 0:
                lines.append(f"| {dataset} | {label} | 0 | — | — |")
                continue
            lines.append(
                f"| {dataset} | {label} | {int(row['n'])} | "
                f"{np.sqrt(row['sse'] / row['n']):.3f} | {row['bias_sum'] / row['n']:+.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()

    style()
    figdir = args.results / "figures"
    figdir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(args.results / "summary.csv")
    bins = pd.read_csv(args.results / "error_by_similarity.csv")
    runs = pd.read_csv(args.results / "runs.csv")
    split_stats = pd.read_csv(args.results / "split_stats.csv")

    figure_rmse_by_split(summary, figdir / "fig_rmse_by_split.png")
    figure_error_vs_similarity(
        bins, figdir / "fig_error_vs_similarity.png", "gradient_boosting"
    )
    cutoff_path = args.results / "cutoff_sensitivity.csv"
    if cutoff_path.exists():
        figure_cutoff(pd.read_csv(cutoff_path), figdir / "fig_cutoff_sensitivity.png")

    sig = significance(runs)
    sig.to_csv(args.results / "significance.csv", index=False)

    (args.results / "tables.md").write_text(
        markdown_tables(summary, bins, runs, split_stats, sig)
    )
    print(f"wrote figures to {figdir} and {args.results / 'tables.md'}")


if __name__ == "__main__":
    main()
