"""README charts and headline numbers, from results_summary/ and assets/renders/.

    python scripts/make_figures.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from extract_parcel_scores import ROOT

BG, INK, DIM, LINE = "#101114", "#efefef", "#a3a3a8", "#2c2d33"
BLUE, ORANGE = "#338ced", "#e76624"
HEAT = LinearSegmentedColormap.from_list("r", ["#2b7de6", "#85858a", "#f4513a"])
DEPTH = {"BERT-base": 12, "GPT-2": 12, "OPT-125M": 12, "XLM-RoBERTa": 12,
         "OPT-350M": 24, "OPT-1.3B": 24, "Mamba-130M": 24, "Mamba-370M": 48}
LANGUAGE = ["STG_L", "STG_R", "PSTG_L", "PSTG_R", "MTG_L", "MTG_R", "PSMG_L", "PSMG_R",
            "IFG_opercularis_L", "IFG_triangularis_L", "IFG_orbitalis_L", "AG_L",
            "STG_L_pole", "MTG_L_pole"]

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": INK, "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "axes.edgecolor": LINE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "grid.color": LINE, "font.size": 11,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
})


def save(fig, name):
    fig.savefig(ROOT / "assets" / name, dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def layer_profiles(layers):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.6), sharex=True, sharey=True)
    fig.subplots_adjust(hspace=0.45, wspace=0.12)
    for ax, (model, depth) in zip(axes.flat, DEPTH.items()):
        for other in DEPTH:
            d = layers[layers.model == other]
            ax.plot(d.layer, d.mean_r, color="#3f4047", lw=1)
        d = layers[layers.model == model]
        top = d.loc[d.mean_r.idxmax()]
        ax.plot(d.layer, d.mean_r, color=BLUE, lw=2.2)
        ax.plot(top.layer, top.mean_r, "o", ms=8, color=BLUE, mec=BG, mew=2)
        ax.annotate(f"{top.mean_r:.3f}", (top.layer, top.mean_r), xytext=(0, 9),
                    textcoords="offset points", ha="center", fontsize=10)
        ax.set_title(model, loc="left", fontsize=12, color=INK, pad=16)
        ax.text(0, 1.03, f"{depth} layers in full model", transform=ax.transAxes, fontsize=9, color=DIM)
        ax.set(xticks=range(2, 13, 2), ylim=(0, 0.027), yticks=[0, 0.01, 0.02])
        ax.grid(axis="y", lw=0.7)
    fig.supxlabel("Layer", color=DIM, fontsize=11, y=0.0)
    fig.supylabel("Mean r over 189 regions", color=DIM, fontsize=11, x=0.065)
    save(fig, "layer_profiles.png")


def top_regions(scores):
    order = scores[scores.tissue != "ventricle"].groupby("name").r.mean().nlargest(10).index[::-1]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for y, name in enumerate(order):
        d = scores[scores.name == name]
        ax.scatter(d.r, np.full(len(d), y), s=26, color=BLUE, alpha=0.4, lw=0)
        ax.scatter(d.r.mean(), y, s=95, color=INK, edgecolor=BG, lw=2, zorder=3)
        ax.annotate(f"{d.r.mean():.3f}", (0.232, y), va="center", ha="right", fontsize=10)
    white = set(scores[scores.tissue == "white matter"].name)
    ax.set_yticks(range(len(order)), [n[0].upper() + n[1:] + (" (white matter)" if n in white else "") for n in order], color=INK)
    ax.set_xlim(-0.04, 0.235)
    ax.axvline(0, color=DIM, lw=0.8)
    ax.text(0.232, len(order) - 0.35, "mean", ha="right", color=DIM, fontsize=10)
    ax.set_xlabel("r per saved map (blue) and mean over 30 maps (white)")
    ax.grid(axis="x", lw=0.7)
    save(fig, "top_regions.png")


def hemispheres(scores):
    pairs = [("Superior temporal", "STG_L", "STG_R"), ("Posterior superior temporal", "PSTG_L", "PSTG_R"),
             ("Posterior middle temporal", "PSMG_L", "PSMG_R"), ("Angular", "AG_L", "AG_R"),
             ("Middle temporal", "MTG_L", "MTG_R"),
             ("Inferior frontal, triangularis", "IFG_triangularis_L", "IFG_triangularis_R"),
             ("Inferior frontal, orbitalis", "IFG_orbitalis_L", "IFG_orbitalis_R")][::-1]
    mean = scores.groupby("label").r.mean()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for y, (_, left, right) in enumerate(pairs):
        ax.plot([mean[left], mean[right]], [y, y], color="#4a4b53", lw=2, zorder=1)
        ax.scatter(mean[left], y, s=90, color=BLUE, edgecolor=BG, lw=2, zorder=3, label="Left" if not y else None)
        ax.scatter(mean[right], y, s=90, color=ORANGE, edgecolor=BG, lw=2, zorder=2, label="Right" if not y else None)
    ax.set_yticks(range(len(pairs)), [p[0] for p in pairs], color=INK)
    ax.axvline(0, color=DIM, lw=0.8)
    ax.grid(axis="x", lw=0.7)
    ax.set_xlabel("Mean r over 30 maps")
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    save(fig, "hemispheres.png")


def model_grid(scores):
    panels = [("BERT-base", 8), ("OPT-125M", 6), ("GPT-2 (4-back)", 4),
              ("Mamba-370M", 10), ("OPT-350M", 2), ("XLM-RoBERTa", 6)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.6))
    fig.subplots_adjust(wspace=0.02, hspace=0.12, bottom=0.12)
    for ax, (model, layer) in zip(axes.flat, panels):
        stem = "".join(c if c.isalnum() else "_" for c in model).replace("__", "_")
        ax.imshow(plt.imread(ROOT / "assets" / "renders" / f"{stem}_L{layer}_left.png"))
        peak = scores[(scores.model == model) & (scores.layer == layer) & (scores.label == "STG_L")].r.iloc[0]
        ax.set_title(f"{model}, layer {layer}", fontsize=13, color=INK, pad=14)
        ax.text(0.5, 1.0, f"left superior temporal r = {peak:.2f}", transform=ax.transAxes,
                ha="center", fontsize=10, color=DIM)
        ax.axis("off")
    cax = fig.add_axes([0.36, 0.07, 0.28, 0.016])
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(-0.2, 0.2), HEAT), cax=cax, orientation="horizontal")
    bar.set_ticks([-0.2, 0, 0.2])
    bar.outline.set_visible(False)
    bar.set_label("r, predicted vs. measured activity", color=DIM)
    save(fig, "model_grid.png")


def headline(scores):
    lang = scores.label.isin(LANGUAGE)
    print(f"language regions {scores[lang].r.mean():.3f}, all others {scores[~lang].r.mean():.3f}")
    print(scores.groupby("tissue").r.mean().round(3).to_string())
    stg = scores[scores.label == "STG_L"].r
    print(f"left STG positive in {(stg > 0).sum()}/{len(stg)} maps, range {stg.min():.3f} to {stg.max():.3f}")
    top = scores.loc[scores.r.idxmax()]
    print(f"peak: {top.model} layer {top.layer}, {top['name']}, r = {top.r:.3f}")


def main():
    layers = pd.read_csv(ROOT / "results_summary" / "layer_summary.csv")
    scores = pd.read_csv(ROOT / "results_summary" / "parcel_scores.csv")
    scores = scores[scores.model != "GPT-2 (3-back)"]  # only two layers were saved
    layer_profiles(layers)
    top_regions(scores)
    hemispheres(scores)
    model_grid(scores)
    headline(scores)


if __name__ == "__main__":
    main()
