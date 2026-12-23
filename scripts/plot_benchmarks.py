#!/usr/bin/env python3
"""Generate publication-quality benchmark comparison figure for VitroBERT-Public HF & GitHub."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Use rdkit-general publication styling helpers
sys.path.insert(0, "/home/masooda1/.gemini/config/plugins/chemistry/skills/rdkit_general/scripts")
from compat import PUBLICATION_PALETTE, apply_publication_spines, set_safe_plot_style

set_safe_plot_style()


def main() -> None:
    bench_json = Path("/scratch/work/masooda1/VitroBERT_release/benchmarks/public_dili_benchmarks.json")
    data = json.loads(bench_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), layout="constrained")

    # ------------------------------------------------------------------
    # Panel A: Open TG-GATEs Liver Biochemistry (Paper Table 4, Random Split)
    # ------------------------------------------------------------------
    ax = axes[0]
    models_a = ["ChemBERTa\nMLM", "ChemBERTa\nMTR", "MoLFormer\nXL-10%", "MolBERT", "VitroBERT\nPublic"]
    aupr_a = [0.41, 0.48, 0.46, 0.48, 0.62]
    aupr_a_err = [0.017, 0.025, 0.045, 0.015, 0.066]
    roc_a = [0.42, 0.55, 0.48, 0.62, 0.68]
    roc_a_err = [0.036, 0.013, 0.029, 0.025, 0.031]

    x = np.arange(len(models_a))
    w = 0.36
    c_muted = PUBLICATION_PALETTE["muted"]
    c_cyan = PUBLICATION_PALETTE["cyan"]
    c_primary = PUBLICATION_PALETTE["primary"]
    c_success = PUBLICATION_PALETTE["success"]

    bar_colors_aupr = ["#94A3B8"] * 4 + [c_primary]
    bar_colors_roc = ["#CBD5E1"] * 4 + [c_success]

    b1 = ax.bar(x - w / 2, aupr_a, w, yerr=aupr_a_err, capsize=3, color=bar_colors_aupr, edgecolor="#1E293B", linewidth=0.7, label="AUPR (VitroBERT highlighted)")
    b2 = ax.bar(x + w / 2, roc_a, w, yerr=roc_a_err, capsize=3, color=bar_colors_roc, edgecolor="#1E293B", linewidth=0.7, label="ROC-AUC (VitroBERT highlighted)")

    for rect, val, err in zip(b1, aupr_a, aupr_a_err):
        ax.text(rect.get_x() + rect.get_width() / 2, val + err + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold" if val == max(aupr_a) else "normal")
    for rect, val, err in zip(b2, roc_a, roc_a_err):
        ax.text(rect.get_x() + rect.get_width() / 2, val + err + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold" if val == max(roc_a) else "normal")

    ax.set_xticks(x)
    ax.set_xticklabels(models_a, fontsize=9)
    ax.set_ylim(0.0, 0.85)
    ax.set_ylabel("Score (Mean ± SD, 5 seeds)", fontsize=10)
    ax.set_title("A. Preclinical DILI — Open TG-GATEs (Table 4)", fontsize=11, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    apply_publication_spines(ax)

    # ------------------------------------------------------------------
    # Panel B: General Public Toxicity (5-Fold Bemis-Murcko Scaffold CV)
    # ------------------------------------------------------------------
    ax = axes[1]
    tox21 = data["MoleculeNet_Tox21_12tasks_5fold_ScaffoldCV"]["models"]
    clintox = data["MoleculeNet_ClinTox_CT_TOX_5fold_ScaffoldCV"]["models"]
    dili = data["DILIst_GoldStandard_1111_5fold_ScaffoldCV"]["models"]

    metrics_labels = ["Tox21\nAUPR", "Tox21\nROC-AUC", "ClinTox\nROC-AUC", "ClinTox\nMCC", "DILIst\nROC-AUC"]
    reps = ["ECFP4", "MolBERT", "VitroBERT-Public", "VitroBERT-Public + ECFP4"]
    rep_short = ["ECFP4", "MolBERT", "VitroBERT-Public", "VitroBERT + ECFP4"]
    colors = ["#94A3B8", c_cyan, c_primary, c_success]

    def get_vals(rep):
        return (
            [
                tox21[rep]["aupr_mean"],
                tox21[rep]["roc_mean"],
                clintox[rep]["roc_mean"],
                clintox[rep]["mcc_mean"],
                dili[rep]["roc_mean"],
            ],
            [
                tox21[rep]["aupr_std"],
                tox21[rep]["roc_std"],
                clintox[rep]["roc_std"],
                clintox[rep]["mcc_std"],
                dili[rep]["roc_std"],
            ],
        )

    xb = np.arange(len(metrics_labels))
    wb = 0.19
    offsets = [-1.5 * wb, -0.5 * wb, 0.5 * wb, 1.5 * wb]

    for rep, lbl, col, off in zip(reps, rep_short, colors, offsets):
        vals, errs = get_vals(rep)
        ax.bar(xb + off, vals, wb, yerr=errs, capsize=2.2, color=col, edgecolor="#222222", linewidth=0.6, label=lbl)

    ax.set_xticks(xb)
    ax.set_xticklabels(metrics_labels, fontsize=9)
    ax.set_ylim(0.0, 1.02)
    ax.set_ylabel("Score (Mean ± SD, 5-fold Scaffold CV)", fontsize=10)
    ax.set_title("B. Public Toxicity Benchmarks (Frozen Linear Probe)", fontsize=11, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.2)
    apply_publication_spines(ax)

    out_hf = Path("/scratch/work/masooda1/VitroBERT_hf_model/benchmarks.png")
    out_gh = Path("/scratch/work/masooda1/VitroBERT_release/assets/benchmarks.png")
    fig.savefig(out_hf, dpi=220, facecolor="white")
    fig.savefig(out_gh, dpi=220, facecolor="white")
    print(f"Saved publication benchmark figure to {out_hf} and {out_gh}")


if __name__ == "__main__":
    main()
