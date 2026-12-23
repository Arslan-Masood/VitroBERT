#!/usr/bin/env python3
"""Generate publication-quality benchmark comparison figure for VitroBERT-Public.

Each panel uses a single unambiguous metric on the y-axis:
- Panel A: Open TG-GATEs Liver Biochemistry (Table 4) — AUPR
- Panel B: Public Toxicity Benchmarks (5-Fold Scaffold CV) — ROC-AUC
- Panel C: Public Toxicity Benchmarks (5-Fold Scaffold CV) — AUPR
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, "/home/masooda1/.gemini/config/plugins/chemistry/skills/rdkit_general/scripts")
from compat import PUBLICATION_PALETTE, apply_publication_spines, set_safe_plot_style

set_safe_plot_style()


def main() -> None:
    bench_json = Path("/scratch/work/masooda1/VitroBERT_release/benchmarks/public_dili_benchmarks.json")
    data = json.loads(bench_json.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), layout="constrained")

    c_slate = "#94A3B8"
    c_cyan = PUBLICATION_PALETTE["cyan"]
    c_primary = PUBLICATION_PALETTE["primary"]
    c_success = PUBLICATION_PALETTE["success"]

    # ------------------------------------------------------------------
    # Panel A: Open TG-GATEs Liver Biochemistry (Paper Table 4) — AUPR
    # ------------------------------------------------------------------
    ax = axes[0]
    models_a = ["ChemBERTa\nMLM", "ChemBERTa\nMTR", "MoLFormer\nXL-10%", "MolBERT", "VitroBERT\nPublic"]
    aupr_a = [0.41, 0.48, 0.46, 0.48, 0.62]
    aupr_err = [0.017, 0.025, 0.045, 0.015, 0.066]

    x_a = np.arange(len(models_a))
    bar_cols = [c_slate, c_slate, c_slate, c_cyan, c_primary]
    bars = ax.bar(x_a, aupr_a, width=0.58, yerr=aupr_err, capsize=3.5, color=bar_cols, edgecolor="#1E293B", linewidth=0.75)

    for rect, val, err in zip(bars, aupr_a, aupr_err):
        ax.text(
            rect.get_x() + rect.get_width() / 2,
            val + err + 0.015,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold" if val == max(aupr_a) else "normal",
        )

    ax.set_xticks(x_a)
    ax.set_xticklabels(models_a, fontsize=8.5)
    ax.set_ylim(0.0, 0.78)
    ax.set_ylabel("AUPR (Mean ± SD, 5 seeds)", fontsize=10, fontweight="bold")
    ax.set_title("A. Open TG-GATEs Liver Biochem (Table 4)", fontsize=10.5, fontweight="bold", pad=10)
    apply_publication_spines(ax)

    # ------------------------------------------------------------------
    # Panels B & C: Public Toxicity Benchmarks (5-Fold Scaffold CV)
    # ------------------------------------------------------------------
    datasets_order = [
        ("Tox21", data["MoleculeNet_Tox21_12tasks_5fold_ScaffoldCV"]["models"]),
        ("ClinTox", data["MoleculeNet_ClinTox_CT_TOX_5fold_ScaffoldCV"]["models"]),
        ("DILIst", data["DILIst_GoldStandard_1111_5fold_ScaffoldCV"]["models"]),
        ("DrugMatrix", data["DrugMatrix_Biochemistry_5fold_ScaffoldCV"]["models"]),
    ]
    reps = ["ECFP4", "MolBERT", "VitroBERT-Public", "VitroBERT-Public + ECFP4"]
    rep_labels = ["ECFP4", "MolBERT", "VitroBERT-Public", "VitroBERT + ECFP4"]
    rep_colors = [c_slate, c_cyan, c_primary, c_success]

    x_bc = np.arange(len(datasets_order))
    wb = 0.19
    offsets = [-1.5 * wb, -0.5 * wb, 0.5 * wb, 1.5 * wb]

    # Panel B: ROC-AUC
    ax = axes[1]
    for rep, lbl, col, off in zip(reps, rep_labels, rep_colors, offsets):
        vals = [d[rep]["roc_mean"] for _, d in datasets_order]
        errs = [d[rep]["roc_std"] for _, d in datasets_order]
        ax.bar(x_bc + off, vals, wb, yerr=errs, capsize=2.2, color=col, edgecolor="#1E293B", linewidth=0.65, label=lbl)

    ax.set_xticks(x_bc)
    ax.set_xticklabels([name for name, _ in datasets_order], fontsize=9.5)
    ax.set_ylim(0.40, 1.02)
    ax.set_ylabel("ROC-AUC (Mean ± SD, 5-fold Scaffold CV)", fontsize=10, fontweight="bold")
    ax.set_title("B. Public Toxicity — ROC-AUC", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.0)
    apply_publication_spines(ax)

    # Panel C: AUPR
    ax = axes[2]
    for rep, lbl, col, off in zip(reps, rep_labels, rep_colors, offsets):
        vals = [d[rep]["aupr_mean"] for _, d in datasets_order]
        errs = [d[rep]["aupr_std"] for _, d in datasets_order]
        ax.bar(x_bc + off, vals, wb, yerr=errs, capsize=2.2, color=col, edgecolor="#1E293B", linewidth=0.65, label=lbl)

    ax.set_xticks(x_bc)
    ax.set_xticklabels([name for name, _ in datasets_order], fontsize=9.5)
    ax.set_ylim(0.0, 0.96)
    ax.set_ylabel("AUPR (Mean ± SD, 5-fold Scaffold CV)", fontsize=10, fontweight="bold")
    ax.set_title("C. Public Toxicity — AUPR", fontsize=10.5, fontweight="bold", pad=10)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=8.0)
    apply_publication_spines(ax)

    out_hf = Path("/scratch/work/masooda1/VitroBERT_hf_model/benchmarks.png")
    out_gh = Path("/scratch/work/masooda1/VitroBERT_release/assets/benchmarks.png")
    fig.savefig(out_hf, dpi=220, facecolor="white")
    fig.savefig(out_gh, dpi=220, facecolor="white")
    print(f"Saved 3-panel benchmark figure to {out_hf} and {out_gh}")


if __name__ == "__main__":
    main()
