"""Train and export the calibrated 20-model Clinical DILI Uncertainty Ensemble for VitroBERT.

Architecture (selected via 5-fold Bemis-Murcko Scaffold Cross-Validation on FDA DILIrank 2.0):
  - Heterogeneous 20-member ensemble operating on L2-normalized 768-D VitroBERT-Public embeddings:
      * 10 Stratified-Bootstrap Residual MLPs (768 -> 64 -> 1, LayerNorm + SiLU + skip + OOB Platt scaling)
      * 10 Stratified-Bootstrap RBF-Kernel Logistic Classifiers over the 562 FDA DILIrank 2.0 support vectors
  - Out-of-fold Scaffold-CV calibration & uncertainty quantification:
      * Epistemic uncertainty: ensemble standard deviation (`p_std`) and 95% credible interval (`[ci95_low, ci95_high]`)
      * Mondrian (class-conditional) Inductive/Cross-Conformal p-values & 90%-coverage prediction sets:
        `Elevated DILI Risk`, `Low DILI Risk`, or `Uncertain (Abstain)`
      * Applicability Domain (OOD check): exact 1024-bit Morgan (ECFP4, radius=2) Tanimoto similarity +
        VitroBERT cosine similarity to the nearest FDA DILIrank 2.0 clinical reference compound.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from vitrobert import VitroBERT, standardize_smiles

RDLogger.DisableLog("rdApp.*")


class ResidualDILIMLP(nn.Module):
    def __init__(self, in_dim: int = 768, hidden: int = 64, drop: float = 0.40) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.ln1 = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden, 1)
        self.skip = nn.Linear(in_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc1(x)))
        return (self.fc2(self.drop(h)) + 0.3 * self.skip(x)).squeeze(-1)


def get_scaffold(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return str(smi)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    return scaf if scaf else "acyclic"


def ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if m.sum() > 0:
            ece += (m.sum() / len(y_true)) * abs(float(y_true[m].mean() - y_prob[m].mean()))
    return float(ece)


def fit_hybrid_ensemble(
    X_unit_tr: np.ndarray,
    y_tr: np.ndarray,
    device: str,
    n_mlp: int = 10,
    n_rbf: int = 10,
    rbf_gamma: float = 2.5,
    seed: int = 42,
):
    mu = X_unit_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = (X_unit_tr.std(axis=0, keepdims=True) + 1e-6).astype(np.float32)
    X_std = ((X_unit_tr - mu) / sd).astype(np.float32)

    rng = np.random.RandomState(seed)
    pos_idx = np.where(y_tr == 1)[0]
    neg_idx = np.where(y_tr == 0)[0]

    mlp_models = []
    for m in range(n_mlp):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        oob_idx = np.setdiff1d(np.arange(len(y_tr)), np.unique(b_idx))

        torch.manual_seed(100 + seed + m)
        net = ResidualDILIMLP(X_unit_tr.shape[1], hidden=64, drop=0.40).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=3e-2)
        xb = torch.tensor(X_std[b_idx], dtype=torch.float32, device=device)
        yb = torch.tensor(y_tr[b_idx], dtype=torch.float32, device=device)
        pos_w = torch.tensor([float(len(neg_idx)) / max(1.0, float(len(pos_idx)))], device=device)
        crit = nn.BCEWithLogitsLoss(pos_weight=pos_w)

        net.train()
        for _ in range(45):
            opt.zero_grad()
            loss = crit(net(xb), yb)
            loss.backward()
            opt.step()

        net.eval()
        platt_a, platt_b = 1.0, 0.0
        if len(oob_idx) > 10 and len(np.unique(y_tr[oob_idx])) == 2:
            with torch.no_grad():
                oob_logits = net(torch.tensor(X_std[oob_idx], dtype=torch.float32, device=device)).cpu().numpy()
            cal = LogisticRegression(C=1.0).fit(oob_logits.reshape(-1, 1), y_tr[oob_idx])
            platt_a = float(cal.coef_[0, 0])
            platt_b = float(cal.intercept_[0])
        mlp_models.append((net.cpu(), platt_a, platt_b))

    K_tr = np.exp(-2.0 * rbf_gamma * np.clip(1.0 - X_unit_tr @ X_unit_tr.T, 0.0, 2.0))
    rbf_models = []
    for m in range(n_rbf):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        b_idx = np.concatenate([b_pos, b_neg])
        clf = LogisticRegression(C=1.5, max_iter=1000)
        clf.fit(K_tr[b_idx], y_tr[b_idx])
        rbf_models.append((clf.coef_[0].astype(np.float32), float(clf.intercept_[0])))

    return {
        "mu": mu[0],
        "sd": sd[0],
        "support_unit": X_unit_tr.astype(np.float32),
        "rbf_gamma": rbf_gamma,
        "mlp_models": mlp_models,
        "rbf_models": rbf_models,
    }


def predict_hybrid_ensemble(ens: dict, X_unit_query: np.ndarray) -> np.ndarray:
    """Returns member probability matrix of shape (M, N_query)."""
    X_std = (X_unit_query - ens["mu"][None, :]) / ens["sd"][None, :]
    xt = torch.tensor(X_std, dtype=torch.float32)
    member_probs = []
    with torch.no_grad():
        for net, a, b in ens["mlp_models"]:
            logits = net(xt).numpy()
            z = np.clip(a * logits + b, -30.0, 30.0)
            member_probs.append(1.0 / (1.0 + np.exp(-z)))

    K_q = np.exp(-2.0 * ens["rbf_gamma"] * np.clip(1.0 - X_unit_query @ ens["support_unit"].T, 0.0, 2.0))
    for w, b in ens["rbf_models"]:
        z = np.clip(K_q @ w + b, -30.0, 30.0)
        member_probs.append(1.0 / (1.0 + np.exp(-z)))

    return np.asarray(member_probs, dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dilirank-csv",
        default="/scratch/work/masooda1/datasets/downstream_datasets/DILIRank_v2/features/DILIrank_2.0_normalized.csv",
    )
    parser.add_argument(
        "--model-path",
        default="/scratch/work/masooda1/VitroBERT_hf_model",
    )
    parser.add_argument(
        "--output-json",
        default="/scratch/work/masooda1/VitroBERT_hf_model/clinical_dili_ensemble.json",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    vb = VitroBERT.from_pretrained(args.model_path, device=device)

    df = pd.read_csv(args.dilirank_csv)
    df = df[df["vDILI-Concern_standardized"].isin(["vmost-dili-concern", "vno-dili-concern"])].copy().reset_index(drop=True)

    X_raw, valid = vb.embed(
        df["SMILES_Normalized"].tolist(),
        batch_size=128,
        largest_fragment_only=True,
        truncate=True,
        return_valid_mask=True,
    )
    df = df[valid].reset_index(drop=True)
    X_raw = X_raw[valid]
    X_unit = (X_raw / (np.linalg.norm(X_raw, axis=1, keepdims=True) + 1e-12)).astype(np.float32)
    y = (df["vDILI-Concern_standardized"] == "vmost-dili-concern").astype(int).values
    scaffolds = np.array([get_scaffold(s) for s in df["SMILES_Normalized"]])

    # 1. 5-fold Bemis-Murcko Scaffold Cross-Validation for honest OOF calibration & Mondrian Conformal quantiles
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_members = np.zeros((20, len(y)), dtype=np.float32)
    for fold_idx, (tr_i, va_i) in enumerate(sgkf.split(X_unit, y, scaffolds)):
        ens_fold = fit_hybrid_ensemble(X_unit[tr_i], y[tr_i], device=device, seed=42 + fold_idx * 10)
        oof_members[:, va_i] = predict_hybrid_ensemble(ens_fold, X_unit[va_i])

    oof_raw_mean = oof_members.mean(axis=0)
    oof_std = oof_members.std(axis=0)

    # Fit global post-hoc logit Platt calibrator on OOF ensemble mean so probabilities reflect true empirical risk
    eps = 1e-5
    oof_logits = np.log(np.clip(oof_raw_mean, eps, 1.0 - eps) / np.clip(1.0 - oof_raw_mean, eps, 1.0 - eps))
    global_cal = LogisticRegression(C=1.0).fit(oof_logits.reshape(-1, 1), y)
    cal_a = float(global_cal.coef_[0, 0])
    cal_b = float(global_cal.intercept_[0])

    def apply_global_cal(prob_arr: np.ndarray) -> np.ndarray:
        lg = np.log(np.clip(prob_arr, eps, 1.0 - eps) / np.clip(1.0 - prob_arr, eps, 1.0 - eps))
        return 1.0 / (1.0 + np.exp(-np.clip(cal_a * lg + cal_b, -30.0, 30.0)))

    oof_cal_members = apply_global_cal(oof_members)
    oof_cal_mean = oof_cal_members.mean(axis=0)
    oof_cal_std = oof_cal_members.std(axis=0)

    auc_all = float(roc_auc_score(y, oof_cal_mean))
    aupr_all = float(average_precision_score(y, oof_cal_mean))
    brier_all = float(brier_score_loss(y, oof_cal_mean))
    ece_all = ece_score(y, oof_cal_mean)

    keep75 = oof_cal_std <= np.percentile(oof_cal_std, 75)
    auc_75 = float(roc_auc_score(y[keep75], oof_cal_mean[keep75]))
    keep50 = oof_cal_std <= np.percentile(oof_cal_std, 50)
    auc_50 = float(roc_auc_score(y[keep50], oof_cal_mean[keep50]))

    # Thresholds & Mondrian Conformal nonconformity scores (alpha = 0.10 -> 90% class-conditional coverage)
    neg_scores = oof_cal_mean[y == 0]
    pos_scores = oof_cal_mean[y == 1]
    thresh_90spec = float(np.percentile(neg_scores, 90))
    recall_at_90spec = float((pos_scores >= thresh_90spec).mean())

    # Mondrian nonconformity: for class 1, s_1 = 1 - p; for class 0, s_0 = p
    nonconf_pos = np.sort(1.0 - pos_scores)
    nonconf_neg = np.sort(neg_scores)

    print("=== 5-FOLD BEMIS-MURCKO SCAFFOLD CV BENCHMARK (FDA DILIrank 2.0, vMost vs vNo) ===")
    print(f"  Compounds: N={len(y)} (vMost-DILI={int(y.sum())}, vNo-DILI={int((1-y).sum())}, Scaffolds={len(set(scaffolds))})")
    print(f"  ROC-AUC (100% data): {auc_all:.3f} | Confident 75%: {auc_75:.3f} | Confident 50%: {auc_50:.3f}")
    print(f"  AUPR: {aupr_all:.3f} | Brier: {brier_all:.3f} | ECE (calibrated): {ece_all:.3f}")
    print(f"  90%-Specificity (10% FPR) Threshold: {thresh_90spec:.3f} (Scaffold-CV Recall = {recall_at_90spec:.3f})")

    # 2. Fit final 100%-data ensemble on all N=562 FDA DILIrank 2.0 compounds
    final_ens = fit_hybrid_ensemble(X_unit, y, device=device, seed=2025)

    # 3. Compute 2D PCA & 1024-bit Morgan (ECFP4) bit-packed matrix for exact browser Applicability Domain + Atlas
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_unit)

    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp_bits = np.zeros((len(y), 1024), dtype=np.uint8)
    items = []
    for i, row in df.iterrows():
        smi = str(row["SMILES_Normalized"])
        kek = standardize_smiles(smi, largest_fragment_only=True) or smi
        mol = Chem.MolFromSmiles(kek)
        if mol is not None:
            fp_bits[i] = mfpgen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        items.append({
            "name": str(row.get("CompoundName") or row.get("Name") or ""),
            "smiles": kek,
            "dili": int(y[i]),
            "concern": "vMost-DILI-Concern" if int(y[i]) == 1 else "vNo-DILI-Concern",
            "section": str(row.get("LabelSection") or ""),
            "severity": int(row["SeverityClass"]) if pd.notna(row.get("SeverityClass")) else 0,
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
        })
    fp_packed = np.packbits(fp_bits, axis=1)  # (N, 128) uint8 -> 71 KB!

    # Compute in-domain Tanimoto distribution (leave-one-out max Tanimoto in training set)
    dot_fp = fp_bits.astype(np.float32) @ fp_bits.astype(np.float32).T
    bits_sum = fp_bits.sum(axis=1, keepdims=True).astype(np.float32)
    tan_mat = dot_fp / np.maximum(bits_sum + bits_sum.T - dot_fp, 1.0)
    np.fill_diagonal(tan_mat, 0.0)
    loo_max_tan = tan_mat.max(axis=1)
    ad_in_domain_tan = float(np.percentile(loo_max_tan, 25))   # ~0.30
    ad_borderline_tan = float(np.percentile(loo_max_tan, 5))   # ~0.20

    # Serialize MLP weights compactly in float16 base64 so entire JSON stays ~1.7 MB!
    def b64_f16(arr: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float16).tobytes()).decode("ascii")

    serialized_mlps = []
    for net, pa, pb in final_ens["mlp_models"]:
        sd_net = net.state_dict()
        serialized_mlps.append({
            "fc1_w": b64_f16(sd_net["fc1.weight"].numpy()),  # (64, 768)
            "fc1_b": b64_f16(sd_net["fc1.bias"].numpy()),    # (64,)
            "ln1_w": b64_f16(sd_net["ln1.weight"].numpy()),  # (64,)
            "ln1_b": b64_f16(sd_net["ln1.bias"].numpy()),    # (64,)
            "fc2_w": b64_f16(sd_net["fc2.weight"].numpy()),  # (1, 64)
            "fc2_b": float(sd_net["fc2.bias"].item()),
            "skip_w": b64_f16(sd_net["skip.weight"].numpy()),# (1, 768)
            "skip_b": float(sd_net["skip.bias"].item()),
            "platt_a": round(pa, 6),
            "platt_b": round(pb, 6),
        })

    serialized_rbfs = [
        {"w": b64_f16(w), "b": round(b, 6)}
        for w, b in final_ens["rbf_models"]
    ]

    artifact = {
        "version": "1.0",
        "task": "Clinical DILI (FDA DILIrank 2.0: vMost-DILI-Concern vs vNo-DILI-Concern)",
        "dim": 768,
        "hidden": 64,
        "count": len(items),
        "metrics_scaffold_cv": {
            "n_compounds": int(len(y)),
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
            "n_scaffolds": int(len(set(scaffolds))),
            "roc_auc": round(auc_all, 4),
            "roc_auc_confident_75pct": round(auc_75, 4),
            "roc_auc_confident_50pct": round(auc_50, 4),
            "aupr": round(aupr_all, 4),
            "brier": round(brier_all, 4),
            "ece": round(ece_all, 4),
            "threshold_90pct_specificity": round(thresh_90spec, 4),
            "recall_at_90pct_specificity": round(recall_at_90spec, 4),
        },
        "calibration": {
            "global_logit_a": round(cal_a, 6),
            "global_logit_b": round(cal_b, 6),
            "threshold_90pct_specificity": round(thresh_90spec, 4),
            "ad_in_domain_tanimoto": round(ad_in_domain_tan, 3),
            "ad_borderline_tanimoto": round(ad_borderline_tan, 3),
            "mondrian_nonconf_pos": [round(float(v), 5) for v in nonconf_pos],
            "mondrian_nonconf_neg": [round(float(v), 5) for v in nonconf_neg],
        },
        "scaler": {
            "mu": b64_f16(final_ens["mu"]),
            "sd": b64_f16(final_ens["sd"]),
        },
        "rbf_gamma": final_ens["rbf_gamma"],
        "mlp_models": serialized_mlps,
        "rbf_models": serialized_rbfs,
        "pca_var": [round(float(x), 4) for x in pca.explained_variance_ratio_],
        "pca_mean": [round(float(x), 6) for x in pca.mean_],
        "pca_components": [[round(float(x), 6) for x in row] for row in pca.components_],
        "items": items,
        "support_embeddings_f16_b64": b64_f16(X_unit),
        "support_ecfp1024_packed_b64": base64.b64encode(fp_packed.tobytes()).decode("ascii"),
    }

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(artifact), encoding="utf-8")
    print(f"Exported {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
