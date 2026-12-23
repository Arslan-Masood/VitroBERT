"""Train and export the calibrated 5-Seed Balanced Random Forest Clinical DILI Predictor for VitroBERT.

Architecture (selected via 5-fold Bemis-Murcko Scaffold Cross-Validation on FDA DILIrank 2.0):
  - Input domain: Organic small molecules strictly within VitroBERT's <= 128 total token limit
    (<= 126 Kekulized SMILES tokens + [CLS] + [SEP]; zero SMILES truncation allowed).
  - Single-family 5-seed ensemble operating on L2-normalized 768-D VitroBERT-Public embeddings:
      * 5 Balanced Random Forests (seeds 0..4, 200 trees each = 1,000 trees total, class_weight="balanced")
      * Held-out fold class-balanced Platt calibration on log-odds so 0.50 (50.0%) is the exact natural Bayes cutoff
  - Epistemic & bootstrap uncertainty quantification:
      * Wager-Hastie-Efron (2014, JMLR) Infinitesimal Jackknife (IJ) bootstrap standard error mapped
        through the Platt calibration Jacobian (`p_std`), combined with inter-seed variance
      * Embedding-distance-weighted uncertainty score (`IJ + Dist`) for selective confidence ranking
  - Explicit 3-tier Applicability Domain (AD) against the 95% FDA DILIrank 2.0 training envelope:
      * Hard sequence gate (<= 128 tokens)
      * Physicochemical 95th/99th percentiles (MW, TPSA)
      * Structural similarity (1024-bit Morgan ECFP4 Tanimoto 5th percentile)
      * Biological embedding density (Top-5 VitroBERT cosine similarity 5th percentile)
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from vitrobert import VitroBERT, VitroBERTTokenizer, standardize_smiles

RDLogger.DisableLog("rdApp.*")

SEEDS = (0, 1, 2, 3, 4)
N_TREES_PER_SEED = 200
PLATT_EPS = 1e-3


def get_scaffold(smi: str) -> str:
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return str(smi)
    scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
    return scaf if scaf else "acyclic"


def balanced_ece_score(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    w = np.where(y_true == 1, 0.5 / (y_true == 1).mean(), 0.5 / (y_true == 0).mean())
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (p >= bins[i]) & (p < bins[i + 1] if i < n_bins - 1 else p <= bins[i + 1])
        if m.sum() > 0:
            w_bin = w[m].sum() / w.sum()
            emp_bal = (w[m] * y_true[m]).sum() / w[m].sum()
            pred_bal = (w[m] * p[m]).sum() / w[m].sum()
            ece += float(w_bin * abs(emp_bal - pred_bal))
    return float(ece)


def fit_5seed_balanced_rf(X_tr: np.ndarray, y_tr: np.ndarray):
    """Fit 5-seed Balanced Random Forest with balanced-prior Platt calibration and exact IJ counts."""
    skf = StratifiedKFold(n_splits=len(SEEDS), shuffle=True, random_state=42)
    forests = []
    for seed, (sub_tr, sub_cal) in zip(SEEDS, skf.split(X_tr, y_tr)):
        n_sub = len(sub_tr)
        rf = RandomForestClassifier(
            n_estimators=N_TREES_PER_SEED,
            min_samples_leaf=1,
            class_weight="balanced",
            bootstrap=True,
            random_state=seed,
            n_jobs=4,
        ).fit(X_tr[sub_tr], y_tr[sub_tr])

        cal_p = np.clip(rf.predict_proba(X_tr[sub_cal])[:, 1], PLATT_EPS, 1.0 - PLATT_EPS)
        cal_lg = np.log(cal_p / (1.0 - cal_p)).reshape(-1, 1)
        platt = LogisticRegression(C=1.0, class_weight="balanced").fit(cal_lg, y_tr[sub_cal])
        platt_a = float(platt.coef_[0, 0])
        platt_b = float(platt.intercept_[0])

        B = len(rf.estimators_)
        inbag = np.zeros((n_sub, B), dtype=np.uint8)
        for b_idx, est in enumerate(rf.estimators_):
            idx_b = _generate_sample_indices(est.random_state, n_sub, n_sub)
            inbag[:, b_idx] = np.bincount(idx_b, minlength=n_sub).astype(np.uint8)

        forests.append({
            "seed": int(seed),
            "rf": rf,
            "n_sub": int(n_sub),
            "inbag": inbag,
            "platt_a": platt_a,
            "platt_b": platt_b,
        })
    return forests


def predict_5seed_balanced_rf(forests: list, X_tr_support: np.ndarray, X_q: np.ndarray):
    """Predict balanced calibrated probability, IJ standard error, and IJ+Dist confidence score."""
    seed_p = []
    ij_se_list = []
    for f in forests:
        rf = f["rf"]
        n_sub = f["n_sub"]
        inbag = f["inbag"].astype(np.float32)
        B = len(rf.estimators_)

        tree_preds = np.asarray([t.predict_proba(X_q)[:, 1] for t in rf.estimators_], dtype=np.float32)  # (B, N_q)
        raw_p = np.clip(tree_preds.mean(axis=0), PLATT_EPS, 1.0 - PLATT_EPS)
        raw_lg = np.log(raw_p / (1.0 - raw_p))
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(f["platt_a"] * raw_lg + f["platt_b"], -30.0, 30.0)))
        seed_p.append(p_cal)

        inbag_c = inbag - inbag.mean(axis=1, keepdims=True)
        tp_c = tree_preds - tree_preds.mean(axis=0, keepdims=True)
        cov_ij = (inbag_c @ tp_c) / float(B)
        var_raw = np.sum(cov_ij ** 2, axis=0)
        bias = (float(n_sub) / float(B * B)) * np.sum(tp_c ** 2, axis=0)
        var_ij = np.maximum(var_raw - bias, 1e-5)

        dp_draw = (p_cal * (1.0 - p_cal)) * abs(f["platt_a"]) / np.maximum(raw_p * (1.0 - raw_p), PLATT_EPS)
        ij_se_list.append(np.sqrt(var_ij) * dp_draw)

    arr_p = np.asarray(seed_p, dtype=np.float32)
    arr_ij = np.asarray(ij_se_list, dtype=np.float32)
    p_mean = arr_p.mean(axis=0)
    p_std_ij = np.sqrt(np.mean(arr_ij ** 2, axis=0) + arr_p.var(axis=0))

    cos_sorted = np.sort(X_q @ X_tr_support.T, axis=1)[:, ::-1]
    top5_cos = cos_sorted[:, :5].mean(axis=1)
    u_ij_dist = p_std_ij * (1.0 + 2.0 * (1.0 - top5_cos))
    return p_mean, p_std_ij, u_ij_dist


def serialize_forests(forests: list) -> dict:
    """Pack all 5x200 CART trees and IJ bootstrap count matrices into compact typed base64 arrays."""
    feat_chunks = []
    left_abs_chunks = []
    right_abs_chunks = []
    val_chunks = []
    tree_roots = []
    max_depth = 0
    cursor = 0

    forest_meta = []
    for f in forests:
        rf = f["rf"]
        tree_start = len(tree_roots)
        for est in rf.estimators_:
            tr = est.tree_
            n_nodes = tr.node_count
            max_depth = max(max_depth, int(tr.max_depth))
            feat = tr.feature.copy().astype(np.int16)
            is_leaf = tr.children_left == -1
            feat[is_leaf] = -1

            left_abs = np.where(is_leaf, cursor + np.arange(n_nodes), cursor + tr.children_left).astype(np.int32)
            right_abs = np.where(is_leaf, cursor + np.arange(n_nodes), cursor + tr.children_right).astype(np.int32)

            # tr.value has shape (n_nodes, 1, 2) with class-weighted counts -> class-1 leaf probability
            vals = tr.value[:, 0, :]
            denom = np.maximum(vals.sum(axis=1), 1e-12)
            leaf_p1 = (vals[:, 1] / denom).astype(np.float32)
            node_val = np.where(is_leaf, leaf_p1, tr.threshold.astype(np.float32)).astype(np.float32)

            tree_roots.append(cursor)
            feat_chunks.append(feat)
            left_abs_chunks.append(left_abs)
            right_abs_chunks.append(right_abs)
            val_chunks.append(node_val)
            cursor += n_nodes

        forest_meta.append({
            "seed": f["seed"],
            "tree_start": int(tree_start),
            "n_trees": int(len(rf.estimators_)),
            "n_sub": int(f["n_sub"]),
            "platt_a": round(float(f["platt_a"]), 6),
            "platt_b": round(float(f["platt_b"]), 6),
            "inbag_u8_b64": base64.b64encode(np.ascontiguousarray(f["inbag"], dtype=np.uint8).tobytes()).decode("ascii"),
        })

    feat_all = np.concatenate(feat_chunks).astype(np.int16)
    left_all = np.concatenate(left_abs_chunks).astype(np.int32)
    right_all = np.concatenate(right_abs_chunks).astype(np.int32)
    val_all = np.concatenate(val_chunks).astype(np.float32)
    roots_all = np.asarray(tree_roots, dtype=np.int32)

    def _b64(arr: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr).tobytes()).decode("ascii")

    return {
        "n_total_trees": int(len(roots_all)),
        "n_total_nodes": int(cursor),
        "max_depth": int(max_depth),
        "platt_eps": PLATT_EPS,
        "tree_roots_i32_b64": _b64(roots_all),
        "feat_i16_b64": _b64(feat_all),
        "left_i32_b64": _b64(left_all),
        "right_i32_b64": _b64(right_all),
        "val_f32_b64": _b64(val_all),
        "forests": forest_meta,
    }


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
        "--cached-npz",
        default="/scratch/work/masooda1/VitroBERT_private_notes/clinical_dili_check/dilirank2_507_embeddings.npz",
    )
    parser.add_argument(
        "--output-json",
        default="/scratch/work/masooda1/VitroBERT_hf_model/clinical_dili_ensemble.json",
    )
    args = parser.parse_args()

    tok = VitroBERTTokenizer(max_length=128)
    df = pd.read_csv(args.dilirank_csv)
    df = df[df["vDILI-Concern_standardized"].isin(["vmost-dili-concern", "vno-dili-concern"])].copy().reset_index(drop=True)

    cached_path = Path(args.cached_npz)
    if cached_path.is_file():
        valid_mask = np.array([
            tok.tokenize_single(s, largest_fragment_only=True)[3]
            for s in df["SMILES_Normalized"].tolist()
        ], dtype=bool)
        df = df[valid_mask].reset_index(drop=True)
        npz = np.load(cached_path, allow_pickle=True)
        X_unit = npz["X_unit"].astype(np.float32)
        assert len(df) == len(X_unit), f"Mismatch {len(df)} vs {len(X_unit)}"
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        vb = VitroBERT.from_pretrained(args.model_path, device=device)
        X_raw, valid_mask = vb.embed(
            df["SMILES_Normalized"].tolist(),
            batch_size=128,
            largest_fragment_only=True,
            return_valid_mask=True,
        )
        df = df[valid_mask].reset_index(drop=True)
        X_raw = X_raw[valid_mask]
        X_unit = (X_raw / (np.linalg.norm(X_raw, axis=1, keepdims=True) + 1e-12)).astype(np.float32)

    y = (df["vDILI-Concern_standardized"] == "vmost-dili-concern").astype(int).values
    scaffolds = np.array([get_scaffold(s.split(".")[0]) for s in df["SMILES_Normalized"]])

    # 1. 5-Fold Bemis-Murcko Scaffold Cross-Validation
    sgkf = StratifiedGroupKFold(n_splits=5)
    oof_p = np.zeros(len(y), dtype=np.float32)
    oof_se = np.zeros(len(y), dtype=np.float32)
    oof_u_dist = np.zeros(len(y), dtype=np.float32)

    for tr_i, va_i in sgkf.split(X_unit, y, scaffolds):
        fold_forests = fit_5seed_balanced_rf(X_unit[tr_i], y[tr_i])
        pm, pse, pud = predict_5seed_balanced_rf(fold_forests, X_unit[tr_i], X_unit[va_i])
        oof_p[va_i] = pm
        oof_se[va_i] = pse
        oof_u_dist[va_i] = pud

    w_bal = np.where(y == 1, 0.5 / (y == 1).mean(), 0.5 / (y == 0).mean())
    auc_all = float(roc_auc_score(y, oof_p))
    aupr_all = float(average_precision_score(y, oof_p))
    brier_bal = float(brier_score_loss(y, oof_p, sample_weight=w_bal))
    ece_bal = balanced_ece_score(y, oof_p)

    pred_05 = (oof_p >= 0.50).astype(int)
    sens_05 = float((pred_05[y == 1] == 1).mean())
    spec_05 = float((pred_05[y == 0] == 0).mean())
    bacc_05 = float(balanced_accuracy_score(y, pred_05))

    keep75 = oof_u_dist <= np.percentile(oof_u_dist, 75)
    keep50 = oof_u_dist <= np.percentile(oof_u_dist, 50)
    auc_75 = float(roc_auc_score(y[keep75], oof_p[keep75]))
    auc_50 = float(roc_auc_score(y[keep50], oof_p[keep50]))

    nonconf_pos = np.sort(1.0 - oof_p[y == 1])
    nonconf_neg = np.sort(oof_p[y == 0])

    print("=== 5-SEED BALANCED RANDOM FOREST (5-FOLD SCAFFOLD CV, NATURAL CUTOFF = 0.50) ===")
    print(f"  Compounds (<=128 tokens): N={len(y)} (vMost={int(y.sum())}, vNo={int((1-y).sum())}, Scaffolds={len(set(scaffolds))})")
    print(f"  ROC-AUC: {auc_all:.3f} | Confident 75% (IJ+Dist): {auc_75:.3f} | Confident 50% (IJ+Dist): {auc_50:.3f}")
    print(f"  Natural 0.50 Cutoff -> BalAcc: {bacc_05:.3f} | Sens: {sens_05:.3f} | Spec: {spec_05:.3f}")
    print(f"  Balanced Brier: {brier_bal:.3f} | Balanced ECE: {ece_bal:.3f}")

    # 2. Fit final 100%-data 5-Seed Balanced Random Forest
    final_forests = fit_5seed_balanced_rf(X_unit, y)
    packed_rf = serialize_forests(final_forests)

    # 3. Precompute fingerprints, physchem bounds, and cross-scaffold 2D Applicability Domain coordinates
    mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    fp_bits = np.zeros((len(y), 1024), dtype=np.uint8)
    rd_fps = []
    mws, tpsas, n_toks, keks = [], [], [], []
    for i, row in df.iterrows():
        smi = str(row["SMILES_Normalized"])
        _, mask, _, _ = tok.tokenize_single(smi, largest_fragment_only=True)
        kek = standardize_smiles(smi, largest_fragment_only=True) or smi
        mol = Chem.MolFromSmiles(kek)
        fp_bits[i] = mfpgen.GetFingerprintAsNumPy(mol).astype(np.uint8)
        rd_fps.append(mfpgen.GetFingerprint(mol))
        mws.append(float(Descriptors.MolWt(mol)))
        tpsas.append(float(Descriptors.TPSA(mol)))
        n_toks.append(int(sum(mask)))
        keks.append(kek)

    mws_arr = np.asarray(mws)
    tpsas_arr = np.asarray(tpsas)
    cos_mat = X_unit @ X_unit.T

    oof_max_tan, oof_top5_cos = [], []
    for i in range(len(y)):
        diff = scaffolds != scaffolds[i]
        diff_idx = np.where(diff)[0]
        mt = float(max(DataStructs.BulkTanimotoSimilarity(rd_fps[i], [rd_fps[j] for j in diff_idx])))
        mc = float(np.sort(cos_mat[i, diff])[::-1][:5].mean())
        oof_max_tan.append(mt)
        oof_top5_cos.append(mc)

    oof_tan_arr = np.asarray(oof_max_tan)
    oof_cos_arr = np.asarray(oof_top5_cos)

    ad_bounds = {
        "max_tokens": 128,
        "mw_95pct": round(float(np.percentile(mws_arr, 95)), 1),
        "mw_99pct": round(float(np.percentile(mws_arr, 99)), 1),
        "tpsa_95pct": round(float(np.percentile(tpsas_arr, 95)), 1),
        "top5_cos_5pct": round(float(np.percentile(oof_cos_arr, 5)), 3),
        "top5_cos_1pct": round(float(np.percentile(oof_cos_arr, 1)), 3),
        "max_tan_5pct": round(float(np.percentile(oof_tan_arr, 5)), 3),
    }

    items = []
    for i, row in df.iterrows():
        items.append({
            "name": str(row.get("CompoundName") or row.get("Name") or ""),
            "smiles": keks[i],
            "dili": int(y[i]),
            "concern": "vMost-DILI-Concern" if int(y[i]) == 1 else "vNo-DILI-Concern",
            "section": str(row.get("LabelSection") or ""),
            "mw": round(mws[i], 1),
            "tan": round(oof_max_tan[i], 3),
            "cos": round(oof_top5_cos[i], 3),
        })

    fp_packed = np.packbits(fp_bits, axis=1)

    def b64_f16(arr: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr, dtype=np.float16).tobytes()).decode("ascii")

    artifact = {
        "version": "2.0",
        "model_family": "5-Seed Balanced Random Forest (5 x 200 trees, balanced Platt calibration, natural cutoff = 0.50)",
        "uncertainty_method": "Infinitesimal Jackknife (Wager-Hastie-Efron 2014) + VitroBERT Embedding Distance",
        "task": "Clinical DILI (FDA DILIrank 2.0: vMost-DILI-Concern vs vNo-DILI-Concern, <= 128 tokens)",
        "decision_threshold": 0.50,
        "dim": 768,
        "count": len(items),
        "metrics_scaffold_cv": {
            "n_compounds": int(len(y)),
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
            "n_scaffolds": int(len(set(scaffolds))),
            "decision_threshold": 0.50,
            "roc_auc": round(auc_all, 4),
            "roc_auc_confident_75pct": round(auc_75, 4),
            "roc_auc_confident_50pct": round(auc_50, 4),
            "balanced_accuracy_at_0_50": round(bacc_05, 4),
            "sensitivity_at_0_50": round(sens_05, 4),
            "specificity_at_0_50": round(spec_05, 4),
            "aupr": round(aupr_all, 4),
            "balanced_brier": round(brier_bal, 4),
            "balanced_ece": round(ece_bal, 4),
        },
        "applicability_domain": ad_bounds,
        "calibration": {
            "decision_threshold": 0.50,
            "mondrian_nonconf_pos": [round(float(v), 5) for v in nonconf_pos],
            "mondrian_nonconf_neg": [round(float(v), 5) for v in nonconf_neg],
        },
        "rf_ensemble": packed_rf,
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
