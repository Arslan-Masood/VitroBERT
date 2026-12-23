"""Calibrated 5-Seed Balanced Random Forest Clinical DILI Predictor for VitroBERT.

Pipeline:
    SMILES -> Strict <= 128-token Kekulized standardization (no truncation) ->
    768-D VitroBERT-Public embedding ->
    5-Seed Balanced Random Forest (5 x 200 trees, trained on FDA DILIrank 2.0
    vMost-DILI-Concern vs vNo-DILI-Concern with balanced-prior Platt calibration,
    natural decision cutoff = 0.50) ->
    Calibrated probability + Infinitesimal Jackknife (Wager-Hastie-Efron 2014) SE +
    Explicit 3-Tier Applicability Domain (Sequence, Physchem, ECFP4 & Bio-Embedding).
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from huggingface_hub import hf_hub_download
from rdkit import Chem
from rdkit.Chem import Descriptors, rdFingerprintGenerator

from vitrobert.model import DEFAULT_HF_REPO, VitroBERT
from vitrobert.tokenizer import standardize_smiles

ENSEMBLE_FILENAME = "clinical_dili_ensemble.json"


def _decode_b64(b64_str: str, dtype, shape=None) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=dtype)
    if dtype == np.float16:
        arr = arr.astype(np.float32)
    else:
        arr = arr.copy()
    return arr.reshape(shape) if shape is not None else arr


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class VitroBERTDILIPredictor:
    """End-to-end Clinical DILI predictor (5-Seed Balanced RF + Infinitesimal Jackknife + Applicability Domain)."""

    def __init__(self, encoder: VitroBERT, bundle: dict) -> None:
        self.encoder = encoder
        self.bundle = bundle
        self.count = int(bundle["count"])
        self.dim = int(bundle["dim"])
        self.threshold = float(bundle.get("decision_threshold", 0.50))
        self.items = bundle["items"]
        self.metrics = bundle["metrics_scaffold_cv"]
        self.ad_bounds = bundle["applicability_domain"]
        self.cal = bundle["calibration"]

        self.support_unit = _decode_b64(
            bundle["support_embeddings_f16_b64"], np.float16, (self.count, self.dim)
        )
        packed = _decode_b64(
            bundle["support_ecfp1024_packed_b64"], np.uint8, (self.count, 128)
        )
        self.support_fp = np.unpackbits(packed, axis=1).astype(np.float32)
        self.support_fp_sum = self.support_fp.sum(axis=1)

        rf = bundle["rf_ensemble"]
        self.n_total_trees = int(rf["n_total_trees"])
        self.max_depth = int(rf["max_depth"])
        self.platt_eps = float(rf.get("platt_eps", 1e-3))
        self.tree_roots = _decode_b64(rf["tree_roots_i32_b64"], np.int32)
        self.feat = _decode_b64(rf["feat_i16_b64"], np.int16)
        self.left = _decode_b64(rf["left_i32_b64"], np.int32)
        self.right = _decode_b64(rf["right_i32_b64"], np.int32)
        self.val = _decode_b64(rf["val_f32_b64"], np.float32)

        self.forests = []
        for fm in rf["forests"]:
            n_sub = int(fm["n_sub"])
            n_trees = int(fm["n_trees"])
            inbag = _decode_b64(fm["inbag_u8_b64"], np.uint8, (n_sub, n_trees)).astype(np.float32)
            self.forests.append({
                "seed": int(fm["seed"]),
                "tree_start": int(fm["tree_start"]),
                "n_trees": n_trees,
                "n_sub": n_sub,
                "platt_a": float(fm["platt_a"]),
                "platt_b": float(fm["platt_b"]),
                "inbag_centered": inbag - inbag.mean(axis=1, keepdims=True),
            })

        self.nonconf_pos = np.asarray(self.cal["mondrian_nonconf_pos"], dtype=np.float32)
        self.nonconf_neg = np.asarray(self.cal["mondrian_nonconf_neg"], dtype=np.float32)
        self._mfpgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: Union[str, Path] = DEFAULT_HF_REPO,
        device: Optional[str] = None,
        ensemble_path: Optional[Union[str, Path]] = None,
    ) -> "VitroBERTDILIPredictor":
        encoder = VitroBERT.from_pretrained(model_name_or_path, device=device)
        if ensemble_path is not None:
            ens_file = Path(ensemble_path)
        else:
            local_candidate = Path(str(model_name_or_path)) / ENSEMBLE_FILENAME
            if local_candidate.is_file():
                ens_file = local_candidate
            else:
                ens_file = Path(
                    hf_hub_download(repo_id=str(model_name_or_path), filename=ENSEMBLE_FILENAME)
                )
        bundle = json.loads(ens_file.read_text(encoding="utf-8"))
        return cls(encoder=encoder, bundle=bundle)

    def _eval_all_trees(self, X_unit: np.ndarray) -> np.ndarray:
        """Vectorized CART evaluation across all 1,000 trees; returns shape (N, n_total_trees)."""
        n = X_unit.shape[0]
        nodes = np.broadcast_to(self.tree_roots[None, :], (n, self.n_total_trees)).copy()
        for _ in range(self.max_depth + 1):
            f = self.feat[nodes]
            active = f >= 0
            if not active.any():
                break
            f_safe = np.maximum(f, 0)
            x_val = np.take_along_axis(X_unit, f_safe, axis=1)
            go_left = x_val <= self.val[nodes]
            nxt = np.where(go_left, self.left[nodes], self.right[nodes])
            nodes = np.where(active, nxt, nodes)
        return self.val[nodes]

    def predict_from_embeddings(
        self,
        embeddings: np.ndarray,
        smiles: Optional[Sequence[str]] = None,
        valid_mask: Optional[np.ndarray] = None,
        conformal_alpha: float = 0.10,
    ) -> List[Dict[str, object]]:
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb[None, :]
        n = emb.shape[0]
        if valid_mask is None:
            valid_mask = np.linalg.norm(emb, axis=1) > 1e-8

        norms = np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12
        X_unit = emb / norms
        all_tree_probs = self._eval_all_trees(X_unit)  # (N, 1000)

        seed_probs = []
        ij_ses = []
        eps = self.platt_eps
        for fm in self.forests:
            t0 = fm["tree_start"]
            B = fm["n_trees"]
            tp = all_tree_probs[:, t0 : t0 + B].T  # (B, N)
            raw_p = np.clip(tp.mean(axis=0), eps, 1.0 - eps)
            raw_lg = np.log(raw_p / (1.0 - raw_p))
            p_cal = _sigmoid(fm["platt_a"] * raw_lg + fm["platt_b"])
            seed_probs.append(p_cal)

            tp_c = tp - tp.mean(axis=0, keepdims=True)
            cov_ij = (fm["inbag_centered"] @ tp_c) / float(B)
            var_raw = np.sum(cov_ij ** 2, axis=0)
            bias = (float(fm["n_sub"]) / float(B * B)) * np.sum(tp_c ** 2, axis=0)
            var_ij = np.maximum(var_raw - bias, 1e-5)

            dp_draw = (p_cal * (1.0 - p_cal)) * abs(fm["platt_a"]) / np.maximum(raw_p * (1.0 - raw_p), eps)
            ij_ses.append(np.sqrt(var_ij) * dp_draw)

        arr_p = np.asarray(seed_probs, dtype=np.float32)   # (5, N)
        arr_ij = np.asarray(ij_ses, dtype=np.float32)      # (5, N)
        p_mean = arr_p.mean(axis=0)
        p_std = np.sqrt(np.mean(arr_ij ** 2, axis=0) + arr_p.var(axis=0))

        cos_sim = X_unit @ self.support_unit.T
        cos_sorted = np.sort(cos_sim, axis=1)[:, ::-1]
        top5_cos_arr = cos_sorted[:, :5].mean(axis=1)
        u_dist_arr = p_std * (1.0 + 2.0 * (1.0 - top5_cos_arr))

        b = self.ad_bounds
        results: List[Dict[str, object]] = []
        for i in range(n):
            smi_str = smiles[i] if smiles is not None else ""
            n_tokens = None
            reject_reason = None
            if smi_str:
                _, mask_i, _, ok_i = self.encoder.tokenizer.tokenize_single(
                    smi_str, largest_fragment_only=True
                )
                if ok_i:
                    n_tokens = int(sum(mask_i))
                else:
                    kek_chk = standardize_smiles(smi_str, largest_fragment_only=True)
                    if kek_chk is not None:
                        enc_len = len(self.encoder.tokenizer.encode_multichar(kek_chk)) + 2
                        if enc_len > int(b["max_tokens"]):
                            n_tokens = enc_len
                            reject_reason = f"Exceeds {b['max_tokens']}-token limit ({enc_len} tokens; truncation disabled)"

            if not bool(valid_mask[i]):
                ad_lbl = "Rejected (>128 Tokens)" if reject_reason else "Invalid"
                results.append({
                    "smiles": smi_str,
                    "valid": False,
                    "n_tokens": n_tokens,
                    "p_dili": None,
                    "p_std": None,
                    "uncertainty_score": None,
                    "ci95": None,
                    "dili_risk": None,
                    "flag_50pct_cutoff": None,
                    "conformal_set": ad_lbl,
                    "p_value_dili": None,
                    "p_value_no_dili": None,
                    "max_tanimoto_sim": None,
                    "top5_embedding_sim": None,
                    "max_embedding_sim": None,
                    "applicability_domain": ad_lbl,
                    "ad_warnings": [reject_reason] if reject_reason else ["Invalid or unsupported SMILES"],
                    "nearest_clinical_drug": None,
                })
                continue

            pm = float(p_mean[i])
            ps = float(p_std[i])
            ci_lo = float(np.clip(pm - 1.96 * ps, 0.0, 1.0))
            ci_hi = float(np.clip(pm + 1.96 * ps, 0.0, 1.0))

            s_pos = 1.0 - pm
            s_neg = pm
            pval_pos = float(((self.nonconf_pos >= s_pos).sum() + 1.0) / (len(self.nonconf_pos) + 1.0))
            pval_neg = float(((self.nonconf_neg >= s_neg).sum() + 1.0) / (len(self.nonconf_neg) + 1.0))
            in_pos = pval_pos > conformal_alpha
            in_neg = pval_neg > conformal_alpha
            if in_pos and not in_neg:
                conf_label = "Elevated DILI Risk"
            elif in_neg and not in_pos:
                conf_label = "Low DILI Risk"
            else:
                conf_label = "Uncertain (Abstain)"

            max_tan = None
            mw_val = None
            tpsa_val = None
            best_tan_j = None
            if smi_str:
                kek = standardize_smiles(smi_str, largest_fragment_only=True)
                mol = Chem.MolFromSmiles(kek) if kek else None
                if mol is not None:
                    mw_val = float(Descriptors.MolWt(mol))
                    tpsa_val = float(Descriptors.TPSA(mol))
                    qfp = self._mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
                    dot = self.support_fp @ qfp
                    denom = np.maximum(self.support_fp_sum + qfp.sum() - dot, 1.0)
                    tans = dot / denom
                    best_tan_j = int(np.argmax(tans))
                    max_tan = float(tans[best_tan_j])

            best_cos_j = int(np.argmax(cos_sim[i]))
            max_cos = float(cos_sim[i, best_cos_j])
            top5_cos = float(top5_cos_arr[i])
            nearest = self.items[best_tan_j if best_tan_j is not None else best_cos_j]

            warnings: List[str] = []
            if top5_cos < float(b["top5_cos_5pct"]):
                warnings.append(f"Sparse bio-embedding neighborhood ({top5_cos:.3f} < {b['top5_cos_5pct']})")
            if max_tan is not None and max_tan < float(b["max_tan_5pct"]):
                warnings.append(f"Novel 2D structure (ECFP4 {max_tan:.3f} < {b['max_tan_5pct']})")
            if mw_val is not None and mw_val > float(b["mw_95pct"]):
                warnings.append(f"MW {mw_val:.1f} Da > 95th pct ({b['mw_95pct']} Da)")
            if tpsa_val is not None and tpsa_val > float(b["tpsa_95pct"]):
                warnings.append(f"TPSA {tpsa_val:.1f} > 95th pct ({b['tpsa_95pct']})")

            if (
                top5_cos < float(b["top5_cos_1pct"])
                or (max_tan is not None and max_tan < float(b["max_tan_5pct"]) and top5_cos < float(b["top5_cos_5pct"]))
                or (mw_val is not None and mw_val > float(b["mw_99pct"]))
            ):
                ad_status = "Out-of-Domain"
            elif warnings:
                ad_status = "Borderline"
            else:
                ad_status = "In-Domain"

            is_risk = bool(pm >= self.threshold)
            results.append({
                "smiles": smi_str,
                "valid": True,
                "n_tokens": n_tokens,
                "mw": round(mw_val, 1) if mw_val is not None else None,
                "tpsa": round(tpsa_val, 1) if tpsa_val is not None else None,
                "p_dili": round(pm, 4),
                "p_std": round(ps, 4),
                "uncertainty_score": round(float(u_dist_arr[i]), 4),
                "ci95": (round(ci_lo, 4), round(ci_hi, 4)),
                "dili_risk": "DILI Risk" if is_risk else "Low DILI Risk",
                "flag_50pct_cutoff": is_risk,
                "conformal_set": conf_label,
                "p_value_dili": round(pval_pos, 4),
                "p_value_no_dili": round(pval_neg, 4),
                "max_tanimoto_sim": round(max_tan, 4) if max_tan is not None else None,
                "top5_embedding_sim": round(top5_cos, 4),
                "max_embedding_sim": round(max_cos, 4),
                "applicability_domain": ad_status,
                "ad_warnings": warnings,
                "nearest_clinical_drug": f"{nearest['name']} ({nearest['concern']})",
            })
        return results

    def predict(
        self,
        smiles: Union[str, Sequence[str]],
        batch_size: int = 64,
        conformal_alpha: float = 0.10,
    ) -> Union[Dict[str, object], List[Dict[str, object]]]:
        single = isinstance(smiles, str)
        smi_list = [smiles] if single else list(smiles)
        emb, valid = self.encoder.embed(
            smi_list,
            batch_size=batch_size,
            largest_fragment_only=True,
            return_valid_mask=True,
        )
        out = self.predict_from_embeddings(emb, smiles=smi_list, valid_mask=valid, conformal_alpha=conformal_alpha)
        return out[0] if single else out
