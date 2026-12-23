"""Calibrated Clinical DILI Ensemble Predictor with Uncertainty Quantification for VitroBERT.

Pipeline:
    SMILES -> Kekulized standardization -> 768-D VitroBERT-Public embedding ->
    20-model Heterogeneous Ensemble (10 Residual MLPs + 10 RBF-Kernel Classifiers,
    trained on FDA DILIrank 2.0 vMost-DILI-Concern vs vNo-DILI-Concern) ->
    Calibrated probability + Epistemic uncertainty (SD & 95% CI) +
    Mondrian Conformal 90%-coverage decision + Morgan ECFP4 Applicability Domain.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
from huggingface_hub import hf_hub_download
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

from vitrobert.model import DEFAULT_HF_REPO, VitroBERT
from vitrobert.tokenizer import standardize_smiles

ENSEMBLE_FILENAME = "clinical_dili_ensemble.json"


def _decode_f16(b64_str: str, shape=None) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.float16).astype(np.float32)
    return arr.reshape(shape) if shape is not None else arr


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class VitroBERTDILIPredictor:
    """End-to-end Clinical DILI predictor with epistemic & conformal uncertainty on VitroBERT embeddings."""

    def __init__(self, encoder: VitroBERT, bundle: dict) -> None:
        self.encoder = encoder
        self.bundle = bundle
        self.count = int(bundle["count"])
        self.dim = int(bundle["dim"])
        self.hidden = int(bundle["hidden"])
        self.items = bundle["items"]
        self.metrics = bundle["metrics_scaffold_cv"]
        self.cal = bundle["calibration"]

        self.mu = _decode_f16(bundle["scaler"]["mu"], (self.dim,))
        self.sd = _decode_f16(bundle["scaler"]["sd"], (self.dim,))
        self.rbf_gamma = float(bundle["rbf_gamma"])
        self.support_unit = _decode_f16(bundle["support_embeddings_f16_b64"], (self.count, self.dim))

        packed = np.frombuffer(
            base64.b64decode(bundle["support_ecfp1024_packed_b64"]), dtype=np.uint8
        ).reshape(self.count, 128)
        self.support_fp = np.unpackbits(packed, axis=1).astype(np.float32)  # (N, 1024)
        self.support_fp_sum = self.support_fp.sum(axis=1)

        self.mlps = []
        for m in bundle["mlp_models"]:
            self.mlps.append({
                "fc1_w": _decode_f16(m["fc1_w"], (self.hidden, self.dim)),
                "fc1_b": _decode_f16(m["fc1_b"], (self.hidden,)),
                "ln1_w": _decode_f16(m["ln1_w"], (self.hidden,)),
                "ln1_b": _decode_f16(m["ln1_b"], (self.hidden,)),
                "fc2_w": _decode_f16(m["fc2_w"], (1, self.hidden))[0],
                "fc2_b": float(m["fc2_b"]),
                "skip_w": _decode_f16(m["skip_w"], (1, self.dim))[0],
                "skip_b": float(m["skip_b"]),
                "platt_a": float(m["platt_a"]),
                "platt_b": float(m["platt_b"]),
            })

        self.rbfs = [
            {"w": _decode_f16(r["w"], (self.count,)), "b": float(r["b"])}
            for r in bundle["rbf_models"]
        ]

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
        X_std = (X_unit - self.mu[None, :]) / self.sd[None, :]

        member_raw = []
        for m in self.mlps:
            z1 = X_std @ m["fc1_w"].T + m["fc1_b"][None, :]
            mean1 = z1.mean(axis=1, keepdims=True)
            var1 = ((z1 - mean1) ** 2).mean(axis=1, keepdims=True)
            ln1 = ((z1 - mean1) / np.sqrt(var1 + 1e-5)) * m["ln1_w"][None, :] + m["ln1_b"][None, :]
            h = _silu(ln1)
            out = (h @ m["fc2_w"] + m["fc2_b"]) + 0.3 * (X_std @ m["skip_w"] + m["skip_b"])
            member_raw.append(_sigmoid(m["platt_a"] * out + m["platt_b"]))

        cos_sim = X_unit @ self.support_unit.T
        K_q = np.exp(-2.0 * self.rbf_gamma * np.clip(1.0 - cos_sim, 0.0, 2.0))
        for r in self.rbfs:
            member_raw.append(_sigmoid(K_q @ r["w"] + r["b"]))

        M_raw = np.asarray(member_raw, dtype=np.float32)  # (20, N)
        eps = 1e-5
        lg = np.log(np.clip(M_raw, eps, 1.0 - eps) / np.clip(1.0 - M_raw, eps, 1.0 - eps))
        M_cal = _sigmoid(self.cal["global_logit_a"] * lg + self.cal["global_logit_b"])

        p_mean = M_cal.mean(axis=0)
        p_std = M_cal.std(axis=0)
        ci_low = np.percentile(M_cal, 2.5, axis=0)
        ci_high = np.percentile(M_cal, 97.5, axis=0)

        th90 = float(self.cal["threshold_90pct_specificity"])
        ad_in = float(self.cal["ad_in_domain_tanimoto"])
        ad_b = float(self.cal["ad_borderline_tanimoto"])

        results: List[Dict[str, object]] = []
        for i in range(n):
            smi_str = smiles[i] if smiles is not None else ""
            if not bool(valid_mask[i]):
                results.append({
                    "smiles": smi_str,
                    "valid": False,
                    "p_dili": None,
                    "p_std": None,
                    "ci95": None,
                    "flag_90pct_specificity": None,
                    "conformal_set": "Invalid SMILES",
                    "p_value_dili": None,
                    "p_value_no_dili": None,
                    "max_tanimoto_sim": None,
                    "max_embedding_sim": None,
                    "applicability_domain": "Invalid",
                    "nearest_clinical_drug": None,
                })
                continue

            pm = float(p_mean[i])
            ps = float(p_std[i])
            # Mondrian conformal p-values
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
            if smi_str:
                kek = standardize_smiles(smi_str, largest_fragment_only=True)
                mol = Chem.MolFromSmiles(kek) if kek else None
                if mol is not None:
                    qfp = self._mfpgen.GetFingerprintAsNumPy(mol).astype(np.float32)
                    dot = self.support_fp @ qfp
                    denom = np.maximum(self.support_fp_sum + qfp.sum() - dot, 1.0)
                    max_tan = float((dot / denom).max())

            best_j = int(np.argmax(cos_sim[i]))
            max_cos = float(cos_sim[i, best_j])
            nearest = self.items[best_j]

            if max_tan is not None:
                if max_tan >= ad_in:
                    ad_status = "In-Domain"
                elif max_tan >= ad_b:
                    ad_status = "Borderline"
                else:
                    ad_status = "Out-of-Domain (Novel Chemotype)"
            else:
                ad_status = "In-Domain" if max_cos >= 0.65 else "Out-of-Domain"

            results.append({
                "smiles": smi_str,
                "valid": True,
                "p_dili": round(pm, 4),
                "p_std": round(ps, 4),
                "ci95": (round(float(ci_low[i]), 4), round(float(ci_high[i]), 4)),
                "flag_90pct_specificity": bool(pm >= th90),
                "conformal_set": conf_label,
                "p_value_dili": round(pval_pos, 4),
                "p_value_no_dili": round(pval_neg, 4),
                "max_tanimoto_sim": round(max_tan, 4) if max_tan is not None else None,
                "max_embedding_sim": round(max_cos, 4),
                "applicability_domain": ad_status,
                "nearest_clinical_drug": f"{nearest['name']} ({nearest['concern']}, sim={max_cos:.2f})",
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
            truncate=True,
            return_valid_mask=True,
        )
        out = self.predict_from_embeddings(emb, smiles=smi_list, valid_mask=valid, conformal_alpha=conformal_alpha)
        return out[0] if single else out
