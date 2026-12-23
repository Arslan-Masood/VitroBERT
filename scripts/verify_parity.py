#!/usr/bin/env python3
"""Verify numerical parity between converted Hugging Face VitroBERT-Public and original paper CSV embeddings."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vitrobert import VitroBERT


def check_csv(model: VitroBERT, csv_path: Path, smiles_col: str, standardize: bool, label: str) -> float:
    df = pd.read_csv(csv_path)
    if "valid" in df.columns:
        df = df[df["valid"].astype(bool)].reset_index(drop=True)
    feat_cols = [str(i) for i in range(768)]
    ref = df[feat_cols].to_numpy(dtype=np.float32)
    smiles = df[smiles_col].astype(str).tolist()

    pred, valid = model.embed(smiles, batch_size=64, standardize=standardize, return_valid_mask=True)
    assert valid.all(), f"[{label}] Some reference SMILES marked invalid: {(~valid).sum()}"

    diff = np.abs(pred - ref)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    cos = np.sum(pred * ref, axis=1) / (
        np.linalg.norm(pred, axis=1) * np.linalg.norm(ref, axis=1) + 1e-12
    )
    min_cos = float(cos.min())
    print(
        f"[{label:45s}] N={len(smiles):3d} | max_abs_diff={max_abs:.2e} | "
        f"mean_abs_diff={mean_abs:.2e} | min_cosine={min_cos:.8f}"
    )
    return max_abs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    import torch
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = VitroBERT.from_pretrained(args.model_dir, device=dev, load_heads=True)

    checks = [
        (
            Path("/scratch/work/masooda1/schizophrenia_project/schizophrenia_drugs_VitroBERT_features.csv"),
            "SMILES",
            False,
            "schizophrenia_drugs (pre-Kekulized)",
        ),
        (
            Path("/scratch/work/masooda1/ToxBERT/data/downstream_data/invivo_embeddings/invivo_train_Split_RandomPick_epoch_9_step_0.csv"),
            "SMILES",
            False,
            "TG-GATES train RandomPick (pre-Kekulized)",
        ),
        (
            Path("/scratch/work/masooda1/ToxBERT/data/downstream_data/invivo_embeddings/invivo_test_Split_RandomPick_epoch_9_step_0.csv"),
            "SMILES",
            False,
            "TG-GATES test RandomPick (pre-Kekulized)",
        ),
        (
            Path("/scratch/work/masooda1/ToxBERT/data/downstream_data/invivo_embeddings/invivo_test_Split_RandomPick_epoch_9_step_0.csv"),
            "SMILES",
            True,
            "TG-GATES test RandomPick (RDKit standardized)",
        ),
    ]

    max_err = 0.0
    for path, col, std, label in checks:
        if path.exists():
            err = check_csv(model, path, col, std, label)
            if not std:
                max_err = max(max_err, err)

    # Also test native Hugging Face AutoModel + AutoTokenizer directly
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(args.model_dir))
    hf_model = AutoModel.from_pretrained(str(args.model_dir)).eval()
    test_smi = "CC(=O)NC1=CC=C(O)C=C1"
    encoded = tok(test_smi, return_tensors="pt", padding="max_length", max_length=128)
    import torch

    with torch.inference_mode():
        hf_vec = hf_model(**encoded).pooler_output[0].numpy()
    wrap_vec = model.embed(test_smi, standardize=False)
    hf_diff = float(np.abs(hf_vec - wrap_vec).max())
    print(f"[Native HF AutoModel vs VitroBERT wrapper     ] max_abs_diff={hf_diff:.2e}")

    # Test optional in vitro head
    probs, v = model.predict_invitro([test_smi])
    print(f"[Optional 1243-task in vitro head             ] shape={probs.shape}, range=[{probs.min():.4f}, {probs.max():.4f}]")

    assert max_err < 1e-4, f"Parity check failed: max_abs_diff={max_err}"
    assert hf_diff < 1e-5, f"HF AutoModel parity failed: {hf_diff}"
    print("\nALL PARITY CHECKS PASSED!")


if __name__ == "__main__":
    main()
