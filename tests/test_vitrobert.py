"""Unit tests for VitroBERT tokenizer, model wrapper, and integrations."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from vitrobert import VitroBERT, VitroBERTDILIPredictor, VitroBERTTokenizer, standardize_smiles
from vitrobert.integrations import VitroBERTFeaturizer, VitroBERTTransformer

LOCAL_HF_DIR = os.environ.get("VITROBERT_TEST_MODEL_DIR", "/scratch/work/masooda1/VitroBERT_hf_model")


def test_tokenizer_vocab_and_multichar():
    tok = VitroBERTTokenizer(max_length=128)
    assert tok.vocab_size == 42
    assert tok.pad_token_id == 0
    assert tok.cls_token_id == 1
    assert tok.sep_token_id == 2
    assert tok.mask_token_id == 3

    # Aromatic aspirin -> Kekulized -> valid tokenization
    batch = tok(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1", "ClC(Cl)(Cl)Cl"])
    assert batch["input_ids"].shape == (3, 128)
    assert batch["valid"].all()


def test_tokenizer_handles_invalid_and_metals():
    tok = VitroBERTTokenizer(max_length=128)
    batch = tok(["not_a_smiles", "[Na+].[Cl-]", "CC(=O)O"])
    assert batch["valid"].tolist() == [False, False, True]


def test_standardize_smiles_kekulizes():
    kek = standardize_smiles("CC(=O)Nc1ccc(O)cc1")
    assert kek == "CC(=O)NC1=CC=C(O)C=C1"


@pytest.mark.skipif(not Path(LOCAL_HF_DIR).exists(), reason="Local HF model dir not present")
def test_model_embedding_and_integrations():
    smiles = [
        "CC(=O)Oc1ccccc1C(=O)O",
        "CC(=O)Nc1ccc(O)cc1",
        "not_a_smiles",
    ]
    model = VitroBERT.from_pretrained(LOCAL_HF_DIR, device="cpu", load_heads=True)
    emb, valid = model.embed(smiles, return_valid_mask=True)
    assert emb.shape == (3, 768)
    assert valid.tolist() == [True, True, False]
    assert np.allclose(emb[2], 0.0)
    assert np.linalg.norm(emb[0]) > 1.0

    # Optional in vitro head
    probs, v = model.predict_invitro(smiles[:2])
    assert probs.shape == (2, 1243)
    assert np.all((probs >= 0.0) & (probs <= 1.0))

    # molfeat / sklearn transformer
    tr = VitroBERTTransformer(model_name=LOCAL_HF_DIR, device="cpu", largest_fragment_only=False)
    X_tr = tr(smiles[:2])
    assert np.allclose(X_tr, emb[:2], atol=1e-5)

    # DeepChem featurizer
    dc_feat = VitroBERTFeaturizer(model_name=LOCAL_HF_DIR, device="cpu", largest_fragment_only=False)
    X_dc = dc_feat.featurize(smiles[:2])
    assert np.allclose(X_dc, emb[:2], atol=1e-5)


@pytest.mark.skipif(
    not (Path(LOCAL_HF_DIR) / "clinical_dili_ensemble.json").exists(),
    reason="Local clinical DILI ensemble artifact not present",
)
def test_clinical_dili_predictor_and_uncertainty():
    predictor = VitroBERTDILIPredictor.from_pretrained(LOCAL_HF_DIR, device="cpu")
    res = predictor.predict([
        "CC1=C(C)C2=C(CCC(C)(COC3=CC=C(CC4SC(=O)NC4=O)C=C3)O2)C(C)=C1O",  # Troglitazone
        "CN(C)CCOC(c1ccccc1)c1ccccc1",                                      # Diphenhydramine
        "not_a_smiles",
    ])
    assert len(res) == 3
    assert res[0]["valid"] is True and res[1]["valid"] is True and res[2]["valid"] is False
    assert 0.0 <= res[0]["p_dili"] <= 1.0
    assert res[0]["p_std"] >= 0.0
    assert res[0]["p_dili"] > res[1]["p_dili"]
    assert res[0]["conformal_set"] in {"Elevated DILI Risk", "Low DILI Risk", "Uncertain (Abstain)"}
