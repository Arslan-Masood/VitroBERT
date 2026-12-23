# VitroBERT

[![Project Page](https://img.shields.io/badge/Project-VitroBERT-0f766e)](https://arslan-masood.github.io/VitroBERT/)
[![Paper](https://img.shields.io/badge/Paper-Journal%20of%20Cheminformatics-blue)](https://doi.org/10.1186/s13321-025-01048-7)
[![Model](https://img.shields.io/badge/Model-VitroBERT--Public-yellow)](https://huggingface.co/arslanmasood/VitroBERT-Public)
[![Datasets](https://img.shields.io/badge/Datasets-VitroBERT--Datasets-orange)](https://huggingface.co/datasets/arslanmasood/VitroBERT-Datasets)
[![Demo](https://img.shields.io/badge/Space-VitroBERT--Explorer-teal)](https://huggingface.co/spaces/arslanmasood/VitroBERT-Explorer)
[![PyPI](https://img.shields.io/pypi/v/vitrobert?color=blue)](https://pypi.org/project/vitrobert/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arslan-Masood/VitroBERT/blob/main/notebooks/VitroBERT_Quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](https://github.com/Arslan-Masood/VitroBERT/blob/main/LICENSE)

**VitroBERT** is a BERT-based molecular encoder pretrained jointly on SMILES masked language modeling, 200 RDKit physicochemical properties, and **1,243 ChEMBL20 *in vitro* biological assays** (~445,000 molecules). While unsupervised chemical language models (MolBERT, ChemBERTa, MoLFormer) learn representations purely from molecular structure, incorporating *in vitro* biological supervision yields biologically informed 768-D embeddings that improve downstream drug-induced liver injury (DILI) and toxicity prediction.

This repository provides the Python package, benchmarks, and Colab notebook for `VitroBERT-Public` (*Masood et al., Journal of Cheminformatics, 2025*), with pretrained weights at [`arslanmasood/VitroBERT-Public`](https://huggingface.co/arslanmasood/VitroBERT-Public) and datasets at [`arslanmasood/VitroBERT-Datasets`](https://huggingface.co/datasets/arslanmasood/VitroBERT-Datasets).

<p align="center">
  <img src="https://raw.githubusercontent.com/Arslan-Masood/VitroBERT/main/assets/vitrobert_architecture.png" width="65%" alt="VitroBERT Architecture"/>
</p>

## Install

```bash
pip install vitrobert
```

## Quickstart

```python
from vitrobert import VitroBERT

model = VitroBERT.from_pretrained("arslanmasood/VitroBERT-Public")
emb = model.embed(["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"])  # (2, 768)
```

CLI:

```bash
vitrobert-embed --input molecules.csv --smiles-col SMILES --output embeddings.csv --largest-fragment
```

<details>
<summary>Clinical DILI Classifier + Uncertainty &amp; Applicability Domain (<code>VitroBERTDILIPredictor</code>)</summary>

5-Seed Balanced Random Forest trained on FDA DILIrank 2.0 (`vMost-DILI` vs `vNo-DILI`, `N = 507`, `≤ 128` tokens, natural `0.50` cutoff) with Infinitesimal Jackknife uncertainty:

```python
from vitrobert import VitroBERTDILIPredictor

dili = VitroBERTDILIPredictor.from_pretrained("arslanmasood/VitroBERT-Public")
res = dili.predict("CC1=C(C)C2=C(CCC(C)(COC3=CC=C(CC4SC(=O)NC4=O)C=C3)O2)C(C)=C1O")  # Troglitazone
print(res["p_dili"], res["p_std"], res["ci95"], res["dili_risk"], res["applicability_domain"])
```

</details>

<details>
<summary>Integrations: <code>scikit-learn</code> / <code>molfeat</code>, <code>DeepChem</code>, and native Hugging Face <code>transformers</code></summary>

```python
# scikit-learn / molfeat
from vitrobert.integrations import VitroBERTTransformer
X = VitroBERTTransformer()(["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"])

# DeepChem
from vitrobert.integrations import VitroBERTFeaturizer
X = VitroBERTFeaturizer().featurize(["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"])

# Native Hugging Face transformers (without installing vitrobert)
import torch
from rdkit import Chem
from transformers import AutoModel, AutoTokenizer

def to_kekule(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True)

tok = AutoTokenizer.from_pretrained("arslanmasood/VitroBERT-Public")
enc = AutoModel.from_pretrained("arslanmasood/VitroBERT-Public").eval()
inp = tok([to_kekule("CC(=O)Nc1ccc(O)cc1")], return_tensors="pt", padding="max_length", max_length=128)
with torch.inference_mode():
    emb = enc(**inp).pooler_output  # (1, 768)
```

</details>

## Datasets

Hosted at [`arslanmasood/VitroBERT-Datasets`](https://huggingface.co/datasets/arslanmasood/VitroBERT-Datasets):

| Stage | Dataset | Config Name | Molecules | Targets |
| :--- | :--- | :--- | :---: | :--- |
| **Pretraining** | ChEMBL20 *in vitro* | `chembl20_invitro_pretraining` | 445,417 | 1,243 binary assays |
| **Downstream** | Open TG-GATEs Biochem (Random) | `tggates_biochemistry_random` | 109 train / 24 test | 7 liver enzymes |
| **Downstream** | Open TG-GATEs Biochem (Similarity) | `tggates_biochemistry_similarity` | 110 train / 23 test | 7 liver enzymes |
| **Downstream** | Open TG-GATEs Histopathology | `tggates_histopathology` | 129 | 13 pathology endpoints |
| **Downstream** | DrugMatrix Biochem | `drugmatrix_biochemistry` | 320 | 5 liver enzymes |

```python
from datasets import load_dataset

# Curated ChEMBL20 in vitro pretraining dataset (445k molecules x 1,243 binary assays)
pretrain = load_dataset("arslanmasood/VitroBERT-Datasets", "chembl20_invitro_pretraining", split="train")

# Downstream Open TG-GATEs split
ds = load_dataset("arslanmasood/VitroBERT-Datasets", "tggates_biochemistry_random")
```

## Benchmarks

<p align="center">
  <img src="https://raw.githubusercontent.com/Arslan-Masood/VitroBERT/main/assets/benchmarks.png" width="95%" alt="VitroBERT-Public Benchmarks"/>
</p>

**Open TG-GATEs Liver Biochemistry** (Paper Table 4):

| Model | Random AUPR | Random ROC-AUC | Random MCC | Similarity AUPR | Similarity ROC-AUC | Similarity MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ChemBERTa-77M-MLM | 0.41 ± 0.017 | 0.42 ± 0.036 | 0.16 ± 0.021 | 0.37 ± 0.016 | 0.51 ± 0.024 | 0.26 ± 0.030 |
| ChemBERTa-77M-MTR | 0.48 ± 0.025 | 0.55 ± 0.013 | 0.24 ± 0.022 | 0.32 ± 0.028 | 0.47 ± 0.023 | 0.22 ± 0.018 |
| MoLFormer-XL-10pct | 0.46 ± 0.045 | 0.48 ± 0.029 | 0.23 ± 0.022 | **0.40 ± 0.105** | 0.53 ± 0.085 | 0.28 ± 0.085 |
| MolBERT | 0.48 ± 0.015 | 0.62 ± 0.025 | 0.30 ± 0.024 | 0.37 ± 0.027 | 0.48 ± 0.022 | 0.25 ± 0.033 |
| **VitroBERT-Public** | **0.62 ± 0.066** | **0.68 ± 0.031** | **0.37 ± 0.037** | **0.40 ± 0.037** | **0.55 ± 0.043** | **0.31 ± 0.027** |

**Public Toxicity Benchmarks** (Frozen embeddings + L2 Logistic Regression, 5-fold scaffold CV — [`scripts/benchmark_public_dili.py`](https://github.com/Arslan-Masood/VitroBERT/blob/main/scripts/benchmark_public_dili.py)):

| Benchmark | Representation | AUPR | ROC-AUC | MCC |
| :--- | :--- | :---: | :---: | :---: |
| **Tox21** (7,831 mols, 12 tasks) | ECFP4 / MolBERT / **VitroBERT** / **VitroBERT+ECFP4** | 0.309 / 0.343 / **0.403** / **0.408** | 0.720 / 0.773 / **0.801** / **0.802** | 0.267 / 0.295 / **0.336** / **0.365** |
| **ClinTox** (1,478 mols, `CT_TOX`) | ECFP4 / MolBERT / **VitroBERT** / **VitroBERT+ECFP4** | 0.318 / 0.419 / 0.420 / **0.443** | 0.739 / 0.828 / **0.853** / 0.824 | 0.276 / 0.323 / **0.383** / **0.429** |
| **DILIst** (1,111 mols, 1 task) | ECFP4 / MolBERT / **VitroBERT** | 0.715 / 0.747 / **0.751** | 0.573 / 0.625 / **0.630** | 0.110 / **0.182** / 0.180 |
| **DrugMatrix** (320 mols, 5 tasks) | ECFP4 / MolBERT / **VitroBERT** / **VitroBERT+ECFP4** | 0.250 / 0.250 / 0.227 / **0.275** | 0.556 / 0.604 / **0.612** / 0.583 | 0.138 / 0.164 / 0.131 / **0.175** |

## Citation

```bibtex
@article{masood2025vitrobert,
  title={VitroBert: modeling DILI by pretraining BERT on in vitro data},
  author={Masood, Muhammad Arslan and Nagaraja, Anamya Ajjolli and Belaid, Katia and Mesens, Natalie and Ceulemans, Hugo and Kaski, Samuel and Herman, Dorota and Heinonen, Markus},
  journal={Journal of Cheminformatics},
  volume={17},
  number={1},
  pages={119},
  year={2025},
  publisher={Springer},
  doi={10.1186/s13321-025-01048-7}
}
```
