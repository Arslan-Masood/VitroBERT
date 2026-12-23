# VitroBERT: Modeling DILI by Pretraining BERT on *In Vitro* Data

[![Paper](https://img.shields.io/badge/Journal%20of%20Cheminformatics-10.1186%2Fs13321--025--01048--7-blue)](https://doi.org/10.1186/s13321-025-01048-7)
[![Model](https://img.shields.io/badge/Hugging%20Face-VitroBERT--Public-yellow)](https://huggingface.co/arslanmasood/VitroBERT-Public)
[![Datasets](https://img.shields.io/badge/Hugging%20Face-VitroBERT--Datasets-orange)](https://huggingface.co/datasets/arslanmasood/VitroBERT-Datasets)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Arslan-Masood/VitroBERT/blob/main/notebooks/VitroBERT_Quickstart.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](LICENSE)

VitroBERT extends molecular BERT pretraining (MolBERT) with large-scale *in vitro* biological assay supervision (445,000 ChEMBL20 compounds across 1,243 assays in `VitroBERT-Public`) to learn biologically informed 768-dimensional molecular embeddings for drug-induced liver injury (DILI) and toxicity modeling.

<p align="center">
  <img src="assets/vitrobert_architecture.png" width="70%" alt="VitroBERT Architecture"/>
</p>

## Installation

```bash
pip install git+https://github.com/Arslan-Masood/VitroBERT.git
```

## Usage

### Embedding Extraction

```python
from vitrobert import VitroBERT

model = VitroBERT.from_pretrained("arslanmasood/VitroBERT-Public")
embeddings = model.embed([
    "CC(=O)Nc1ccc(O)cc1",      # Acetaminophen
    "CC(=O)Oc1ccccc1C(=O)O",   # Aspirin
    "CCCC(CCC)C(=O)O",         # Valproic acid
])
print(embeddings.shape)  # (3, 768)
```

### *In Vitro* Assay Predictions

```python
model = VitroBERT.from_pretrained("arslanmasood/VitroBERT-Public", load_heads=True)
assay_probs, valid = model.predict_invitro(["CC(=O)Nc1ccc(O)cc1"])
print(assay_probs.shape)  # (1, 1243)
```

### Command-Line Interface

```bash
vitrobert-embed --input molecules.csv --smiles-col SMILES --output vitrobert_embeddings.csv --largest-fragment
```

### Native `transformers` Usage

```python
import torch
from rdkit import Chem
from transformers import AutoModel, AutoTokenizer

def to_kekule(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    return Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=True)

tokenizer = AutoTokenizer.from_pretrained("arslanmasood/VitroBERT-Public")
encoder = AutoModel.from_pretrained("arslanmasood/VitroBERT-Public").eval()

inputs = tokenizer([to_kekule("CC(=O)Nc1ccc(O)cc1")], return_tensors="pt", padding="max_length", max_length=128)
with torch.inference_mode():
    emb = encoder(**inputs).pooler_output  # (1, 768)
```

### `scikit-learn` / `molfeat` & `DeepChem` Wrappers

```python
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from vitrobert.integrations import VitroBERTTransformer

pipe = make_pipeline(
    VitroBERTTransformer(),
    StandardScaler(),
    LogisticRegression(C=0.1, class_weight="balanced"),
)
```

```python
from vitrobert.integrations import VitroBERTFeaturizer

featurizer = VitroBERTFeaturizer()
X = featurizer.featurize(["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"])
```

## Datasets

Public pretraining and downstream preclinical DILI datasets are hosted at [`arslanmasood/VitroBERT-Datasets`](https://huggingface.co/datasets/arslanmasood/VitroBERT-Datasets):

```python
from datasets import load_dataset
ds = load_dataset("arslanmasood/VitroBERT-Datasets", "tggates_biochemistry_random")
```

## Benchmarks

<p align="center">
  <img src="assets/benchmarks.png" width="95%" alt="VitroBERT-Public Benchmarks"/>
</p>

### Open TG-GATEs Liver Biochemistry (Paper Table 4, 8 Endpoints)

| Model | Random AUPR | Random ROC-AUC | Random MCC | Similarity AUPR | Similarity ROC-AUC | Similarity MCC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| ChemBERTa-77M-MLM | 0.41 ± 0.017 | 0.42 ± 0.036 | 0.16 ± 0.021 | 0.37 ± 0.016 | 0.51 ± 0.024 | 0.26 ± 0.030 |
| ChemBERTa-77M-MTR | 0.48 ± 0.025 | 0.55 ± 0.013 | 0.24 ± 0.022 | 0.32 ± 0.028 | 0.47 ± 0.023 | 0.22 ± 0.018 |
| MoLFormer-XL-10pct | 0.46 ± 0.045 | 0.48 ± 0.029 | 0.23 ± 0.022 | **0.40 ± 0.105** | 0.53 ± 0.085 | 0.28 ± 0.085 |
| MolBERT | 0.48 ± 0.015 | 0.62 ± 0.025 | 0.30 ± 0.024 | 0.37 ± 0.027 | 0.48 ± 0.022 | 0.25 ± 0.033 |
| **VitroBERT-Public** | **0.62 ± 0.066** | **0.68 ± 0.031** | **0.37 ± 0.037** | **0.40 ± 0.037** | **0.55 ± 0.043** | **0.31 ± 0.027** |

### Public Toxicity Benchmarks (Frozen Embeddings + L2 Logistic Regression, 5-Fold Bemis–Murcko Scaffold CV)

Reproducible via [`scripts/benchmark_public_dili.py`](scripts/benchmark_public_dili.py) (results in [`benchmarks/public_dili_benchmarks.json`](benchmarks/public_dili_benchmarks.json)):

| Benchmark (N, Tasks) | Representation | AUPR | ROC-AUC | MCC |
| :--- | :--- | :---: | :---: | :---: |
| **MoleculeNet Tox21** (7,831, 12 tasks) | ECFP4 | 0.309 ± 0.060 | 0.720 ± 0.031 | 0.267 ± 0.021 |
| | MolBERT | 0.343 ± 0.041 | 0.773 ± 0.025 | 0.295 ± 0.025 |
| | **VitroBERT-Public** | **0.403 ± 0.037** | **0.801 ± 0.024** | **0.336 ± 0.027** |
| | **VitroBERT-Public + ECFP4** | **0.408 ± 0.037** | **0.802 ± 0.021** | **0.365 ± 0.032** |
| **MoleculeNet ClinTox** (`CT_TOX`, 1,478) | ECFP4 | 0.318 ± 0.085 | 0.739 ± 0.049 | 0.276 ± 0.090 |
| | MolBERT | 0.419 ± 0.085 | 0.828 ± 0.039 | 0.323 ± 0.084 |
| | **VitroBERT-Public** | 0.420 ± 0.099 | **0.853 ± 0.039** | 0.383 ± 0.112 |
| | **VitroBERT-Public + ECFP4** | **0.443 ± 0.118** | 0.824 ± 0.035 | **0.429 ± 0.085** |
| **DILIst Gold Standard** (1,111, 1 task) | ECFP4 | 0.715 ± 0.037 | 0.573 ± 0.047 | 0.110 ± 0.055 |
| | MolBERT | 0.747 ± 0.039 | 0.625 ± 0.031 | **0.182 ± 0.080** |
| | **VitroBERT-Public** | **0.751 ± 0.053** | **0.630 ± 0.030** | 0.180 ± 0.038 |
| **DrugMatrix Liver Biochem** (320, 5 tasks) | ECFP4 | 0.250 ± 0.107 | 0.556 ± 0.078 | 0.138 ± 0.114 |
| | MolBERT | 0.250 ± 0.096 | 0.604 ± 0.050 | 0.164 ± 0.193 |
| | **VitroBERT-Public** | 0.227 ± 0.122 | **0.612 ± 0.083** | 0.131 ± 0.194 |
| | **VitroBERT-Public + ECFP4** | **0.275 ± 0.130** | 0.583 ± 0.071 | **0.175 ± 0.184** |

## Repository Structure

```text
VitroBERT/
├── vitrobert/
│   ├── model.py                   # VitroBERT PyTorch / Hugging Face wrapper
│   ├── tokenizer.py               # 42-token Kekulized SMILES tokenizer
│   ├── cli.py                     # CLI embedding extractor
│   └── integrations/
│       ├── molfeat_featurizer.py  # molfeat / scikit-learn transformer
│       └── deepchem_featurizer.py # DeepChem MolecularFeaturizer
├── notebooks/
│   └── VitroBERT_Quickstart.ipynb # Colab quickstart notebook
├── scripts/
│   ├── convert_ckpt_to_hf.py      # Lightning .ckpt -> HF safetensors converter
│   ├── verify_parity.py           # Checkpoint conversion verification
│   └── benchmark_public_dili.py   # Public toxicity benchmark suite
├── benchmarks/
│   └── public_dili_benchmarks.json
├── legacy/                        # Notes on original pretraining archive
└── tests/
    └── test_vitrobert.py
```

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
  doi={10.1186/s13321-025-01048-7},
  url={https://doi.org/10.1186/s13321-025-01048-7}
}
```
