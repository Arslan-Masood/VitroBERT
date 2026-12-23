# Upstream Ecosystem Integration & Leaderboard Submission Guides

This document provides ready-to-submit Pull Request templates and leaderboard submission instructions to embed **VitroBERT-Public** across the cheminformatics ecosystem.

---

## 1. Datamol `molfeat` Integration (PR Template)

**Target Repository:** `https://github.com/datamol-io/molfeat`

`molfeat` already supports Hugging Face pretrained transformers via `PretrainedHFTransformer` (`molfeat/trans/pretrained/hf_transformers.py`) and registers models in `molfeat/store/modelstore.py` (or `modelstore.json`).

Because `Arslan-Masood/VitroBERT-Public` is exported as a standard Hugging Face `BertModel` + `PreTrainedTokenizerFast` (no `trust_remote_code=True`), integrating it into `molfeat` requires only registering a Kekulizing preprocessing callback + model store entry — OR using the included `vitrobert.integrations.VitroBERTTransformer`.

### Suggested PR Title
`feat: add VitroBERT-Public pretrained biologically-informed molecular transformer`

### Suggested PR Description
> Adds support for **VitroBERT-Public** (`Arslan-Masood/VitroBERT-Public`), a BERT molecular encoder pretrained jointly on SMILES masking, 200 RDKit physicochemical properties, and 1,243 ChEMBL20 *in vitro* biological assays (~445k molecules).
>
> - **Paper:** Masood et al., *Journal of Cheminformatics* (2025) 17:119 — https://doi.org/10.1186/s13321-025-01048-7
> - **Hugging Face Hub:** https://huggingface.co/Arslan-Masood/VitroBERT-Public
> - **Code:** https://github.com/Arslan-Masood/VitroBERT
> - **Key benefit:** Incorporates biological *in vitro* supervision into molecular embeddings, improving preclinical DILI and toxicity prediction over unsupervised chemical language models (MolBERT, ChemBERTa, MoLFormer).
> - **Implementation:** Pure PyTorch `transformers.BertModel` (`safetensors`), 768-D embeddings (`pooler_output`), RDKit Kekulization preprocessing.

---

## 2. DeepChem Integration (PR Template)

**Target Repository:** `https://github.com/deepchem/deepchem`

Drop `vitrobert/integrations/deepchem_featurizer.py` into `deepchem/feat/molecule_featurizers/vitrobert_featurizer.py` (or submit as a Hugging Face featurizer preset).

### Suggested PR Title
`Add VitroBERTFeaturizer for biologically informed molecular embeddings`

### Suggested PR Description
> Adds `VitroBERTFeaturizer`, a `MolecularFeaturizer` wrapping the Hugging Face release of **VitroBERT-Public** (*Journal of Cheminformatics*, 2025; https://doi.org/10.1186/s13321-025-01048-7).
>
> - Outputs 768-D embeddings pretrained on 445k ChEMBL20 compounds across 1,243 *in vitro* biological assays + MLM + 200 physicochemical descriptors.
> - Works natively with `deepchem.data.CSVLoader` and MoleculeNet toxicity benchmarks (`ClinTox`, `Tox21`, `SIDER`).

---

## 3. Therapeutics Data Commons (TDC) & Polaris Leaderboards

### Therapeutics Data Commons (`DILI` & `Tox` Benchmarks)
- **Leaderboard:** https://tdcommons.ai/benchmark/admet_group/overview/
- **How to submit:**
  1. Run the official `tdc.benchmark_group.admet_group` 5-seed scaffold split for `DILI`, `ClinTox`, `hERG`, `AMES`, and `CYP*` tasks using `VitroBERT-Public` (and `VitroBERT-Public + ECFP4`).
  2. Submit results via the TDC Leaderboard Google Form linked on the ADMET Group page, including the paper DOI (`10.1186/s13321-025-01048-7`), GitHub URL (`https://github.com/Arslan-Masood/VitroBERT`), and Hugging Face URL (`https://huggingface.co/Arslan-Masood/VitroBERT-Public`).

### Polaris Hub (Valence Labs)
- **Platform:** https://polarishub.io/
- **How to submit:**
  1. `pip install polaris-lib` and `polaris login`
  2. Evaluate `VitroBERTTransformer` on Polaris ADMET / Toxicity benchmarks (e.g., `tdcommons/dili`, `tdcommons/clintox`, `polaris/adme-fang-v1`).
  3. Upload results with `benchmark.upload_results(...)` tagging `VitroBERT-Public` and linking the *Journal of Cheminformatics* DOI.

---

## 4. Syncing Back to `aidd-msca/Vitro-BERT`

Once `Arslan-Masood/VitroBERT` and `Arslan-Masood/VitroBERT-Public` (Hugging Face) are live:
1. Open a PR on `https://github.com/aidd-msca/Vitro-BERT` (the URL printed in the published PDF) to:
   - Fix the broken `git clone https://github.com/aidd-msca/VitroBERT.git` line in its `README.md`.
   - Update the BibTeX from `under review` to the published *Journal of Cheminformatics* (2025) 17:119 citation.
   - Add a prominent banner pointing users to the modern Python 3.9+ / Hugging Face release (`Arslan-Masood/VitroBERT-Public` and `pip install git+https://github.com/Arslan-Masood/VitroBERT.git`).
   - Remove the hardcoded Weights & Biases API key in `scripts/BERT_invitro_ADME_pretraining.sh`.
