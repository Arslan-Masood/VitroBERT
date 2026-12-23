# VitroBERT-Public Community Launch & Visibility Kit

Use these ready-to-post announcements once `Arslan-Masood/VitroBERT` (GitHub) and `Arslan-Masood/VitroBERT-Public` (Hugging Face) are live.

---

## 1. LinkedIn Post

**Headline / Hook:**
We just released **VitroBERT-Public** on Hugging Face — a biologically informed molecular BERT encoder pretrained on 445k ChEMBL *in vitro* assays, now usable in 3 lines of Python!

**Body:**
Most chemical language models (MolBERT, ChemBERTa, MoLFormer) learn molecular structure purely from SMILES strings — without knowing how molecules interact with biological systems.

In our *Journal of Cheminformatics* paper (**VitroBERT** — Aalto University & Johnson & Johnson, funded by EU AIDD-MSCA), we extended molecular BERT pretraining with **1,243 *in vitro* biological assay endpoints** alongside SMILES masking and 200 physicochemical properties.

Today we are releasing the **modern PyTorch 2.x / Hugging Face `safetensors` checkpoint** (`Arslan-Masood/VitroBERT-Public`) with a clean pip-installable package, Google Colab quickstart, and `molfeat` / `DeepChem` integrations — no legacy environments required!

Highlights on public toxicity benchmarks (5-fold Bemis–Murcko scaffold CV, frozen embeddings + simple linear probe, zero fine-tuning):
- **Open TG-GATEs Liver Biochemistry (paper Table 4):** +23% AUPR over MolBERT on random split (0.62 vs. 0.48), outperforming ChemBERTa-77M and MoLFormer-XL
- **MoleculeNet Tox21 (12 assays, 7,831 compounds):** **0.403 AUPR / 0.801 ROC-AUC** (+17.5% AUPR over MolBERT, +30% over ECFP4)
- **MoleculeNet ClinTox:** **0.853 ROC-AUC / 0.383 MCC** (+18.6% MCC over MolBERT; 0.429 MCC when combined with ECFP4)
- Includes the optional **1,243-task ChEMBL20 *in vitro* assay prediction head**!

Try it in 3 lines:
```python
from vitrobert import VitroBERT
model = VitroBERT.from_pretrained("Arslan-Masood/VitroBERT-Public")
emb = model.embed(["CC(=O)Nc1ccc(O)cc1", "CC(=O)Oc1ccccc1C(=O)O"])
```

- Hugging Face Model: https://huggingface.co/Arslan-Masood/VitroBERT-Public
- GitHub & Colab: https://github.com/Arslan-Masood/VitroBERT
- Open-Access Paper: https://doi.org/10.1186/s13321-025-01048-7

Huge thanks to co-authors Anamya Ajjolli Nagaraja, Katia Belaid, Natalie Mesens, Hugo Ceulemans, Samuel Kaski, Dorota Herman, and Markus Heinonen!

#Cheminformatics #DrugDiscovery #AI4Science #Toxicology #DILI #HuggingFace #OpenScience #MachineLearning

---

## 2. X / Twitter & Bluesky Thread

**Post 1:**
We just released **VitroBERT-Public** on Hugging Face (pure PyTorch 2.x / `safetensors`, 3-line inference)!

Instead of pretraining only on SMILES, VitroBERT jointly pretrains BERT on SMILES + 200 physchem props + **1,243 ChEMBL *in vitro* bioassays** (445k compounds).

HF: https://huggingface.co/Arslan-Masood/VitroBERT-Public
Code: https://github.com/Arslan-Masood/VitroBERT

**Post 2:**
Under strict 5-fold Bemis–Murcko scaffold CV with just a frozen linear probe (no fine-tuning), adding *in vitro* pretraining gives strong gains across public toxicity benchmarks over MolBERT & ECFP4:
- Tox21 (12 assays): 0.403 AUPR (+17.5% vs MolBERT) / 0.801 ROC-AUC
- ClinTox: 0.853 ROC-AUC / 0.383 MCC (+18.6% vs MolBERT)
- TG-GATEs Liver Biochem: 0.62 AUPR (+23% vs MolBERT)

**Post 3:**
You can also load the optional 1,243-task ChEMBL *in vitro* head directly, or drop VitroBERT into `scikit-learn` / `molfeat` / `DeepChem` pipelines + Google Colab notebook in the repo.

Paper (*Journal of Cheminformatics*, 2025): https://doi.org/10.1186/s13321-025-01048-7

---

## 3. Reddit (`r/cheminformatics`, `r/MachineLearning`, `r/bioinformatics`)

**Title:**
[R] Released VitroBERT-Public on Hugging Face: Biologically-informed molecular BERT pretrained on 445k ChEMBL in vitro assays (3-line inference, Tox21/ClinTox/DILI benchmarks)

**Body:**
Hi everyone — following up on our *Journal of Cheminformatics* (2025) paper (*VitroBert: modeling DILI by pretraining BERT on in vitro data*), we realized our original pretraining repo was stuck on Python 3.7 / legacy PyTorch Lightning and didn't host downloadable model weights.

We just fixed that and released a clean modern PyTorch 2.x / Hugging Face `transformers` version of **VitroBERT-Public** (verified to `3.6e-7` MAE against the paper's embeddings):
- **Hugging Face:** https://huggingface.co/Arslan-Masood/VitroBERT-Public
- **GitHub + Colab Quickstart:** https://github.com/Arslan-Masood/VitroBERT
- **Paper (Open Access):** https://doi.org/10.1186/s13321-025-01048-7

We also benchmarked the frozen 768-D embeddings (simple L2 LogisticRegression, 5-fold Bemis–Murcko scaffold CV) on standard MoleculeNet / DILI benchmarks:
- **Tox21 (12 assays):** VitroBERT-Public `0.403 AUPR / 0.801 ROC-AUC` vs MolBERT `0.343 / 0.773` vs ECFP4 `0.309 / 0.720`
- **ClinTox (`CT_TOX`):** VitroBERT-Public `0.853 ROC-AUC / 0.383 MCC` vs MolBERT `0.828 / 0.323` vs ECFP4 `0.739 / 0.276` (`0.429 MCC` for VitroBERT+ECFP4)
- **TG-GATEs Liver Biochem (paper Table 4):** `0.62 AUPR` vs MolBERT `0.48` vs ChemBERTa-77M-MTR `0.48` vs MoLFormer-XL `0.46`

Includes `molfeat` / `DeepChem` wrappers and the optional 1,243-task ChEMBL20 *in vitro* prediction head. Feedback and benchmark PRs welcome!

---

## 4. Indexing & Discoverability Checklist (15 Minutes Total)

1. **Hugging Face Papers:** Once `Arslan-Masood/VitroBERT-Public` is uploaded, link DOI `10.1186/s13321-025-01048-7` in the model card (already included!) and check `huggingface.co/papers`.
2. **GitHub Topics & Description on `Arslan-Masood/VitroBERT`:**
   - Description: `VitroBERT: Biologically informed molecular BERT embeddings pretrained on large-scale in vitro assays for DILI and toxicity modeling (Journal of Cheminformatics, 2025)`
   - Topics: `dili`, `hepatotoxicity`, `toxicity-prediction`, `cheminformatics`, `molecular-representation`, `bert`, `huggingface`, `drug-discovery`, `smiles`, `admet`
3. **Sync `aidd-msca/Vitro-BERT`:** Update the README of the consortium repo printed in the PDF to fix the broken `git clone` URL, update the `under review` BibTeX, remove the leaked W&B key, and link to `Arslan-Masood/VitroBERT` + Hugging Face.
4. **Academic Profiles:** Verify the published article (DOI `10.1186/s13321-025-01048-7`) is linked cleanly on **Google Scholar**, **ORCID**, **ResearchGate**, and **Aalto Research Portal** with direct links to GitHub + Hugging Face.
5. **TDC / Polaris / Upstream PRs:** Follow `docs/UPSTREAM_PR_GUIDES.md` to submit to TDC ADMET/DILI leaderboard, Polaris, `molfeat`, and `DeepChem`.
