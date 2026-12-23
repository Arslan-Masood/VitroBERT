# Legacy Pretraining & Paper Reproduction Pipeline

The original PyTorch Lightning pretraining codebase (Python 3.7.3 + RDKit 2019 + MolBERT) used to train **VitroBERT-Public** on ChEMBL20 (445k molecules, 1,243 *in vitro* assays) is archived at:

- Original AIDD consortium repository: https://github.com/aidd-msca/Vitro-BERT
- Pretraining & downstream datasets (Figshare): https://doi.org/10.6084/m9.figshare.28692518
- Published article (*Journal of Cheminformatics*, 2025): https://doi.org/10.1186/s13321-025-01048-7

For **modern inference, fine-tuning, and embedding extraction (Python 3.9–3.12, PyTorch 2.x, Hugging Face `transformers`)**, use the main `vitrobert` package in the root of this repository instead of the legacy Python 3.7 environment.

To reproduce the Hugging Face model weights from the original PyTorch Lightning checkpoint (`epoch=9-step=0.ckpt`), run:

```bash
python scripts/convert_ckpt_to_hf.py \
    --ckpt /path/to/epoch=9-step=0.ckpt \
    --output-dir ./VitroBERT_hf_model
```
