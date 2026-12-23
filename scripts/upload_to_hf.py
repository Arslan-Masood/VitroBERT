#!/usr/bin/env python3
"""Upload the converted VitroBERT-Public Hugging Face model directory to Hugging Face Hub.

Prerequisites:
    1. Authenticate once with a Hugging Face Write token:
       huggingface-cli login   # or export HF_TOKEN=hf_...
    2. Run:
       python scripts/upload_to_hf.py --model-dir /scratch/work/masooda1/VitroBERT_hf_model --repo-id Arslan-Masood/VitroBERT-Public
"""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload VitroBERT-Public to Hugging Face Hub.")
    parser.add_argument("--model-dir", required=True, type=Path, help="Local HF model directory.")
    parser.add_argument(
        "--repo-id",
        default="Arslan-Masood/VitroBERT-Public",
        help="Target Hugging Face Hub repo ID.",
    )
    parser.add_argument("--private", action="store_true", help="Create private repo instead of public.")
    args = parser.parse_args()

    api = HfApi()
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name', who.get('id'))}")

    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True, private=args.private)
    url = api.upload_folder(
        folder_path=str(args.model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload VitroBERT-Public (Journal of Cheminformatics 2025, 17:119)",
    )
    print(f"Uploaded successfully: {url}")


if __name__ == "__main__":
    main()
