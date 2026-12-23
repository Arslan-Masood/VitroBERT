#!/usr/bin/env python3
"""Package public VitroBERT pretraining & downstream DILI datasets as clean Parquet files and upload to HF Datasets."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi


def save_parquet(csv_path: Path, out_parquet: Path) -> int:
    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(csv_path)
    df.to_parquet(out_parquet, index=False)
    return len(df)


def main() -> None:
    ds_root = Path("/scratch/work/masooda1/VitroBERT_hf_dataset")
    data_root = ds_root / "data"
    src_down = Path("/scratch/work/masooda1/ToxBERT/data/downstream_data")
    src_pre = Path("/scratch/work/masooda1/ToxBERT/data/pretraining_data")

    splits = {
        "tggates_biochemistry_random": ("TG_train_Split_RandomPick.csv", "TG_test_Split_RandomPick.csv"),
        "tggates_biochemistry_similarity": ("TG_train_Split_Structure.csv", "TG_test_Split_Structure.csv"),
        "tggates_biochemistry_atc": ("TG_train_Split_ATC.csv", "TG_test_Split_ATC.csv"),
        "tggates_biochemistry_time": ("TG_train_Split_Time.csv", "TG_test_Split_Time.csv"),
    }
    for cfg, (tr_name, te_name) in splits.items():
        n_tr = save_parquet(src_down / tr_name, data_root / cfg / "train.parquet")
        n_te = save_parquet(src_down / te_name, data_root / cfg / "test.parquet")
        print(f"Packaged {cfg}: train={n_tr}, test={n_te}")

    n_hi = save_parquet(src_down / "histopathology_binary_data.csv", data_root / "tggates_histopathology" / "train.parquet")
    print(f"Packaged tggates_histopathology: train={n_hi}")

    n_dm = save_parquet(src_down / "DrugMatrix_binary_labels.csv", data_root / "drugmatrix_biochemistry" / "train.parquet")
    print(f"Packaged drugmatrix_biochemistry: train={n_dm}")

    pre_dst = data_root / "chembl20_invitro_pretraining" / "train.parquet"
    pre_dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_pre / "chembl20_selected_assays_with_normalzied_smiles.parquet", pre_dst)
    print(f"Copied chembl20_invitro_pretraining: {pre_dst.stat().st_size / 1e6:.1f} MB")

    # Upload dataset repo to Hugging Face Hub
    api = HfApi()
    repo_id = "arslanmasood/VitroBERT-Datasets"
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
    url = api.upload_folder(
        folder_path=str(ds_root),
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Upload VitroBERT public pretraining & downstream DILI datasets (Parquet)",
    )
    print(f"Uploaded dataset repo successfully: {url}")


if __name__ == "__main__":
    main()
