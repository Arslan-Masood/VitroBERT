"""Command-line interface for extracting VitroBERT molecular embeddings."""

from __future__ import annotations

import argparse
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Extract 768-D VitroBERT molecular embeddings from a CSV file of SMILES."
    )
    parser.add_argument("--input", "-i", required=True, help="Input CSV containing a SMILES column.")
    parser.add_argument("--output", "-o", required=True, help="Output CSV or .npy file.")
    parser.add_argument("--smiles-col", default="SMILES", help="Name of SMILES column (default: SMILES).")
    parser.add_argument(
        "--model",
        default="Arslan-Masood/VitroBERT-Public",
        help="Hugging Face model ID or local path (default: Arslan-Masood/VitroBERT-Public).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64).")
    parser.add_argument("--device", default=None, help="Device: cuda or cpu (default: auto).")
    parser.add_argument(
        "--largest-fragment",
        action="store_true",
        help="Strip salts by keeping only the largest fragment.",
    )
    parser.add_argument(
        "--no-standardize",
        action="store_true",
        help="Skip RDKit Kekulization (only if SMILES are already Kekulized).",
    )
    args = parser.parse_args(argv)

    import numpy as np
    import pandas as pd
    from vitrobert import VitroBERT

    df = pd.read_csv(args.input)
    if args.smiles_col not in df.columns:
        print(f"Error: column {args.smiles_col!r} not found in {args.input}. Available: {list(df.columns)}", file=sys.stderr)
        return 1

    model = VitroBERT.from_pretrained(
        args.model,
        device=args.device,
        standardize=not args.no_standardize,
        largest_fragment_only=args.largest_fragment,
    )
    emb, valid = model.embed(
        df[args.smiles_col].astype(str).tolist(),
        batch_size=args.batch_size,
        return_valid_mask=True,
        show_progress=True,
    )

    if args.output.endswith(".npy"):
        np.save(args.output, emb)
    else:
        out_df = pd.DataFrame(emb, columns=[f"vitrobert_{i}" for i in range(emb.shape[1])])
        out_df.insert(0, "valid", valid)
        out_df.insert(0, args.smiles_col, df[args.smiles_col].values)
        out_df.to_csv(args.output, index=False)

    print(f"Saved embeddings for {int(valid.sum())}/{len(valid)} valid SMILES to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
