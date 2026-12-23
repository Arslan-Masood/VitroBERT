#!/usr/bin/env python3
"""Convert legacy PyTorch Lightning VitroBERT / MolBERT .ckpt to a standard Hugging Face BertModel.

Key architectural detail:
MolBERT / VitroBERT uses non-learned sinusoidal positional embeddings
(Transformer-XL style: cat([sin(pos * inv_freq), cos(pos * inv_freq)], dim=-1)).
Because this table is purely deterministic for positions 0..511, we materialize
the exact (512, 768) sinusoidal matrix into `embeddings.position_embeddings.weight`
so the exported model is 100% compatible with standard `transformers.AutoModel`
and `BertModel` without requiring `trust_remote_code=True`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Regex, Tokenizer, normalizers, pre_tokenizers, processors
from tokenizers.models import WordLevel
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from vitrobert.tokenizer import ENCODE_MAP, TOKEN_TO_ID, VOCAB_LIST


def build_sinusoidal_position_table(inv_freq: torch.Tensor, max_position_embeddings: int = 512) -> torch.Tensor:
    """Reproduce MolBERT's SuperPositionalEmbedding(pos_seq) table exactly."""
    pos_seq = torch.arange(max_position_embeddings, dtype=inv_freq.dtype)
    sinusoid_inp = torch.outer(pos_seq, inv_freq)
    return torch.cat([sinusoid_inp.sin(), sinusoid_inp.cos()], dim=-1)


def build_hf_fast_tokenizer(output_dir: Path, max_length: int = 128) -> None:
    """Export a standard Hugging Face `tokenizer.json` + `vocab.txt` for AutoTokenizer."""
    # vocab.txt (one token per line, exact IDs 0..41)
    (output_dir / "vocab.txt").write_text("\n".join(VOCAB_LIST) + "\n", encoding="utf-8")

    # Fast WordLevel tokenizer with multi-char normalizer + single-character regex split
    tok = Tokenizer(WordLevel(vocab=dict(TOKEN_TO_ID), unk_token="[PAD]"))
    tok.normalizer = normalizers.Sequence(
        [normalizers.Replace(sym, char) for sym, char in ENCODE_MAP.items()]
    )
    tok.pre_tokenizer = pre_tokenizers.Split(pattern=Regex("."), behavior="isolated")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]",
        pair="[CLS] $A [SEP] $B:1 [SEP]:1",
        special_tokens=[("[CLS]", TOKEN_TO_ID["[CLS]"]), ("[SEP]", TOKEN_TO_ID["[SEP]"])],
    )
    tok.enable_padding(pad_id=TOKEN_TO_ID["[PAD]"], pad_token="[PAD]", length=max_length)
    tok.enable_truncation(max_length=max_length)

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        unk_token="[PAD]",
        model_max_length=max_length,
    )
    fast_tok.save_pretrained(str(output_dir))


def convert_checkpoint(ckpt_path: Path, output_dir: Path, max_position_embeddings: int = 512) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    raw_sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    # Detect prefix: VitroBERT checkpoints use "encoder.", raw MolBERT uses "model.bert."
    if any(k.startswith("encoder.") for k in raw_sd):
        enc_prefix = "encoder."
    elif any(k.startswith("model.bert.") for k in raw_sd):
        enc_prefix = "model.bert."
    else:
        raise ValueError(f"Unrecognized checkpoint prefix. Sample keys: {list(raw_sd.keys())[:10]}")

    hf_sd = {}
    inv_freq = None
    for k, v in raw_sd.items():
        if not k.startswith(enc_prefix):
            continue
        sub_k = k[len(enc_prefix) :]
        if sub_k == "embeddings.position_embeddings.inv_freq":
            inv_freq = v.float()
            continue
        # Handle older transformers LayerNorm gamma/beta naming if ever present
        sub_k = sub_k.replace(".gamma", ".weight").replace(".beta", ".bias")
        hf_sd[sub_k] = v.float().contiguous()

    if inv_freq is None:
        # Fallback to exact standard sinusoidal formula used in SuperPositionalEmbedding
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0.0, 768.0, 2.0) / 768.0))

    hf_sd["embeddings.position_embeddings.weight"] = build_sinusoidal_position_table(
        inv_freq, max_position_embeddings=max_position_embeddings
    )

    vocab_size, hidden_size = hf_sd["embeddings.word_embeddings.weight"].shape
    num_layers = len({k.split(".")[2] for k in hf_sd if k.startswith("encoder.layer.")})
    intermediate_size = hf_sd["encoder.layer.0.intermediate.dense.weight"].shape[0]

    config = BertConfig(
        vocab_size=int(vocab_size),
        hidden_size=int(hidden_size),
        num_hidden_layers=int(num_layers),
        num_attention_heads=12,
        intermediate_size=int(intermediate_size),
        hidden_act="gelu",
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=max_position_embeddings,
        type_vocab_size=2,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        pad_token_id=0,
    )

    model = BertModel(config)
    missing, unexpected = model.load_state_dict(hf_sd, strict=True)
    assert not missing and not unexpected, f"Mismatch! missing={missing}, unexpected={unexpected}"

    model.save_pretrained(str(output_dir), safe_serialization=True)
    build_hf_fast_tokenizer(output_dir, max_length=128)

    # Optionally save the pretrained in vitro (1243-task) & physchem (200-task) heads
    head_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("invitro_task.invitro_head."):
            head_sd[k[len("invitro_task.invitro_head.") :]] = v.float().contiguous()
        elif k.startswith("Physchem_task.physchem_head."):
            head_sd[k[len("Physchem_task.physchem_head.") :]] = v.float().contiguous()
    if head_sd:
        save_file(head_sd, str(output_dir / "vitrobert_heads.safetensors"))
        print(f"Saved optional pretraining heads ({len(head_sd)} tensors) -> vitrobert_heads.safetensors")

    meta = {
        "source_checkpoint": ckpt_path.name,
        "vocab_size": int(vocab_size),
        "hidden_size": int(hidden_size),
        "num_hidden_layers": int(num_layers),
        "positional_embedding_type": "sinusoidal_materialized",
        "paper_doi": "10.1186/s13321-025-01048-7",
    }
    (output_dir / "vitrobert_metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"Successfully exported Hugging Face BertModel to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert VitroBERT/MolBERT Lightning .ckpt to HF format.")
    parser.add_argument("--ckpt", required=True, type=Path, help="Path to Lightning .ckpt file.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Target Hugging Face output directory.")
    args = parser.parse_args()
    convert_checkpoint(args.ckpt, args.output_dir)


if __name__ == "__main__":
    main()
