"""High-level modern PyTorch / Hugging Face interface for VitroBERT."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch import nn
from transformers import BertModel

from vitrobert.tokenizer import VitroBERTTokenizer

DEFAULT_HF_REPO = "arslanmasood/VitroBERT-Public"


class VitroBERT(nn.Module):
    """VitroBERT molecular encoder with 5-line embedding extraction.

    Example:
        >>> from vitrobert import VitroBERT
        >>> model = VitroBERT.from_pretrained("arslanmasood/VitroBERT-Public")
        >>> emb = model.embed(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"])
        >>> emb.shape
        (2, 768)
    """

    def __init__(
        self,
        encoder: BertModel,
        tokenizer: Optional[VitroBERTTokenizer] = None,
        invitro_head: Optional[nn.Module] = None,
        physchem_head: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer or VitroBERTTokenizer(max_length=128)
        self.invitro_head = invitro_head
        self.physchem_head = physchem_head

    @property
    def embedding_dim(self) -> int:
        return int(self.encoder.config.hidden_size)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, os.PathLike] = DEFAULT_HF_REPO,
        device: Optional[Union[str, torch.device]] = None,
        load_heads: bool = False,
        standardize: bool = True,
        largest_fragment_only: bool = False,
        truncate: bool = False,
        **hf_kwargs,
    ) -> "VitroBERT":
        """Load a VitroBERT Hugging Face checkpoint (local folder or HF Hub repo ID).

        Args:
            pretrained_model_name_or_path: Local directory or Hugging Face Hub model ID.
            device: Target device (e.g. ``"cuda"``, ``"cpu"``). Auto-detects CUDA if None.
            load_heads: If True, also load the optional pretrained ChEMBL20 *in vitro*
                (1,243-task) and physicochemical (200-task) prediction heads when present.
            standardize: Automatically RDKit-canonicalize & Kekulize SMILES strings.
            largest_fragment_only: Strip salts by retaining the largest fragment.
            truncate: Must remain False (truncating SMILES is disallowed).
            **hf_kwargs: Additional arguments passed to ``BertModel.from_pretrained``.
        """
        encoder = BertModel.from_pretrained(pretrained_model_name_or_path, **hf_kwargs)
        tokenizer = VitroBERTTokenizer(
            max_length=128,
            standardize=standardize,
            largest_fragment_only=largest_fragment_only,
            truncate=truncate,
        )

        invitro_head = None
        physchem_head = None
        if load_heads:
            invitro_head, physchem_head = cls._load_optional_heads(
                pretrained_model_name_or_path, **hf_kwargs
            )

        model = cls(
            encoder=encoder,
            tokenizer=tokenizer,
            invitro_head=invitro_head,
            physchem_head=physchem_head,
        )
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.eval()
        return model

    @staticmethod
    def _load_optional_heads(
        pretrained_model_name_or_path: Union[str, os.PathLike], **hf_kwargs
    ) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        from safetensors.torch import load_file

        path = Path(pretrained_model_name_or_path)
        heads_file = path / "vitrobert_heads.safetensors"
        if not heads_file.exists():
            try:
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(
                    repo_id=str(pretrained_model_name_or_path),
                    filename="vitrobert_heads.safetensors",
                    **{k: v for k, v in hf_kwargs.items() if k in {"revision", "token", "cache_dir"}},
                )
                heads_file = Path(downloaded)
            except Exception:
                return None, None

        sd = load_file(str(heads_file))
        invitro_head = None
        physchem_head = None

        if "invitro_clf.1.weight" in sd:
            hidden_dim, in_dim = sd["invitro_clf.1.weight"].shape
            out_dim = sd["invitro_clf.3.weight"].shape[0]
            invitro_head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, out_dim),
            )
            invitro_head.load_state_dict(
                {
                    "1.weight": sd["invitro_clf.1.weight"],
                    "1.bias": sd["invitro_clf.1.bias"],
                    "3.weight": sd["invitro_clf.3.weight"],
                    "3.bias": sd["invitro_clf.3.bias"],
                }
            )

        if "physchem_clf.1.weight" in sd:
            hidden_dim, in_dim = sd["physchem_clf.1.weight"].shape
            out_dim = sd["physchem_clf.3.weight"].shape[0]
            physchem_head = nn.Sequential(
                nn.Dropout(0.1),
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, out_dim),
            )
            physchem_head.load_state_dict(
                {
                    "1.weight": sd["physchem_clf.1.weight"],
                    "1.bias": sd["physchem_clf.1.bias"],
                    "3.weight": sd["physchem_clf.3.weight"],
                    "3.bias": sd["physchem_clf.3.bias"],
                }
            )

        return invitro_head, physchem_head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
        pooling: str = "pooler",
    ) -> torch.Tensor:
        """Compute 768-dimensional molecular embeddings.

        Args:
            pooling: ``"pooler"`` (default, exact paper representation: BertPooler output)
                or ``"cls"`` (raw `[CLS]` hidden state) or ``"mean"`` (masked mean pooling).
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        if pooling == "pooler":
            return outputs.pooler_output
        if pooling == "cls":
            return outputs.last_hidden_state[:, 0, :]
        if pooling == "mean":
            if attention_mask is None:
                return outputs.last_hidden_state.mean(dim=1)
            mask = attention_mask.unsqueeze(-1).type_as(outputs.last_hidden_state)
            return (outputs.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        raise ValueError(f"Unknown pooling mode: {pooling!r}. Choose 'pooler', 'cls', or 'mean'.")

    @torch.inference_mode()
    def embed(
        self,
        smiles: Union[str, Sequence[str]],
        batch_size: int = 64,
        pooling: str = "pooler",
        standardize: Optional[bool] = None,
        canonicalize: Optional[bool] = None,
        largest_fragment_only: Optional[bool] = None,
        truncate: Optional[bool] = None,
        return_valid_mask: bool = False,
        show_progress: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Extract 768-D VitroBERT molecular embeddings for one or more SMILES strings.

        Invalid or unsupported SMILES (e.g., metals or sequences >128 total tokens /
        >126 Kekulized SMILES tokens) are strictly rejected and receive an all-zero
        vector and `False` in the validity mask, matching the original paper behavior.
        """
        single = isinstance(smiles, str)
        smiles_list = [smiles] if single else list(smiles)
        if len(smiles_list) == 0:
            empty = np.zeros((0, self.embedding_dim), dtype=np.float32)
            return (empty, np.zeros((0,), dtype=bool)) if return_valid_mask else empty

        device = next(self.encoder.parameters()).device
        self.eval()

        emb_chunks = []
        valid_chunks = []

        iterator = range(0, len(smiles_list), batch_size)
        if show_progress:
            try:
                from tqdm.auto import tqdm

                iterator = tqdm(iterator, desc="VitroBERT embedding")
            except ImportError:
                pass

        for start in iterator:
            chunk = smiles_list[start : start + batch_size]
            batch = self.tokenizer(
                chunk,
                standardize=standardize,
                canonicalize=canonicalize,
                largest_fragment_only=largest_fragment_only,
                truncate=truncate,
                return_tensors="pt",
            )
            valid = batch["valid"]
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)

            emb = self.forward(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                pooling=pooling,
            )
            # Zero out invalid entries to match ToxBERT.test_step exactly
            valid_f = valid.to(device=device, dtype=emb.dtype).unsqueeze(-1)
            emb = emb * valid_f

            emb_chunks.append(emb.cpu().numpy())
            valid_chunks.append(valid.numpy())

        embeddings = np.concatenate(emb_chunks, axis=0)
        valid_mask = np.concatenate(valid_chunks, axis=0)

        if single:
            embeddings = embeddings[0]
            valid_mask = valid_mask[0]

        if return_valid_mask:
            return embeddings, valid_mask
        return embeddings

    @torch.inference_mode()
    def predict_invitro(
        self,
        smiles: Union[str, Sequence[str]],
        batch_size: int = 64,
        return_probabilities: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Predict 1,243 ChEMBL20 in vitro assay activities (requires `load_heads=True`)."""
        if self.invitro_head is None:
            raise RuntimeError("In vitro head not loaded. Reload with VitroBERT.from_pretrained(..., load_heads=True).")
        emb, valid = self.embed(smiles, batch_size=batch_size, return_valid_mask=True)
        single = emb.ndim == 1
        if single:
            emb = emb[None, :]
        device = next(self.invitro_head.parameters()).device
        t = torch.from_numpy(emb).to(device)
        logits = self.invitro_head(t)
        out = torch.sigmoid(logits) if return_probabilities else logits
        arr = out.cpu().numpy()
        return (arr[0], valid) if single else (arr, valid)
