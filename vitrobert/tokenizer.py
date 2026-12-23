"""Standalone SMILES tokenizer matching VitroBERT / MolBERT pretraining exactly.

VitroBERT inherits the 42-token Kekulized SMILES vocabulary from MolBERT:
- Special tokens: [PAD] (0), [CLS] (1), [SEP] (2), [MASK] (3)
- Allowed elements (with two-character symbols mapped to single Unicode tokens):
  F, H, I, B, C, N, O, P, S, Br->β, Cl->χ, Si->π, Se->σ, se->Σ, @@->α
- SMILES grammar characters: 0-9, =, @, #, %, /, \\, (, ), +, -, ., [, ]
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from rdkit import Chem, RDLogger

logger = logging.getLogger(__name__)

# Exact multi-char -> single-char mapping from MolBERT/VitroBERT elements.txt
ENCODE_MAP: Dict[str, str] = {
    "Br": "β",
    "Cl": "χ",
    "Si": "π",
    "Se": "σ",
    "se": "Σ",
    "@@": "α",
}
DECODE_MAP: Dict[str, str] = {v: k for k, v in ENCODE_MAP.items()}

# Exact 42-token vocabulary (indices 0..41) matching SmilesIndexFeaturizer.bert_smiles_index_featurizer
VOCAB_LIST: List[str] = [
    "[PAD]",
    "[CLS]",
    "[SEP]",
    "[MASK]",
    "F",
    "H",
    "I",
    "B",
    "C",
    "N",
    "O",
    "P",
    "S",
    "β",
    "χ",
    "π",
    "σ",
    "Σ",
    "α",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "=",
    "@",
    "#",
    "%",
    "/",
    "\\",
    "(",
    ")",
    "+",
    "-",
    ".",
    "[",
    "]",
]

TOKEN_TO_ID: Dict[str, int] = {tok: idx for idx, tok in enumerate(VOCAB_LIST)}
ID_TO_TOKEN: Dict[int, str] = {idx: tok for idx, tok in enumerate(VOCAB_LIST)}

ALLOWED_ELEMENTS = frozenset(
    {"F", "H", "I", "B", "C", "N", "O", "P", "S", "Br", "Cl", "Si", "Se", "se", "@@"}
)

# Forbidden two-letter and single-letter periodic-table symbols (all other elements)
ALL_ELEMENTS = [
    "Ac", "Al", "Am", "Sb", "Ar", "As", "At", "Ba", "Bk", "Be", "Bi", "Bh", "B",
    "Br", "Cd", "Ca", "Cf", "C", "Ce", "Cs", "Cl", "Cr", "Co", "Cu", "Cm", "Ds",
    "Db", "Dy", "Es", "Er", "Eu", "Fm", "F", "Fr", "Gd", "Ga", "Ge", "Au", "Hf",
    "Hs", "He", "Ho", "H", "In", "I", "Ir", "Fe", "Kr", "La", "Lr", "Pb", "Li",
    "Lu", "Mg", "Mn", "Mt", "Md", "Hg", "Mo", "Nd", "Ne", "Np", "Ni", "Nb", "N",
    "No", "Uuo", "Os", "O", "Pd", "P", "Pt", "Pu", "Po", "K", "Pr", "Pm", "Pa",
    "Ra", "Rn", "Re", "Rh", "Rg", "Rb", "Ru", "Rf", "Sm", "Sc", "Sg", "Se", "Si",
    "Ag", "Na", "Sr", "S", "Ta", "Tc", "Te", "Tb", "Tl", "Th", "Tm", "Sn", "Ti",
    "W", "Uub", "Uuh", "Uup", "Uuq", "Uus", "Uut", "U", "V", "Xe", "Yb", "Y", "Zn",
    "Zr", "@@", "se",
]
FORBIDDEN_ELEMENTS = frozenset(ALL_ELEMENTS) - ALLOWED_ELEMENTS


def standardize_smiles(
    smiles: str,
    canonicalize: bool = True,
    largest_fragment_only: bool = False,
) -> Optional[str]:
    """Convert an arbitrary SMILES string to a sanitized, Kekulized SMILES string.

    Args:
        smiles: Input SMILES string (aromatic or Kekulized).
        canonicalize: Whether to canonicalize atom ordering before Kekulizing.
        largest_fragment_only: If True, keep only the largest organic fragment
            (useful for salt stripping on raw drug datasets).

    Returns:
        Kekulized SMILES string, or None if invalid or cannot be Kekulized.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        return None

    RDLogger.DisableLog("rdApp.*")
    try:
        mol = Chem.MolFromSmiles(smiles, sanitize=False)
        if mol is None:
            return None

        flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_CLEANUP
        err = Chem.SanitizeMol(mol, flags, catchErrors=True)
        if err != 0:
            # Fallback to standard sanitization
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None

        if largest_fragment_only and "." in Chem.MolToSmiles(mol):
            frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
            mol = max(frags, key=lambda m: m.GetNumAtoms())

        if canonicalize:
            mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))
            if mol is None:
                return None

        Chem.Kekulize(mol, clearAromaticFlags=True)
        return Chem.MolToSmiles(mol, kekuleSmiles=True, canonical=canonicalize)
    except Exception:
        return None
    finally:
        RDLogger.EnableLog("rdApp.*")


class VitroBERTTokenizer:
    """Exact tokenizer for VitroBERT / MolBERT SMILES inputs.

    Accepts either standard (aromatic) SMILES or pre-Kekulized SMILES.
    When `standardize=True` (default), aromatic SMILES are automatically
    sanitized and Kekulized with RDKit before tokenizing.
    """

    def __init__(
        self,
        max_length: int = 128,
        standardize: bool = True,
        canonicalize: bool = True,
        largest_fragment_only: bool = False,
        truncate: bool = False,
    ) -> None:
        if max_length > 128:
            raise ValueError(
                f"max_length={max_length} exceeds VitroBERT's 128-token pretraining upper bound "
                "(126 Kekulized SMILES tokens + [CLS] + [SEP])."
            )
        if truncate:
            raise ValueError(
                "SMILES truncation is disabled because slicing a SMILES string produces chemically "
                "invalid fragments; molecules >128 total tokens (>126 SMILES tokens) are rejected."
            )
        self.max_length = max_length
        self.standardize = standardize
        self.canonicalize = canonicalize
        self.largest_fragment_only = largest_fragment_only
        self.truncate = False

        self.vocab = dict(TOKEN_TO_ID)
        self.ids_to_tokens = dict(ID_TO_TOKEN)
        self.pad_token = "[PAD]"
        self.cls_token = "[CLS]"
        self.sep_token = "[SEP]"
        self.mask_token = "[MASK]"
        self.pad_token_id = TOKEN_TO_ID["[PAD]"]
        self.cls_token_id = TOKEN_TO_ID["[CLS]"]
        self.sep_token_id = TOKEN_TO_ID["[SEP]"]
        self.mask_token_id = TOKEN_TO_ID["[MASK]"]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def encode_multichar(smiles: str) -> str:
        out = smiles
        for sym, tok in ENCODE_MAP.items():
            out = out.replace(sym, tok)
        return out

    @staticmethod
    def decode_multichar(encoded: str) -> str:
        out = encoded
        for tok, sym in DECODE_MAP.items():
            out = out.replace(tok, sym)
        return out

    @staticmethod
    def is_legal(smiles: str) -> bool:
        for sym in FORBIDDEN_ELEMENTS:
            if sym in smiles:
                return False
        return True

    def tokenize_single(
        self,
        smiles: str,
        standardize: Optional[bool] = None,
        canonicalize: Optional[bool] = None,
        largest_fragment_only: Optional[bool] = None,
        truncate: Optional[bool] = None,
    ) -> Tuple[List[int], List[int], List[int], bool]:
        """Convert one SMILES string to `(input_ids, attention_mask, token_type_ids, is_valid)`."""
        do_std = self.standardize if standardize is None else standardize
        do_canon = self.canonicalize if canonicalize is None else canonicalize
        do_lfo = self.largest_fragment_only if largest_fragment_only is None else largest_fragment_only
        if truncate:
            raise ValueError(
                "SMILES truncation is disabled because slicing a SMILES string produces chemically "
                "invalid fragments; molecules >128 total tokens (>126 SMILES tokens) are rejected."
            )

        if not isinstance(smiles, str) or not smiles.strip():
            return self._invalid_sample()

        proc = smiles.strip()
        if do_std:
            proc = standardize_smiles(
                proc, canonicalize=do_canon, largest_fragment_only=do_lfo
            )
            if proc is None:
                return self._invalid_sample()

        if not self.is_legal(proc):
            return self._invalid_sample()

        encoded = self.encode_multichar(proc)
        chars = list(encoded)

        max_body = self.max_length - 2  # [CLS] + up to 126 SMILES tokens + [SEP] <= 128
        if len(chars) > max_body:
            return self._invalid_sample()

        tokens = [self.cls_token] + chars + [self.sep_token]
        try:
            input_ids = [self.vocab[t] for t in tokens]
        except KeyError:
            return self._invalid_sample()

        attention_mask = [1] * len(input_ids)
        token_type_ids = [0] * len(input_ids)

        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids += [self.pad_token_id] * pad_len
            attention_mask += [0] * pad_len
            token_type_ids += [0] * pad_len

        return input_ids, attention_mask, token_type_ids, True

    def _invalid_sample(self) -> Tuple[List[int], List[int], List[int], bool]:
        zeros = [0] * self.max_length
        return zeros, list(zeros), list(zeros), False

    def __call__(
        self,
        smiles: Sequence[str] | str,
        standardize: Optional[bool] = None,
        canonicalize: Optional[bool] = None,
        largest_fragment_only: Optional[bool] = None,
        truncate: Optional[bool] = None,
        trim_padding: bool = False,
        return_tensors: Optional[str] = "pt",
    ) -> Dict[str, object]:
        """Batch-tokenize SMILES strings into BERT input tensors plus a `valid` boolean mask."""
        if isinstance(smiles, str):
            smiles_list = [smiles]
        else:
            smiles_list = list(smiles)

        all_ids, all_mask, all_types, all_valid = [], [], [], []
        for smi in smiles_list:
            ids, mask, types, valid = self.tokenize_single(
                smi,
                standardize=standardize,
                canonicalize=canonicalize,
                largest_fragment_only=largest_fragment_only,
                truncate=truncate,
            )
            all_ids.append(ids)
            all_mask.append(mask)
            all_types.append(types)
            all_valid.append(valid)

        if trim_padding and any(all_valid):
            max_len = max(sum(m) for m in all_mask)
            max_len = max(max_len, 1)
            all_ids = [x[:max_len] for x in all_ids]
            all_mask = [x[:max_len] for x in all_mask]
            all_types = [x[:max_len] for x in all_types]

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(all_ids, dtype=torch.long),
                "attention_mask": torch.tensor(all_mask, dtype=torch.long),
                "token_type_ids": torch.tensor(all_types, dtype=torch.long),
                "valid": torch.tensor(all_valid, dtype=torch.bool),
            }
        return {
            "input_ids": all_ids,
            "attention_mask": all_mask,
            "token_type_ids": all_types,
            "valid": all_valid,
        }
