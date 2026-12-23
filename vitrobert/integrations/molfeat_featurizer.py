"""molfeat-compatible molecular featurizer for VitroBERT.

Usage (works standalone or alongside `molfeat` / scikit-learn pipelines):
    >>> from vitrobert.integrations import VitroBERTTransformer
    >>> feat = VitroBERTTransformer()
    >>> X = feat(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"])
    >>> X.shape
    (2, 768)
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np

try:
    from molfeat.trans.base import MoleculeTransformer as _BaseTransformer
except ImportError:
    from sklearn.base import BaseEstimator, TransformerMixin

    class _BaseTransformer(BaseEstimator, TransformerMixin):  # type: ignore[no-redef]
        def __call__(self, mols, **kwargs):
            return self.transform(mols)


class VitroBERTTransformer(_BaseTransformer):
    """Scikit-learn & molfeat-compatible transformer producing 768-D VitroBERT embeddings.

    Designed for drop-in use in `molfeat` / `scikit-learn` / `Polaris` / `TDC` pipelines,
    and structured to match `molfeat.trans.pretrained.PretrainedMolTransformer` conventions.
    """

    def __init__(
        self,
        model_name: str = "Arslan-Masood/VitroBERT-Public",
        pooling: str = "pooler",
        batch_size: int = 64,
        device: Optional[str] = None,
        standardize: bool = True,
        largest_fragment_only: bool = True,
        truncate: bool = False,
        dtype=np.float32,
        **kwargs,
    ) -> None:
        self.model_name = model_name
        self.pooling = pooling
        self.batch_size = batch_size
        self.device = device
        self.standardize = standardize
        self.largest_fragment_only = largest_fragment_only
        self.truncate = truncate
        self.dtype = dtype
        self._model = None

    def _ensure_model(self):
        if self._model is None:
            from vitrobert import VitroBERT

            self._model = VitroBERT.from_pretrained(
                self.model_name,
                device=self.device,
                standardize=self.standardize,
                largest_fragment_only=self.largest_fragment_only,
                truncate=self.truncate,
            )
        return self._model

    @staticmethod
    def _to_smiles_list(mols: Sequence[Union[str, object]]) -> List[str]:
        from rdkit import Chem

        smiles_list = []
        for m in mols:
            if isinstance(m, str):
                smiles_list.append(m)
            elif m is not None:
                smiles_list.append(Chem.MolToSmiles(m))
            else:
                smiles_list.append("")
        return smiles_list

    def fit(self, X, y=None):
        return self

    def transform(self, mols: Sequence[Union[str, object]], **kwargs) -> np.ndarray:
        model = self._ensure_model()
        smiles = self._to_smiles_list(mols)
        emb = model.embed(
            smiles,
            batch_size=self.batch_size,
            pooling=self.pooling,
            standardize=self.standardize,
            largest_fragment_only=self.largest_fragment_only,
            truncate=self.truncate,
        )
        return np.asarray(emb, dtype=self.dtype)

    def __call__(self, mols: Sequence[Union[str, object]], **kwargs) -> np.ndarray:
        return self.transform(mols, **kwargs)

    def __len__(self) -> int:
        return 768
