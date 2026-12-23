"""DeepChem-compatible featurizer for VitroBERT.

Usage:
    >>> from vitrobert.integrations import VitroBERTFeaturizer
    >>> featurizer = VitroBERTFeaturizer()
    >>> features = featurizer.featurize(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Nc1ccc(O)cc1"])
    >>> features.shape
    (2, 768)
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

try:
    from deepchem.feat.base_classes import MolecularFeaturizer as _BaseFeaturizer
except ImportError:

    class _BaseFeaturizer:  # type: ignore[no-redef]
        def __call__(self, datapoints, **kwargs):
            return self.featurize(datapoints, **kwargs)


class VitroBERTFeaturizer(_BaseFeaturizer):
    """DeepChem MolecularFeaturizer producing 768-D VitroBERT embeddings.

    Compatible with `deepchem.data.CSVLoader`, `deepchem.molnet` pipelines,
    and standalone `featurizer.featurize(smiles_list)` calls.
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
    ) -> None:
        self.model_name = model_name
        self.pooling = pooling
        self.batch_size = batch_size
        self.device = device
        self.standardize = standardize
        self.largest_fragment_only = largest_fragment_only
        self.truncate = truncate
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

    def featurize(self, datapoints: Iterable, log_every_n: int = 1000, **kwargs) -> np.ndarray:
        from rdkit import Chem

        smiles = []
        for dp in datapoints:
            if isinstance(dp, str):
                smiles.append(dp)
            elif dp is not None:
                smiles.append(Chem.MolToSmiles(dp))
            else:
                smiles.append("")

        model = self._ensure_model()
        return model.embed(
            smiles,
            batch_size=self.batch_size,
            pooling=self.pooling,
            standardize=self.standardize,
            largest_fragment_only=self.largest_fragment_only,
            truncate=self.truncate,
        )

    def _featurize(self, datapoint, **kwargs) -> np.ndarray:
        return self.featurize([datapoint], **kwargs)[0]
