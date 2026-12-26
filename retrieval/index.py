from dataclasses import dataclass

import numpy as np

from retrieval.methods import normalize
from retrieval.protocol import Matrix


@dataclass(frozen=True)
class Index:
    names: list[str]
    weights: Matrix
    prompts: Matrix
    count: int

    @classmethod
    def fit(
        cls,
        features: Matrix,
        labels: list[str],
        prompts: Matrix,
        count: int = 10,
        penalty: float = 0.001,
    ) -> "Index":
        names = sorted(set(labels))
        if (
            features.ndim != 3
            or len(features) != len(labels)
            or not labels
            or not 0 < count <= features.shape[1]
            or prompts.shape != (len(names), features.shape[2])
            or penalty <= 0
        ):
            raise ValueError("incompatible gallery")
        if any(
            not np.isfinite(x).all() or (np.linalg.norm(x, axis=-1) == 0).any()
            for x in (features, prompts)
        ):
            raise ValueError("invalid embedding")
        vectors = normalize(normalize(features[:, :count]).mean(axis=1))
        targets = np.eye(len(names))[[names.index(label) for label in labels]]
        dual = np.linalg.solve(
            vectors @ vectors.T + penalty * np.eye(len(labels)), targets
        )
        return cls(names, vectors.T @ dual, normalize(prompts), count)

    def components(self, features: Matrix) -> tuple[Matrix, Matrix]:
        if (
            features.ndim != 3
            or features.shape[1] < self.count
            or not np.isfinite(features).all()
            or (np.linalg.norm(features, axis=-1) == 0).any()
        ):
            raise ValueError("invalid query")
        crops = normalize(features)
        visual = normalize(crops[:, : self.count].mean(axis=1)) @ self.weights
        text = (crops @ self.prompts.T).max(axis=1)
        return visual, text

    def rank(self, features: Matrix, weight: float) -> list[list[tuple[str, float]]]:
        visual, text = self.components(features)
        return [
            [(self.names[i], float(row[i])) for i in np.argsort(-row, kind="stable")]
            for row in visual + weight * text
        ]
