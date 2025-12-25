from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.decomposition import PCA


def pca_2d(vectors: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    if not vectors:
        return []

    x = np.asarray(vectors, dtype=np.float32)

    if x.shape[0] == 1:
        return [(0.0, 0.0)]

    pca = PCA(n_components=2)
    coords = pca.fit_transform(x)

    return [(float(row[0]), float(row[1])) for row in coords]
