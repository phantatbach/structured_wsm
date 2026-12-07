"""Truncated SVD dimensionality reduction for sparse PPMI matrices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import io, sparse


def _load_ppmi_matrix(
    ppmi_matrix: pd.DataFrame | sparse.spmatrix | Path | str,
) -> sparse.csr_matrix:
    if isinstance(ppmi_matrix, pd.DataFrame):
        if all(isinstance(dtype, pd.SparseDtype) for dtype in ppmi_matrix.dtypes):
            return ppmi_matrix.sparse.to_coo().tocsr()
        return sparse.csr_matrix(ppmi_matrix.to_numpy())
    if sparse.issparse(ppmi_matrix):
        return ppmi_matrix.tocsr()

    input_path = Path(ppmi_matrix)
    if input_path.suffix == ".npz":
        return sparse.load_npz(input_path).tocsr()
    if input_path.suffix == ".mtx":
        return io.mmread(input_path).tocsr()
    raise ValueError("PPMI matrix path must end in .npz or .mtx")


def calculate_svd_embeddings(
    ppmi_matrix: pd.DataFrame | sparse.spmatrix | Path | str,
    n_components: int = 300,
    output_path: Path | str | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Reduce a PPMI matrix to dense target embeddings with TruncatedSVD.

    Rows retain their input order, so the raw matrix row labels also identify
    the returned vectors. When supplied, ``output_path`` must end in ``.npy``.
    """
    if isinstance(n_components, bool) or not isinstance(n_components, int):
        raise ValueError("n_components must be a positive integer")
    if n_components < 1:
        raise ValueError("n_components must be a positive integer")

    destination: Path | None = None
    if output_path is not None:
        destination = Path(output_path)
        if destination.suffix != ".npy":
            raise ValueError("output_path must end in .npy")

    matrix = _load_ppmi_matrix(ppmi_matrix)
    maximum_components = min(matrix.shape)
    if n_components >= maximum_components:
        raise ValueError(
            "n_components must be smaller than both PPMI matrix dimensions; "
            f"got {n_components} for shape {matrix.shape}"
        )

    from sklearn.decomposition import TruncatedSVD

    model = TruncatedSVD(
        n_components=n_components,
        random_state=random_state,
    )
    embeddings = model.fit_transform(matrix)

    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.save(destination, embeddings)

    return embeddings
