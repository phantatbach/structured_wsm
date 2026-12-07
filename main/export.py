"""Export saved matrix rows as word2vec-compatible text vectors."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, Union

import numpy as np
from scipy import io, sparse

PathInput = Union[Path, str]


def _load_matrix(matrix_path: Path) -> sparse.spmatrix | np.ndarray:
    if not matrix_path.is_file():
        raise FileNotFoundError(matrix_path)
    if matrix_path.suffix == ".npy":
        return np.load(matrix_path, mmap_mode="r")
    if matrix_path.suffix == ".npz":
        return sparse.load_npz(matrix_path)
    if matrix_path.suffix == ".mtx":
        return io.mmread(matrix_path).tocsr()
    raise ValueError("matrix_path must end in .npy, .npz, or .mtx")


def _load_labels(row_labels_path: Path) -> list[str]:
    if not row_labels_path.is_file():
        raise FileNotFoundError(row_labels_path)
    labels = row_labels_path.read_text(encoding="utf-8").splitlines()
    invalid_labels = [
        label for label in labels if not label or any(char.isspace() for char in label)
    ]
    if invalid_labels:
        preview = ", ".join(repr(label) for label in invalid_labels[:3])
        raise ValueError(f"Vector labels must be nonempty single tokens: {preview}")
    return labels


def _iter_matrix_rows(
    matrix: sparse.spmatrix | np.ndarray,
) -> Iterator[np.ndarray]:
    if sparse.issparse(matrix):
        sparse_matrix = matrix.tocsr()
        for row_index in range(sparse_matrix.shape[0]):
            yield sparse_matrix.getrow(row_index).toarray().ravel()
        return
    for row in matrix:
        yield np.asarray(row).ravel()


def export_matrix_to_word_vectors(
    matrix_path: PathInput,
    row_labels_path: PathInput,
    output_path: PathInput,
    overwrite: bool = False,
) -> Path:
    """Export a saved matrix and row-label file in word2vec text format."""
    source_matrix_path = Path(matrix_path)
    source_labels_path = Path(row_labels_path)
    loaded_matrix = _load_matrix(source_matrix_path)
    if len(loaded_matrix.shape) != 2:
        raise ValueError("matrix must be two-dimensional")
    row_count, dimension = loaded_matrix.shape
    if row_count < 1 or dimension < 1:
        raise ValueError("matrix must contain at least one row and one column")

    labels = _load_labels(source_labels_path)
    if len(labels) != row_count:
        raise ValueError(
            f"Received {len(labels)} row labels for a matrix with {row_count} rows"
        )

    destination = Path(output_path)
    if destination.exists() and not overwrite:
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(f".{destination.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output_file:
            output_file.write(f"{row_count} {dimension}\n")
            for label, row in zip(labels, _iter_matrix_rows(loaded_matrix)):
                if not np.isfinite(row).all():
                    raise ValueError(f"Vector for {label!r} contains non-finite values")
                values = " ".join(f"{float(value):.6f}" for value in row)
                output_file.write(f"{label} {values}\n")
        os.replace(temporary_path, destination)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return destination
