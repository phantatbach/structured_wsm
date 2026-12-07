"""Streaming transforms for depw2v/word2vecf text embedding outputs."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Iterator

import numpy as np


def _iter_vectors(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    """Yield keys and vectors while skipping an optional word2vec header."""
    dimension: int | None = None
    with path.open(encoding="utf-8", errors="strict") as input_file:
        for line_number, raw_line in enumerate(input_file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if line_number == 1 and len(parts) == 2:
                header_parts = line.split()
                if len(header_parts) == 2 and all(
                    part.isdigit() for part in header_parts
                ):
                    dimension = int(header_parts[1])
                    continue
            if len(parts) != 2:
                raise ValueError(f"Malformed embedding line at {path}:{line_number}")
            key, values = parts
            vector = np.fromstring(values, dtype=np.float64, sep=" ")
            if vector.size == 0:
                raise ValueError(f"Empty vector at {path}:{line_number}")
            if dimension is None:
                dimension = int(vector.size)
            elif vector.size != dimension:
                raise ValueError(
                    f"Vector at {path}:{line_number} has dimension {vector.size}; "
                    f"expected {dimension}"
                )
            yield key, vector


def _has_word2vec_header(path: Path) -> bool:
    with path.open(encoding="utf-8", errors="strict") as input_file:
        first_line = input_file.readline().strip().split()
    return len(first_line) == 2 and all(part.isdigit() for part in first_line)


def _derive_output_path(embedding_path: Path, suffix: str) -> Path:
    return embedding_path.with_name(
        f"{embedding_path.stem}_{suffix}{embedding_path.suffix}"
    )


def _write_transformed_vectors(
    input_path: Path,
    output_path: Path,
    transform: Callable[[str, np.ndarray], np.ndarray],
    overwrite: bool,
) -> Path:
    """Transform one depw2v file and atomically publish the result."""
    if output_path.exists() and not overwrite:
        raise FileExistsError(output_path)
    temporary_path = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary_path.open("w", encoding="utf-8") as output_file:
            if _has_word2vec_header(input_path):
                with input_path.open(encoding="utf-8") as input_file:
                    output_file.write(input_file.readline())
            for key, vector in _iter_vectors(input_path):
                transformed = transform(key, vector)
                values = " ".join(f"{value:.9g}" for value in transformed)
                output_file.write(f"{key} {values}\n")
        os.replace(temporary_path, output_path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise
    return output_path


def _validate_embedding_path(embedding_path: Path | str) -> Path:
    path = Path(embedding_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def _relation_from_key(key: str) -> str:
    if "/" not in key:
        raise ValueError(f"Expected a lemma/relation embedding key, got: {key}")
    relation = key.rsplit("/", 1)[1]
    if not relation:
        raise ValueError(f"Embedding key has an empty relation: {key}")
    return relation


def _calculate_moments(
    input_path: Path,
    local: bool,
) -> dict[str, tuple[int, np.ndarray, np.ndarray]]:
    counts: dict[str, int] = {}
    means: dict[str, np.ndarray] = {}
    squared_differences: dict[str, np.ndarray] = {}
    for key, vector in _iter_vectors(input_path):
        group = _relation_from_key(key) if local else "global"
        count = counts.get(group, 0) + 1
        if group not in means:
            means[group] = np.zeros_like(vector)
            squared_differences[group] = np.zeros_like(vector)
        delta = vector - means[group]
        means[group] += delta / count
        squared_differences[group] += delta * (vector - means[group])
        counts[group] = count
    if not counts:
        raise ValueError(f"No vectors found in {input_path}")
    return {
        group: (counts[group], means[group], squared_differences[group])
        for group in counts
    }


def zscore_embedding_global(
    embedding_path: Path | str,
    overwrite: bool = False,
) -> Path:
    """Z-score each dimension using statistics from the complete vocabulary.

    The output file receives a ``_zscore_glob`` suffix. Constant dimensions
    become zero.
    """
    input_path = _validate_embedding_path(embedding_path)
    count, mean, squared_difference = _calculate_moments(
        input_path, local=False
    )["global"]
    standard_deviation = np.sqrt(squared_difference / count)
    standard_deviation[standard_deviation == 0] = 1.0
    output_path = _derive_output_path(input_path, "zscore_glob")
    return _write_transformed_vectors(
        input_path,
        output_path,
        lambda _key, vector: (vector - mean) / standard_deviation,
        overwrite,
    )


def zscore_embedding_local(
    embedding_path: Path | str,
    overwrite: bool = False,
) -> Path:
    """Z-score dimensions separately within every dependency relation.

    The output file receives a ``_zscore_loc`` suffix. Constant dimensions
    within a relation become zero.
    """
    input_path = _validate_embedding_path(embedding_path)
    moments = _calculate_moments(input_path, local=True)
    statistics: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for relation, (count, mean, squared_difference) in moments.items():
        standard_deviation = np.sqrt(squared_difference / count)
        standard_deviation[standard_deviation == 0] = 1.0
        statistics[relation] = mean, standard_deviation

    def transform(key: str, vector: np.ndarray) -> np.ndarray:
        mean, standard_deviation = statistics[_relation_from_key(key)]
        return (vector - mean) / standard_deviation

    output_path = _derive_output_path(input_path, "zscore_loc")
    return _write_transformed_vectors(
        input_path, output_path, transform, overwrite
    )


def mean_centre_embedding_global(
    embedding_path: Path | str,
    overwrite: bool = False,
) -> Path:
    """Subtract the complete vocabulary mean from every embedding vector."""
    input_path = _validate_embedding_path(embedding_path)
    _, mean, _ = _calculate_moments(input_path, local=False)["global"]
    output_path = _derive_output_path(input_path, "mean_centred_glob")
    return _write_transformed_vectors(
        input_path,
        output_path,
        lambda _key, vector: vector - mean,
        overwrite,
    )


def mean_centre_embedding_local(
    embedding_path: Path | str,
    overwrite: bool = False,
) -> Path:
    """Subtract each dependency relation's mean from its vectors."""
    input_path = _validate_embedding_path(embedding_path)
    moments = _calculate_moments(input_path, local=True)
    means = {relation: values[1] for relation, values in moments.items()}

    def transform(key: str, vector: np.ndarray) -> np.ndarray:
        return vector - means[_relation_from_key(key)]

    output_path = _derive_output_path(input_path, "mean_centred_loc")
    return _write_transformed_vectors(
        input_path, output_path, transform, overwrite
    )


def normalise_embedding(
    embedding_path: Path | str,
    overwrite: bool = False,
) -> Path:
    """L2-normalise every vector in one depw2v text embedding file.

    The output is written beside the source with an ``_l2_normalised`` suffix.
    Zero vectors remain zero.
    """
    input_path = _validate_embedding_path(embedding_path)

    def l2_normalise(_key: str, vector: np.ndarray) -> np.ndarray:
        norm = float(np.linalg.norm(vector))
        return vector if norm == 0 else vector / norm

    output_path = _derive_output_path(input_path, "l2_normalised")
    return _write_transformed_vectors(
        input_path,
        output_path,
        l2_normalise,
        overwrite,
    )
