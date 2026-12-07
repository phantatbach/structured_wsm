"""Build dense-compatible or sparse matrices from collocation pair counts."""

from __future__ import annotations

from pathlib import Path
from collections import Counter
from typing import Dict, Literal, Optional, Tuple, Union

import numpy as np
import pandas as pd
from scipy import sparse


MatrixOutputFormat = Literal["dataframe", "sparse_npz", "matrix_market"]
SavedMatrixPaths = Tuple[str, str, str]


def _parse_colloc_count_line(
    line: str,
    line_number: int,
    input_path: Path,
) -> tuple[str, str, int]:
    try:
        pair_text, count_text = line.rsplit("\t", 1)
        target, context = pair_text.split(" ", 1)
        count = int(count_text)
    except ValueError as exc:
        raise ValueError(
            f"Malformed collocation count line {line_number} in {input_path}: {line!r}"
        ) from exc

    if count <= 0:
        raise ValueError(
            f"Collocation count must be positive at line {line_number} "
            f"in {input_path}: {count}"
        )
    return target, context, count


def _select_targets(input_path: Path, minimum_frequency: int) -> set[str]:
    target_frequencies: Counter[str] = Counter()
    with input_path.open(encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            target, _, count = _parse_colloc_count_line(
                line, line_number, input_path
            )
            target_frequencies[target] += count
    return {
        target
        for target, frequency in target_frequencies.items()
        if frequency >= minimum_frequency
    }


def _select_top_contexts(
    input_path: Path,
    limit: int,
    selected_targets: set[str] | None = None,
) -> list[str]:
    context_frequencies: Counter[str] = Counter()
    with input_path.open(encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            target, context, count = _parse_colloc_count_line(
                line, line_number, input_path
            )
            if selected_targets is not None and target not in selected_targets:
                continue
            context_frequencies[context] += count
    return [
        context
        for context, _ in sorted(
            context_frequencies.items(),
            key=lambda item: (-item[1], item[0]),
        )[:limit]
    ]


def _index_colloc_items(
    input_path: Path,
    selected_targets: set[str] | None = None,
    selected_contexts: list[str] | None = None,
) -> tuple[Dict[str, int], Dict[str, int], int]:
    row_indices: Dict[str, int] = {}
    column_indices = (
        {context: index for index, context in enumerate(selected_contexts)}
        if selected_contexts is not None
        else {}
    )
    selected_context_set = (
        set(selected_contexts) if selected_contexts is not None else None
    )
    entry_count = 0

    with input_path.open(encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            target, context, _ = _parse_colloc_count_line(line, line_number, input_path)
            if selected_targets is not None and target not in selected_targets:
                continue
            if selected_context_set is not None and context not in selected_context_set:
                continue
            if target not in row_indices:
                row_indices[target] = len(row_indices)
            if target not in row_indices or context not in column_indices:
                column_indices[context] = len(column_indices)
            entry_count += 1

    return row_indices, column_indices, entry_count


def _write_labels(path: Path, labels: Dict[str, int]) -> None:
    with path.open("w", encoding="utf-8") as output:
        for label in labels:
            output.write(f"{label}\n")


def _build_sparse_matrix(
    input_path: Path,
    row_indices: Dict[str, int],
    column_indices: Dict[str, int],
    entry_count: int,
) -> sparse.csr_matrix:
    rows = np.empty(entry_count, dtype=np.int64)
    columns = np.empty(entry_count, dtype=np.int64)
    values = np.empty(entry_count, dtype=np.int64)

    position = 0
    with input_path.open(encoding="utf-8") as source:
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            target, context, count = _parse_colloc_count_line(
                line, line_number, input_path
            )
            if target not in row_indices or context not in column_indices:
                continue
            rows[position] = row_indices[target]
            columns[position] = column_indices[context]
            values[position] = count
            position += 1

    matrix = sparse.coo_matrix(
        (values, (rows, columns)),
        shape=(len(row_indices), len(column_indices)),
        dtype=np.int64,
    ).tocsr()
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def _write_matrix_market(
    input_path: Path,
    output_path: Path,
    row_indices: Dict[str, int],
    column_indices: Dict[str, int],
    entry_count: int,
) -> None:
    with input_path.open(encoding="utf-8") as source, output_path.open(
        "w", encoding="utf-8"
    ) as output:
        output.write("%%MatrixMarket matrix coordinate integer general\n")
        output.write("% dependency collocation count matrix\n")
        output.write(
            f"{len(row_indices)} {len(column_indices)} {entry_count}\n"
        )
        for line_number, raw_line in enumerate(source, start=1):
            line = raw_line.strip()
            if not line:
                continue
            target, context, count = _parse_colloc_count_line(
                line, line_number, input_path
            )
            if context not in column_indices:
                continue
            output.write(
                f"{row_indices[target] + 1} {column_indices[context] + 1} {count}\n"
            )


def create_raw_colloc_matrix(
    input_path: str,
    output_prefix: Optional[str] = None,
    output_format: MatrixOutputFormat = "sparse_npz",
    num_context_words: int | None = None,
    min_freq_vocab: int | None = None,
) -> Union[pd.DataFrame, SavedMatrixPaths]:
    """Create a target-by-context count matrix from a collocation count file.

    The input may be either syntactic or path collocation counts and must contain
    `target context<TAB>count` lines. `dataframe` returns a pandas sparse
    DataFrame. `sparse_npz` writes a SciPy CSR matrix. `matrix_market` writes a
    coordinate-format matrix without assembling the full sparse matrix in RAM.
    Saved formats also write `.rows.txt` and `.columns.txt` label files.

    When ``num_context_words`` is set, context marginal frequencies are summed
    directly from the pair counts. Only the most frequent contexts are retained
    before matrix construction; frequency ties are ordered by context name.
    When ``min_freq_vocab`` is set, first-column target marginals are calculated
    first and targets below the threshold are removed before context ranking.
    """
    if output_format not in {"dataframe", "sparse_npz", "matrix_market"}:
        raise ValueError(
            "output_format must be one of: dataframe, sparse_npz, matrix_market"
        )
    if num_context_words is not None and (
        isinstance(num_context_words, bool)
        or not isinstance(num_context_words, int)
        or num_context_words < 1
    ):
        raise ValueError("num_context_words must be None or a positive integer")
    if min_freq_vocab is not None and (
        isinstance(min_freq_vocab, bool)
        or not isinstance(min_freq_vocab, int)
        or min_freq_vocab < 1
    ):
        raise ValueError("min_freq_vocab must be None or a positive integer")

    input_file = Path(input_path)
    prefix = (
        Path(output_prefix)
        if output_prefix
        else input_file.with_name(f"{input_file.stem}_matrix")
    )
    prefix.parent.mkdir(parents=True, exist_ok=True)

    selected_targets = (
        _select_targets(input_file, min_freq_vocab)
        if min_freq_vocab is not None
        else None
    )
    selected_contexts = (
        _select_top_contexts(
            input_file,
            num_context_words,
            selected_targets=selected_targets,
        )
        if num_context_words is not None
        else None
    )
    row_indices, column_indices, entry_count = _index_colloc_items(
        input_file,
        selected_targets=selected_targets,
        selected_contexts=selected_contexts,
    )
    if not row_indices or not column_indices:
        raise ValueError(f"No collocation counts found in {input_file}")

    if output_format == "matrix_market":
        matrix_path = prefix.with_suffix(".mtx")
        rows_path = prefix.with_suffix(".rows.txt")
        columns_path = prefix.with_suffix(".columns.txt")
        _write_matrix_market(
            input_file,
            matrix_path,
            row_indices,
            column_indices,
            entry_count,
        )
        _write_labels(rows_path, row_indices)
        _write_labels(columns_path, column_indices)
        return str(matrix_path), str(rows_path), str(columns_path)

    matrix = _build_sparse_matrix(
        input_file,
        row_indices,
        column_indices,
        entry_count,
    )
    row_labels = list(row_indices)
    column_labels = list(column_indices)

    if output_format == "dataframe":
        return pd.DataFrame.sparse.from_spmatrix(
            matrix,
            index=row_labels,
            columns=column_labels,
        )

    matrix_path = prefix.with_suffix(".npz")
    rows_path = prefix.with_suffix(".rows.txt")
    columns_path = prefix.with_suffix(".columns.txt")
    sparse.save_npz(matrix_path, matrix, compressed=True)
    _write_labels(rows_path, row_indices)
    _write_labels(columns_path, column_indices)
    return str(matrix_path), str(rows_path), str(columns_path)
