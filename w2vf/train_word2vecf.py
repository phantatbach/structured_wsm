"""Configure and launch the local Word2VecF binary from any working directory.

Edit BINARY_PATH and ARGUMENTS below. Run this file to preview the command;
pass --run (or set DRY_RUN=False) to train. Existing outputs are protected
unless OVERWRITE=True. Input vocabularies must match the final target/context
orientation of the expanded training events.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shlex
import subprocess
from typing import Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT_ROOT.parents[2]
BINARY_PATH = PROJECT_ROOT / 'w2vf/word2vecf/word2vecf'
EMBEDDING_DIR = WORKSPACE / 'Corpora/wikitext-103/embeddings/dependency_embeddings'
OUTPUT_DIR = EMBEDDING_DIR / 'wikitext-103_word-relationxword_sgns-300'
DATA_DIR = OUTPUT_DIR / 'data_prep'
DRY_RUN = True
OVERWRITE = False

# Every supported training option can be configured here. None omits a flag.
# For original SGNS, use original counts/vocabs and a separate output directory.
ARGUMENTS: dict[str, str | Path | int | float | None] = {
    '-train': DATA_DIR / 'training.contexts',
    '-wvocab': DATA_DIR / 'wvocab.txt',
    '-cvocab': DATA_DIR / 'cvocab.txt',
    '-output': OUTPUT_DIR / 'word_vectors.txt',
    '-dumpcv': OUTPUT_DIR / 'context_vectors.txt',
    '-size': 300,
    '-negative': 15,
    '-threads': max(1, (os.cpu_count() or 1) - 1),
    '-iters': 5,
    '-alpha': 0.025,
    '-sample': 0,
    '-binary': 0,
    '-debug': 2,
    '-classes': 0,
    '-min-count': 0,
}

SUPPORTED_FLAGS = frozenset(ARGUMENTS)
INPUT_FLAGS = ('-train', '-wvocab', '-cvocab')
OUTPUT_FLAGS = ('-output', '-dumpcv')


def build_command(
    binary_path: Path,
    arguments: Mapping[str, str | Path | int | float | None],
) -> list[str]:
    """Validate file arguments and build an absolute-path argv without a shell.

    Relative paths resolve against this script's directory, never the caller's
    working directory. Counts must already be expanded into two-token events.
    """
    def absolute(value: str | Path | int | float) -> Path:
        path = Path(str(value)).expanduser()
        return (path if path.is_absolute() else Path(__file__).parent / path).resolve()

    binary = absolute(binary_path)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise FileNotFoundError(f'Executable binary not found: {binary}; compile with make -B word2vecf')
    unknown = set(arguments) - SUPPORTED_FLAGS
    if unknown:
        raise ValueError(f'Unsupported Word2VecF flags: {sorted(unknown)}')
    for flag in (*INPUT_FLAGS, '-output'):
        if arguments.get(flag) is None:
            raise ValueError(f'Missing required argument: {flag}')
    inputs = [absolute(arguments[flag]) for flag in INPUT_FLAGS]
    for path in inputs:
        if not path.is_file():
            raise FileNotFoundError(path)
    outputs = [absolute(arguments[flag]) for flag in OUTPUT_FLAGS if arguments.get(flag) is not None]
    if len(set(outputs)) != len(outputs) or any(path in inputs for path in outputs):
        raise ValueError('Output paths must differ from each other and all input paths')
    command = [str(binary)]
    for flag, value in arguments.items():
        if value is not None:
            command.extend([flag, str(absolute(value)) if flag in (*INPUT_FLAGS, *OUTPUT_FLAGS) else str(value)])
    return command


def train_word2vecf(
    binary_path: Path,
    arguments: Mapping[str, str | Path | int | float | None],
    *, dry_run: bool = True, overwrite: bool = False,
) -> list[str]:
    """Preview or run training, streaming binary output directly to the terminal.

    Dry runs create no files or directories. A real run checks outputs before
    launching and creates their parent directories. Interrupted/failed training
    may leave partial output files, which are not silently deleted.
    """
    command = build_command(binary_path, arguments)
    print(shlex.join(command), flush=True)
    if dry_run:
        print('Dry run. Pass --run or set DRY_RUN=False to start training.')
        return command
    outputs = [Path(command[command.index(flag) + 1]) for flag in OUTPUT_FLAGS if flag in command]
    for path in outputs:
        if path.exists() and not overwrite:
            raise FileExistsError(f'Output already exists: {path}; set OVERWRITE=True to replace it')
    for path in outputs:
        path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(command, check=True)
    for path in outputs:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f'Binary completed without a nonempty output: {path}')
    return command


def main() -> None:
    """Run the editable configuration, with an optional training override."""
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--run', action='store_true', help='Start training with the configured arguments')
    mode.add_argument('--dry-run', action='store_true', help='Preview only, regardless of DRY_RUN')
    options = parser.parse_args()
    dry_run = options.dry_run or (DRY_RUN and not options.run)
    train_word2vecf(BINARY_PATH, ARGUMENTS, dry_run=dry_run, overwrite=OVERWRITE)


if __name__ == '__main__':
    main()
