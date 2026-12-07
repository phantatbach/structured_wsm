# Structured WSM

Construct word-space models from structured dependency or frame contexts. The
project supports explicit count/PPMI vectors, truncated SVD representations, and
skip-gram with negative sampling (SGNS) through the bundled Word2VecF binary.

## Repository contents

The layout below includes the current source and general notebooks that are not
excluded by `.gitignore`. Corpus-specific local experiments and generated data
are not prerequisites for using these workflows.

```text
structured_wsm/
├── main/
│   ├── __init__.py
│   ├── depcolloc.py        # dependency extraction, vocabularies, event expansion
│   ├── representation.py  # dependency target/context representations
│   ├── frame.py           # directed word-to-frame extraction with file batching
│   ├── matrix.py          # raw sparse count matrices and labels
│   ├── ppmi.py            # positive pointwise mutual information
│   ├── svd.py             # truncated SVD
│   ├── export.py          # matrix-to-word2vec text export
│   ├── standard_norm.py   # centering, z-score and L2 normalization
│   ├── freq.py            # corpus frequency helpers
│   └── utils.py           # seven-column parser and graph utilities
├── dependency_embeddings.ipynb
├── frame_embeddings.ipynb
├── w2vf/
│   ├── train_word2vecf.py  # configurable Python binary runner
│   ├── README_bach.md
│   ├── LICENSE
│   └── word2vecf/         # bundled C implementation, makefile and utilities
├── .gitignore
└── README.md
```

The Python package is named `main`. The repository directory is named
`structured_wsm`; notebook filenames retain their task-specific names.

## Setup

Use Python 3.10 or later for the general notebooks. Run from the repository root
so the local `main` and `w2vf` packages are importable.

```bash
cd /path/to/structured_wsm
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy scikit-learn tqdm jupyter
jupyter lab
```

The notebooks find the project root by locating `main/` in the current directory
or its parents. Edit the configuration cell before running: supplied corpus and
output paths are examples for the original workspace, not bundled datasets.
Both general notebooks enable IPython autoreload.

SGNS also requires a C compiler and Make. Rebuild the binary on the machine that
will run training:

```bash
make -C w2vf/word2vecf -B word2vecf
```

## Parsed corpus format

Input files are `.txt` files containing sentence blocks and **seven tab-separated
columns**, rather than ten-column CoNLL-U:

```text
wordform  lemma  pos  id  head  deprel  morph
```

A dependency example (the fields below are separated by tabs):

```text
<s id=example_1>
Dogs	dog	NOUN	1	2	nsubj	Number=Plur
run	run	VERB	2	0	root	VerbForm=Fin
</s>
```

Dependency extraction validates integer IDs, a single root, unique IDs, valid
heads and absence of cycles. Malformed dependency sentences stop extraction;
the source location and error are recorded in the configured log.

A frame example uses a frame root and direct child words:

```text
<s id=frame_1>
Motion	Motion	-	1	0	frame	-
run	run	-	2	1	frametrigger	-
dog	dog	-	3	1	Theme	-
</s>
```

Frame extraction requires each non-frame token to attach directly to a frame
root (`head=0`, `deprel=frame`). Child relation labels supply frame elements or
`frametrigger`. Invalid rows and frame structures raise source-location errors.
Whitespace inside a formatted item is encoded as `<space>` so it remains one
token in count and training files.

## Representations

The row target determines what the exported vectors represent.

| Workflow | Configuration value | Target | Context |
|---|---|---|---|
| Dependency | `wordxword` | word | word |
| Dependency | `wordxword_relation` | word | word/directed path |
| Dependency | `word_relationxword` | word/directed path | word |
| Frame | `wordxframe` | word | frame |
| Frame | `wordxframe_relation` | word | frame/FE |
| Frame | `word_relationxframe` | word/FE | frame |

Dependency contexts preserve the traversal labels `pa_` and `chi_`. For example,
`dog run/pa_nsubj` becomes `run/pa_nsubj dog` when columns are swapped for the
relation-conditioned target representation. Swapping does not invert path labels.
`wordxword` removes the path and aggregates duplicate word pairs.

Frame extraction keeps only word-to-frame edges and uses FE labels directly,
without `pa_`/`chi_` prefixes. `include_frametrigger` controls trigger edges.

## General workflows

Open `dependency_embeddings.ipynb` or `frame_embeddings.ipynb`. Both keep stages
in separate cells: extraction, representation/count aggregation, vocabulary
calculation, target filtering, final vocabulary calculation, event expansion,
model construction, and export.

Dependency configuration separates raw/PPMI weighting, context selection and
SVD reduction. Set `embedding_method='sgns'` for binary training. Frame
configuration supports `top_n`, `svd300` and `sgns`. For SGNS, use
`sgns_dimensions`; `svd_dimensions` controls the separate SVD branch.

Top-n selects context columns; PPMI weights counts; SVD reduces a selected
matrix. These operations serve different purposes and can be combined.
SGNS instead trains from integer co-occurrence events.

Target filtering occurs before context ranking. `min_target_frequency` applies
to the complete target key, including relation when present. Context frequencies
are recomputed after filtering. The matrix labels preserve row/column identity
through PPMI, SVD and export.

Dependency extraction supports `max_depth`, worker configuration and independent
word formatting. Frame extraction defaults to batches of 32 files and
`max(1, CPU count - 1)` workers, capped by the number of batches. Pending work is
bounded; batch results merge in input order. Unique global counts and worker
batch counts remain in RAM.

## Per-model outputs

Choose a separate output directory for each corpus, representation and method.
Preparation files belong to that model, even when they duplicate another run:

```text
<model-output>/
├── data_prep/
│   ├── pair_counts.txt
│   ├── pair_counts_filtered.txt
│   ├── wvocab.txt
│   ├── cvocab.txt
│   └── training.contexts
├── matrix/                  # raw/PPMI matrices, labels and optional SVD arrays
├── word_vectors.txt
└── context_vectors.txt      # SGNS context vectors
```

Count files contain `target context<TAB>count`. Expanded SGNS files contain one
`target context` event per line, repeated according to its count. Expansion may
be much larger than the count file. Never pass compact count rows as SGNS events.

Sparse matrix formats include matching `.rows.txt` and `.columns.txt` label
files. Text vector export starts with `vocabulary_size dimension`. SVD requires
the requested component count to be smaller than both matrix dimensions; it
does not silently reduce the requested dimension for small inputs.

## Running SGNS

Edit `BINARY_PATH` and `ARGUMENTS` in `w2vf/train_word2vecf.py`, or import the runner
from a notebook. The binary path and all input/output paths are supplied
explicitly, so training does not require changing into the binary directory.

```python
from pathlib import Path
from w2vf.train_word2vecf import train_word2vecf

model_dir = Path('/path/to/model-output')
arguments = {
    '-train': model_dir / 'data_prep' / 'training.contexts',
    '-wvocab': model_dir / 'data_prep' / 'wvocab.txt',
    '-cvocab': model_dir / 'data_prep' / 'cvocab.txt',
    '-output': model_dir / 'word_vectors.txt',
    '-dumpcv': model_dir / 'context_vectors.txt',
    '-size': 300,
    '-negative': 15,
    '-threads': 1,
    '-iters': 5,
    '-alpha': 0.025,
    '-sample': 0,
    '-binary': 0,
}
train_word2vecf(
    Path('/path/to/structured_wsm/w2vf/word2vecf/word2vecf'),
    arguments,
    dry_run=True,
)
```

For the editable script configuration:

```bash
python w2vf/train_word2vecf.py --dry-run
python w2vf/train_word2vecf.py --run
```

Set `dry_run=False` to train through the function. Existing outputs are protected
unless `overwrite=True`; dry runs create no files. The first event column must
match `wvocab`, and the second must match `cvocab`. `word_vectors.txt` contains
target vectors; `context_vectors.txt` contains context vectors.

`-alpha` is the starting learning rate (default 0.025). The bundled C code uses
0.75 as the negative-sampling frequency exponent; this is a different parameter.
Multiple training threads introduce update-order variability. A single thread
reduces that variability but does not guarantee bitwise reproducibility across
environments. Filename arguments no longer use the old fixed 100-byte buffers;
the token-reading length limit is unchanged.

## Using the modules directly

```python
from main.frame import write_frame_counts
from main.representation import convert_dependency_counts
from main.matrix import create_raw_colloc_matrix
from main.ppmi import calculate_ppmi_sparse_file
from main.svd import calculate_svd_embeddings
from main.export import export_matrix_to_word_vectors
```

`main.standard_norm` provides global/per-relation centering and z-score transforms,
and row-wise L2 normalization for Word2VecF text files. Relation-local transforms
require relation-conditioned keys; global transforms apply across the vocabulary.
