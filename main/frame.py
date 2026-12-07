"""Directed frame collocation extraction for seven-column parsed corpora."""
from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
from pathlib import Path
import re
from typing import Iterator

from main.utils import TokenInfo, parse_token_line, is_sentence_start, is_sentence_end

REPRESENTATIONS = ('wordxframe', 'wordxframe_relation', 'word_relationxframe')


def encode_item(value: str) -> str:
    """Encode whitespace so an item remains one count-file token."""
    return re.sub(r"\s+", '<space>', value)


def iter_sentences(path: Path) -> Iterator[list[TokenInfo]]:
    """Read and validate explicitly delimited seven-column sentences."""
    tokens: list[TokenInfo] = []
    inside = False
    sentence = ''
    with path.open(encoding='utf-8') as source:
        for number, raw in enumerate(source, 1):
            line = raw.strip()
            if not line:
                continue
            if is_sentence_start(line):
                if inside:
                    raise ValueError(f'{path}:{number}: nested sentence')
                inside, sentence, tokens = True, line, []
            elif is_sentence_end(line):
                if not inside or not tokens:
                    raise ValueError(f'{path}:{number}: empty or unmatched sentence')
                yield tokens
                inside = False
            else:
                parsed = parse_token_line(line)
                if not inside or parsed is None:
                    raise ValueError(f'{path}:{number}: invalid row in {sentence}')
                tokens.append(parsed)
    if inside:
        raise ValueError(f'{path}: unclosed {sentence}')


def frame_pairs(
    tokens: list[TokenInfo], representation: str, *, word_format: str = 'lemma',
    lowercase: bool = True, include_frametrigger: bool = True,
) -> Iterator[tuple[str, str]]:
    """Yield directed word-to-frame pairs, placing the FE label as configured."""
    if representation not in REPRESENTATIONS:
        raise ValueError(representation)
    if word_format not in {'lemma', 'wordform'}:
        raise ValueError('word_format must be lemma or wordform')
    index = {t.idx: t for t in tokens}
    if len(index) != len(tokens):
        raise ValueError('Duplicate token IDs')
    frames = {t.idx: t for t in tokens if t.head == '0' and t.deprel == 'frame'}
    if not frames:
        raise ValueError('Sentence has no frame root')
    for token in tokens:
        if token.idx in frames:
            continue
        if token.head not in frames:
            raise ValueError(f'Token {token.idx}: parent is not a frame root')
        if token.deprel in {'', '-', '_', 'frame'} or '/' in token.deprel:
            raise ValueError(f'Invalid FE relation: {token.deprel!r}')
        if not include_frametrigger and token.deprel == 'frametrigger':
            continue
        word = getattr(token, word_format)
        frame = frames[token.head].lemma
        if lowercase:
            word, frame = word.lower(), frame.lower()
        word, frame, relation = map(encode_item, (word, frame, token.deprel))
        if representation == 'wordxframe_relation':
            yield word, f'{frame}/{relation}'
        elif representation == 'word_relationxframe':
            yield f'{word}/{relation}', frame
        else:
            yield word, frame


def _count_frame_batch(
    files: list[Path], *, representation: str, word_format: str,
    lowercase: bool, include_frametrigger: bool,
) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for path in files:
        for number, tokens in enumerate(iter_sentences(path), 1):
            try:
                counts.update(frame_pairs(
                    tokens, representation, word_format=word_format,
                    lowercase=lowercase, include_frametrigger=include_frametrigger,
                ))
            except ValueError as error:
                raise ValueError(f'{path}: sentence {number}: {error}') from error
    return counts


def write_frame_counts(
    corpus: Path, destination: Path, representation: str, *, word_format: str = 'lemma',
    lowercase: bool = True, include_frametrigger: bool = True,
    batch_size: int = 32, num_workers: int | None = None,
) -> int:
    """Aggregate directed counts using bounded batches of corpus files.

    batch_size is the number of files per task. num_workers defaults to the
    CPU count minus one, with a minimum of one; actual workers are capped by
    batch count. A single worker runs in process without a process pool.
    At most one task per worker is pending. Merge in sorted file/batch order
    to preserve output order regardless of worker count or batch size.
    Unique global pairs and worker batch counts remain in RAM. The output is
    opened only after all batches succeed. Return total event frequency.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(representation)
    if word_format not in {'lemma', 'wordform'}:
        raise ValueError('word_format must be lemma or wordform')
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    if num_workers is None:
        num_workers = max(1, (os.cpu_count() or 1) - 1)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 1:
        raise ValueError('num_workers must be None or a positive integer')
    files = sorted(corpus.glob('*.txt'))
    if not files:
        raise FileNotFoundError(f'No .txt corpus files in {corpus}')
    worker_count = min(num_workers, (len(files) + batch_size - 1) // batch_size)
    batches = iter(files[i:i + batch_size] for i in range(0, len(files), batch_size))
    count_batch = partial(
        _count_frame_batch, representation=representation, word_format=word_format,
        lowercase=lowercase, include_frametrigger=include_frametrigger,
    )
    counts: Counter[tuple[str, str]] = Counter()
    if worker_count == 1:
        for batch in batches:
            counts.update(count_batch(batch))
    else:
        with ProcessPoolExecutor(max_workers=worker_count) as executor:
            pending = deque(executor.submit(count_batch, next(batches))
                            for _ in range(worker_count))
            try:
                while pending:
                    counts.update(pending.popleft().result())
                    batch = next(batches, None)
                    if batch is not None:
                        pending.append(executor.submit(count_batch, batch))
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open('w', encoding='utf-8') as output:
        for (target, context), count in counts.items():
            output.write(f'{target} {context}\t{count}\n')
    return sum(counts.values())
