"""Convert directed dependency pair counts into selected matrix representations."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re

REPRESENTATIONS = ('wordxword', 'wordxword_relation', 'word_relationxword')
RELATION_PATH = re.compile(r'(?:pa_|chi_)[^/\s>]+(?:>(?:pa_|chi_)[^/\s>]+)*')


def convert_dependency_counts(
    input_path: Path, output_path: Path, representation: str,
) -> int:
    """Aggregate a representation from word × word/directed-path counts.

    For word_relationxword, swap the original columns without changing the
    directed path label. Unique pairs accumulate in RAM. The source is kept.
    Return total event frequency, which is preserved by conversion.
    """
    if representation not in REPRESENTATIONS:
        raise ValueError(representation)
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Input and output paths must differ')
    pairs: Counter[tuple[str, str]] = Counter()
    with input_path.open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            fields = line.split()
            if len(fields) != 3:
                raise ValueError(f'{input_path}:{number}: expected target context count')
            target, context, count_text = fields
            word, separator, relation = context.rpartition('/')
            if not separator or not word or not RELATION_PATH.fullmatch(relation):
                raise ValueError(f'{input_path}:{number}: invalid directed context {context!r}')
            count = int(count_text)
            if count < 0:
                raise ValueError(f'{input_path}:{number}: negative count')
            if representation == 'wordxword':
                pair = target, word
            elif representation == 'wordxword_relation':
                pair = target, context
            else:
                pair = context, target
            pairs[pair] += count
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as output:
        for (target, context), count in pairs.items():
            output.write(f'{target} {context}\t{count}\n')
    return sum(pairs.values())
