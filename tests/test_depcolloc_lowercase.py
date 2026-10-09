"""Tests for casing behavior in dependency-collocation extraction."""

import tempfile
import unittest
from pathlib import Path
from typing import Any, Optional

from dep_colloc.depcolloc import generate_colloc_counts
from dep_colloc.utils import pattern


class GenerateCollocCountsLowercaseTests(unittest.TestCase):
    """Verify that lexical target and context casing is configurable."""

    def _generate_counts(self, lowercase: Optional[bool] = None) -> set[str]:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpus_dir = root / "corpus"
            output_dir = root / "output"
            corpus_dir.mkdir()
            output_dir.mkdir()
            (corpus_dir / "sample.txt").write_text(
                "<s id=case-test>\n"
                "Dogs\tDog\tNOUN\t1\t2\tNSubJ\tNumber=Plur\n"
                "RUN\tRun\tVERB\t2\t0\tROOT\tVerbForm=Fin\n"
                "</s>\n",
                encoding="utf-8",
            )

            arguments: dict[str, Any] = {
                "corpus_dir": str(corpus_dir),
                "output_dir": str(output_dir),
                "max_depth": 1,
                "pattern": pattern,
                "output_filename": "counts.txt",
                "num_workers": 1,
                "target_format": "lemma_only",
                "context_format": "lemma_only",
                "append_deprel_path": True,
            }
            if lowercase is not None:
                arguments["lowercase"] = lowercase

            output_path = generate_colloc_counts(**arguments)
            return set(Path(output_path).read_text(encoding="utf-8").splitlines())

    def test_lowercase_is_enabled_by_default(self) -> None:
        self.assertEqual(
            self._generate_counts(),
            {
                "dog run/pa_NSubJ\t1",
                "run dog/chi_NSubJ\t1",
            },
        )

    def test_lowercase_can_be_disabled(self) -> None:
        self.assertEqual(
            self._generate_counts(lowercase=False),
            {
                "Dog Run/pa_NSubJ\t1",
                "Run Dog/chi_NSubJ\t1",
            },
        )


class GenerateCollocCountsWhitespaceTests(unittest.TestCase):
    """Verify that whitespace items receive a Word2VecF-safe encoding."""

    def test_whitespace_items_are_encoded_before_counting(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            corpus_dir = root / "corpus"
            output_dir = root / "output"
            corpus_dir.mkdir()
            output_dir.mkdir()
            (corpus_dir / "sample.txt").write_text(
                "<s id=whitespace-test>\n"
                "left\tleft\tNOUN\t1\t2\tdep\t_\n"
                "New York\tNew York\tPROPN\t2\t3\tdep\t_\n"
                "right\tright\tVERB\t3\t0\troot\t_\n"
                "</s>\n",
                encoding="utf-8",
            )

            output_path = generate_colloc_counts(
                corpus_dir=str(corpus_dir),
                output_dir=str(output_dir),
                max_depth=2,
                pattern=pattern,
                output_filename="counts.txt",
                num_workers=1,
                target_format="lemma_only",
                context_format="lemma_only",
                append_deprel_path=True,
            )

            self.assertEqual(
                set(Path(output_path).read_text(encoding="utf-8").splitlines()),
                {
                    "left new<space>york/pa_dep\t1",
                    "left right/pa_dep>pa_dep\t1",
                    "new<space>york left/chi_dep\t1",
                    "new<space>york right/pa_dep\t1",
                    "right left/chi_dep>chi_dep\t1",
                    "right new<space>york/chi_dep\t1",
                },
            )


if __name__ == "__main__":
    unittest.main()
