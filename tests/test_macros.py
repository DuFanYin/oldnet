"""Tests of tests/macros.py on a small tree made here: it finds every #define of the C++, and says of each difference
between them and the table what it is."""

import tempfile
import unittest
from pathlib import Path

from tests import macros


class Macros(unittest.TestCase):
    def test_defines_are_found_once_a_file(self):
        with tempfile.TemporaryDirectory() as tree:
            root = Path(tree)
            (root / "model").mkdir()
            (root / "model" / "a.h").write_text(
                "#define COUNTS(X) X(a) X(b)\n#define X(n) int n;\n#undef X\n"
                "  # define X(n) f(#n);\n// #define NOT_ONE\nint defined = 0;\n"
                "#define \\\n  CONTINUED 1\n"
            )
            (root / "model" / "probes").mkdir()
            (root / "model" / "probes" / "c.h").write_text("#define IN_C 1\n")
            (root / "model" / "probes" / "c.c").write_text('#include "c.h"\n')
            (root / "other").mkdir()
            (root / "other" / "b.cpp").write_text("#define ELSEWHERE\n")
            here = {("model/a.h", "COUNTS"), ("model/a.h", "X"), ("model/a.h", "CONTINUED")}
            self.assertEqual(macros.defined(root, ["model"], ("model/probes",)), here)
            self.assertEqual(macros.defined(root, ["model"], ()), here | {("model/probes/c.h", "IN_C")})

    def test_each_difference_is_said(self):
        found = {("a.h", "LISTED"), ("a.h", "NEW")}
        rows, bad = macros.listed(
            "# a comment\na.h\tLISTED\ttext\twhat it is\na.h\tGONE\tsystem\twhat it was\n"
            "a.h\tNEW\tconvenient\tno reason\na.h\tLISTED\ttext\tagain\na.h\tSHORT\ttext\n"
        )
        self.assertEqual(
            bad,
            [
                "tests/macros.tsv:5: LISTED of a.h is listed twice",
                "tests/macros.tsv:6: not a file, a name, a reason and what it is, tab-separated",
            ],
        )
        self.assertEqual(
            macros.differences(found, {key: rows[key] for key in rows if key[1] != "NEW"}),
            [
                "a.h: defines NEW, which tests/macros.tsv does not list",
                "tests/macros.tsv lists GONE of a.h, which defines none",
            ],
        )
        self.assertEqual(
            macros.differences(found | {("a.h", "GONE")}, rows),
            ["tests/macros.tsv: NEW of a.h has the reason 'convenient', none of text, conditional, system"],
        )
        self.assertEqual(macros.differences({("a.h", "LISTED")}, {("a.h", "LISTED"): "text"}), [])
