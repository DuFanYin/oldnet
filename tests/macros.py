"""A macro of the C++ is written only where nothing else of the language does it, and each one is listed
(tests/macros.tsv) with which of the three reasons it has:

  text         it turns a name or a condition into text, or pastes a name: a list of counts whose names are both
               fields and the words they are written under, a test's name, the condition a check prints
  conditional  a conditional compilation asks about it
  system       a system header asks for it before it is included

  uv run -m tests.macros    exit 0 if the #defines of the C++ and the table's lines are the same, each with one of
                            the three reasons; else each one that differs, and exit 1

The C++ is the .h and .cpp files of the folders that tests/layers.py lays in layers, and of tests/; not the folders
of C named here (C_FOLDERS: C has no other way to name a constant). A macro is listed once a file that defines it,
however often it is defined there (the X of a list of counts). A #define is found at the beginning of a line, also
when the line is continued before the name; one that stands there inside a comment of several lines counts too.
"""

import re
import sys
from pathlib import Path

from tests import layers

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "tests" / "macros.tsv"
REASONS = ("text", "conditional", "system")
C_FOLDERS = ("emulator/measure/probes",)
DEFINE = re.compile(r"^\s*#\s*define\s+(\w+)", re.M)


def defined(root, tops, c_folders=C_FOLDERS):
    """(file, macro) of every #define in the C++ under the folders `tops` of `root`, but in `c_folders`."""
    found = set()
    for top in tops:
        for path in sorted((root / top).rglob("*")):
            file, folder = path.relative_to(root).as_posix(), path.parent.relative_to(root).as_posix()
            if path.suffix in (".h", ".cpp") and path.is_file() and folder not in c_folders:
                text = path.read_text(errors="replace").replace("\\\n", " ")
                found |= {(file, name) for name in DEFINE.findall(text)}
    return found


def listed(text):
    """The table's lines: (file, macro) to its reason; and each line that is none, or is there twice."""
    rows, bad = {}, []
    for number, line in enumerate(text.split("\n"), 1):
        fields = line.split("\t")
        if not line or line.startswith("#"):
            continue
        if len(fields) != 4 or not all(fields):
            bad.append(f"tests/macros.tsv:{number}: not a file, a name, a reason and what it is, tab-separated")
        elif (fields[0], fields[1]) in rows:
            bad.append(f"tests/macros.tsv:{number}: {fields[1]} of {fields[0]} is listed twice")
        else:
            rows[fields[0], fields[1]] = fields[2]
    return rows, bad


def differences(found, rows):
    bad = [f"{file}: defines {name}, which tests/macros.tsv does not list" for file, name in sorted(found - set(rows))]
    bad += [f"tests/macros.tsv lists {name} of {file}, which defines none" for file, name in sorted(set(rows) - found)]
    bad += [
        f"tests/macros.tsv: {name} of {file} has the reason {reason!r}, none of {', '.join(REASONS)}"
        for (file, name), reason in sorted(rows.items())
        if reason not in REASONS
    ]
    return bad


def main():
    tops = sorted({layer.split("/")[0] for layer in layers.MAY} | {"tests"})
    found, (rows, bad) = defined(ROOT, tops), listed(TABLE.read_text())
    bad += differences(found, rows)
    for line in bad:
        print(line)
    print(
        f"macros: {len(found)} in {len({file for file, _ in found})} files, "
        + ("each listed with its reason" if not bad else f"{len(bad)} not as tests/macros.tsv has them")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
