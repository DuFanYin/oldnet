"""The model's numbers as its write-up cites them: every module of the model's code run, each number of its cited.tsv
(module, key, value) the same as the module prints it ("key value  # what"), character for character.

  tests/cited_numbers.py    exit 0 if every module runs and prints every number cited of it as cited; else each that
                            does not, and exit 1

Run from anywhere inside the container, the build made (build/ at the root, or $OLDNET_BUILD).
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "formulas"  # the model's code: its folder at the root


def main():
    cited = {}
    for line in (ROOT / PACKAGE / "cited.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            module, key, value = line.split("\t")
            cited.setdefault(module, {})[key] = value
    runs = {
        m: subprocess.Popen(
            [sys.executable, "-m", f"{PACKAGE}.{m}"],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for m in cited
    }
    wrong = []
    for m, p in runs.items():
        out, err = p.communicate()
        if p.returncode:
            wrong.append(f"{m}: exit {p.returncode}: {err.strip().splitlines()[-1] if err.strip() else ''}")
            continue
        said = {}
        for line in out.splitlines():
            if line.strip() and not line.startswith("#"):
                key, value = line.split()[:2]
                said[key] = value
        for key, value in cited[m].items():
            if said.get(key) != value:
                wrong.append(f"{m}: {key} cited {value}, printed {said.get(key, 'nothing')}")
    for w in wrong:
        print(f"cited_numbers: {w}")
    n = sum(len(v) for v in cited.values())
    print(f"cited_numbers: {len(cited)} modules, {n} numbers, {len(wrong)} not as cited")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
