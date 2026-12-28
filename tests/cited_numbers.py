"""The model's numbers as its write-up cites them: every module of the model's code run, each number of its cited.tsv
(module, key, value) the same as the module prints it ("key value  # what"), character for character; and the write-up,
where it is kept beside this repository, the same as cited.tsv.

  tests/cited_numbers.py            both; exit 0 if every module runs and prints every number cited of it as cited, and
                                    the write-up says none otherwise; else each that is other, and exit 1
  tests/cited_numbers.py --prose    the write-up alone: no module run, no build needed
                         --fix      ... each number in it that is other put right, to as many digits as it had
  tests/cited_numbers.py --cite     cited.tsv written anew: each key it has, as its module prints it now (after a fact
                                    of the model is changed; the write-up then with --fix)

The write-up is any Markdown under the main checkout that marks a number as cited: 6.51<!--token_time.default_k1_s-->,
the mark, which does not show, right behind the number; where a value has several, which of them:
<!--churn.pace_half_tenth_hundredth_800_h#2-->. The number is the cited one to the digits it is written with. It is no
part of this repository: where there is none, none is looked at. An archive's numbers are as they were.

Run from anywhere inside the container, the build made (build/ at the root, or $OLDNET_BUILD).
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "formulas"  # the model's code: its folder at the root
NOT_PROSE = {"archive", "build", "runs", "third_party", "weights"}  # folders with no write-up in them, or old ones

NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?")
SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
# a number, "× 10⁻⁵" behind it or not, a % or the end of bold, and the mark
MARKED = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)(?: × 10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+))?(%?(?:\*\*)?)<!--([a-z_]+)\.([\w.]+?)(?:#(\d+))?-->"
)
MARK = re.compile(r"(?<!`)<!--[a-z_]+\.[\w.]+(?:#\d+)?-->")


def cited_table():
    """{module: {key: value}}"""
    cited = {}
    for line in (ROOT / PACKAGE / "cited.tsv").read_text().splitlines():
        if line and not line.startswith("#"):
            module, key, value = line.split("\t")
            cited.setdefault(module, {})[key] = value
    return cited


# ---- the modules


def printed(cited, cite=False):
    """what the modules print other than cited; cite: cited.tsv written with what they print"""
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
                if cite and key in said:
                    cited[m][key] = said[key]
    if cite:
        table = ROOT / PACKAGE / "cited.tsv"
        head = [line for line in table.read_text().splitlines() if line.startswith("#")]
        table.write_text("\n".join(head + [f"{m}\t{k}\t{v}" for m in cited for k, v in cited[m].items()]) + "\n")
    return wrong


# ---- the write-up


def main_checkout():
    """the checkout this one is a worktree of, or itself"""
    git = ROOT / ".git"
    if git.is_file():
        return Path(git.read_text().split("gitdir:", 1)[1].strip().split("/.git/")[0])
    return ROOT


def write_up():
    """the Markdown files that mark a number"""
    found = []
    for folder, folders, files in os.walk(main_checkout()):
        folders[:] = sorted(d for d in folders if d not in NOT_PROSE and not d.startswith("."))
        for name in sorted(files):
            if name.endswith(".md"):
                path = Path(folder) / name
                text = path.read_text(errors="replace")
                if MARK.search(text):
                    found.append((path, text))
    return found


def cited_value(cited, module, key, which):
    """the number a mark names, or what is wrong with the mark"""
    value = cited.get(module, {}).get(key)
    if value is None:
        return None, f"no {module}.{key} is cited"
    numbers = NUMBER.findall(value)
    if which is None and len(numbers) != 1:
        return None, f"{module}.{key} is {value}: which of them?"
    i = int(which or 1)
    return (float(numbers[i - 1]), "") if 1 <= i <= len(numbers) else (None, f"{module}.{key} is {value}")


def place(path, text, m):
    """where in a file a match is"""
    return f"{path.name}:{text.count(chr(10), 0, m.start()) + 1}"


def written(cited, fix=False):
    """what the write-up says other than cited, and how many numbers it marks"""
    wrong, n = [], 0
    for path, text in write_up():
        numbered, out, end = set(), [], 0
        for m in MARKED.finditer(text):
            n += 1
            numbered.add(m.end())
            number, power, _, module, key, which = m.groups()
            v, why = cited_value(cited, module, key, which)
            if v is None:
                wrong.append(f"{place(path, text, m)}: {why}")
                continue
            v /= 10 ** int(power.translate(SUPERSCRIPT)) if power else 1
            digits = len(number.partition(".")[2])
            if abs(v - float(number.replace(",", ""))) > 0.5 * 10**-digits * (1 + 1e-9):
                wrong.append(f"{place(path, text, m)}: {number}, {module}.{key} is {cited[module][key]}")
                out += [text[end : m.start()], f"{v:,.{digits}f}" if "," in number else f"{v:.{digits}f}"]
                end = m.start() + len(number)
        for m in MARK.finditer(text):
            if m.end() not in numbered:
                wrong.append(f"{place(path, text, m)}: {m[0]} with no number before it")
        if fix and out:
            path.write_text("".join(out) + text[end:])
    return wrong, n


def main():
    cited, prose = cited_table(), "--prose" in sys.argv or "--fix" in sys.argv
    wrong = [] if prose else printed(cited, "--cite" in sys.argv)
    other, n = written(cited, "--fix" in sys.argv)
    for w in wrong + other:
        print(f"cited_numbers: {w}")
    count = sum(len(v) for v in cited.values())
    modules = "" if prose else f"{len(cited)} modules, {count} numbers, {len(wrong)} not as cited; "
    print(f"cited_numbers: {modules}the write-up marks {n}, {len(other)} other than cited")
    return 1 if wrong or other else 0


if __name__ == "__main__":
    sys.exit(main())
