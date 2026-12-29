"""Checks that what a node does for one message, one question or one tick does not grow with the size of the layout.

  tests/scale_bounds.py    exit 0 if each use is listed in tests/scale_bounds.tsv, none in such work but those listed as
                           owed, each listing is in use, and each table of tests/scale_tables.tsv is declared; else 1,
                           with each that is not so

A use is one of these in protocol/:
  - a statement with the number of nodes (`layout.N`)
  - a loop whose head has another count of the layout (`.S`, `.G`, `.P`)
  - a statement that names a table with an entry per node, other than to declare it or to get at one entry (POINT)

scale_tables.tsv lists the tables, and the functions that hand one out. A table is found by its bare name in the file
that declares it and the one beside it (x.h, x.cpp), and as a member (`.name`, `->name`) in other files. So another
member of the same name is a use too, and is listed as what it is. A table that a function hands out is found at the
call, not where it is walked later.

A use is identified by its file, its function and its code, however the code is folded into lines. One listing covers
equal statements of one function. The head of scale_bounds.tsv says what may stand under `when`.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "tests" / "scale_bounds.tsv"
TABLES = ROOT / "tests" / "scale_tables.tsv"
NUMBER = re.compile(r"\b[a-z_]+\.N\b")
COUNT = re.compile(r"\b(?:for|while)\s*\(.*\b[a-z_]+\.[SGP]\b")
ARGS = r"\((?:[^()]|\([^()]*\))+\)"  # a call's arguments, with calls in them one level deep
HEAD = re.compile(r"([A-Za-z_]\w*(?:::~?\w+)*)\s*\(")
POINT = (
    r"\s*(?:(?:\.|->)\s*(?:find|at|count|contains|insert|emplace|try_emplace|erase|end|cend|size|empty|has|before|"
    r"put|take)\s*\(|\[)"
)
WHEN = {"start", "request", "step", "move", "period", "gossip", "due", "number", "budget", "requester", "check"}
WHEN_NOT = {"message", "question", "tick"}
OWED = {"owed-" + w for w in WHEN_NOT}


def rows(path, fields, what):
    for n, ln in enumerate(path.read_text().splitlines(), 1):
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split("\t")
        if len(f) != fields:
            sys.exit(f"{path.name}:{n}: {fields} fields, tab-separated: {what}")
        yield n, f


def tables():
    """For each table, by its file and name: its line in the list, the patterns of a use in its own files and in others,
    the pattern of its declaration, and whether it is a function."""
    out = {}
    for n, (path, name, _) in rows(TABLES, 3, "file, name, what its entries are of"):
        if fn := re.fullmatch(r"(\w+)\((.*)\)", name):
            word, call = fn.group(1), ARGS if fn.group(2) else r"\(\)"
            declared = re.compile(
                rf"^\s*(?:(?:mutable|static|const)\s+)*(?!return\b)[\w:]+(?:<.*>)?\s*[&*]?"
                rf"\s*(?:\w+::)*{word}{call}\s*(?:[;{{]|const\b|$)"
            )
        else:
            word, call = re.escape(name), r"(?![\w(])"
            declared = re.compile(
                rf"^\s*(?:(?:mutable|static|const)\s+)*(?:std::\w+<.*>|IndexedVector<.*>|Places)\s*[&*]?"
                rf"\s*(?:\w+\s*,\s*)*{word}\s*(?:[;={{,]|const\b)"
            )
        # common::find_in(table, key) gets at one entry too
        used = re.compile(rf"(?<![\w])(?<!find_in\(){word}{call}(?!{POINT})")
        member = re.compile(rf"(?<!find_in\(self)(?:\.|->)\s*{word}{call}(?!{POINT})")
        out[path, name] = (n, used, member, declared, bool(fn))
    return out


CONTROL = re.compile(r"(?:else\s+)?(?:for|if|while|switch)\b|else$|do$")


def statements(text):
    """The code without comments, one statement or head at a time: the number of its first line, and the code on one
    line. The head of a function, a loop or an if is apart from its body, and each initializer of a constructor is by
    itself."""
    first, parts = 0, []
    depth = [0]  # open parentheses and braced lists, in each open block
    for i, line in enumerate(text.splitlines(), 1):
        code = line.split("//")[0].rstrip()
        if not code:
            continue
        if code.strip() == "{" and parts and depth[-1] == 0:  # a body, so its head ended on the line before
            yield first, " ".join(parts)
            parts = []
        if not parts:
            first = i
        parts.append(code.strip() if parts else code)
        for at, c in enumerate(code):
            if c == "{":
                before = code[:at].rstrip()[-1:]
                if depth[-1] == 0 or before in (")", "]"):  # a block or a lambda's body; else a braced list
                    depth.append(0)
                else:
                    depth[-1] += 1
            elif c == "}" and depth[-1] == 0 and len(depth) > 1:
                depth.pop()
            elif c in "()}":
                depth[-1] += 1 if c == "(" else -1
        whole = parts[0]
        ends = code[-1] in ";{}:," or CONTROL.match(whole.strip()) or (not whole[0].isspace() and "(" in whole)
        if code[0] == "#" or (depth[-1] <= 0 and ends):
            yield first, " ".join(parts)
            parts = []


def squeezed(code):
    """The form in which code is compared: without white space, the case label before a statement, and the colon and
    comma around an initializer."""
    code = re.sub(r"^(?:case\b[^?]*?[^:]:(?!:)\s*)+(?=\S)", "", code.strip())
    return re.sub(r"\s+", "", code).lstrip(":").rstrip(",")


def uses(tabs):
    declared = set()
    for p in sorted((ROOT / "protocol").rglob("*")):
        if p.suffix not in (".h", ".cpp"):
            continue
        path, head = str(p.relative_to(ROOT)), "-"
        for i, code in statements(p.read_text()):
            if not code[0].isspace() and code[0] not in "#}" and "(" in code:
                m = HEAD.search(code)
                head = m.group(1) if m else "-"
            use = bool(NUMBER.search(code) or COUNT.search(code))
            for (where, name), (_, own, member, declares, fn) in tabs.items():
                mine = Path(where).with_suffix("") == Path(path).with_suffix("")
                if mine and declares.search(code):
                    declared.add((where, name))
                elif (own if mine else member).search(code):
                    use = True
                elif fn and own.search(code) and not declares.search(code):  # a call of a function that is no member
                    use = True
            if use:
                yield path, head, code.strip(), i
    for (where, name), (n, _, _, _, _) in tabs.items():
        if (where, name) not in declared:
            yield TABLES.name, str(n), f"{where}: no table {name} declared there", 0


def listed():
    lines = rows(LIST, 5, "file, function, code, when, why")
    return {(f[0], f[1], squeezed(f[2])): (f[3], f[4], n, f[2]) for n, f in lines}


def main():
    lst = listed()
    bad, owed, seen = [], [], set()
    for path, head, code, line in uses(tables()):
        if not line:
            bad.append(f"{path}:{head}: {code}")
            continue
        key = (path, head, squeezed(code))
        seen.add(key)
        if key not in lst:
            bad.append(f"{path}:{line}: {head}: not listed: {code}")
            continue
        when = lst[key][0]
        if when in WHEN_NOT:
            bad.append(f"{path}:{line}: {head}: grows with the layout in a {when}'s work: {code}")
        elif when in OWED:
            owed.append(f"{path}:{line}: {head}: owed, grows with the layout in a {when[5:]}'s work: {code}")
        elif when not in WHEN:
            bad.append(f"{LIST.name}:{lst[key][2]}: no such when: {when}")
    for key, (_, _, n, code) in lst.items():
        if key not in seen:
            bad.append(f"{LIST.name}:{n}: listed, not in use: {key[0]}: {key[1]}: {code}")
    for b in bad + owed:
        print(b)
    if bad:
        sys.exit(1)
    print(
        f"scale_bounds: {len(seen)} uses of the layout's counts and of the tables with an entry a node, each listed; "
        f"{len(owed)} owed, in a message's, a question's or a tick's work"
    )


if __name__ == "__main__":
    main()
