"""What the protocol builds and walks by the number of nodes: every container sized by it and every loop over it, each
listed in tests/scale_bounds.tsv with when it runs and why its bound holds. None in what a message, a question or a tick
does (WHEN_NOT): a node's work and its memory for an event are the same at any number of nodes; what grows with them is
built at the start, or done once a request, once a poll period or in a coordinator's decision, and the budget counts
what is kept (Node::held_most).

  tests/scale_bounds.py    exit 0 if every use of the number of nodes (`<a layout>.N`) in protocol/ is listed, none in
                           a message's, a question's or a tick's work, and every listing is still in use; else each
                           that is not, and exit 1

A use is keyed by its file, the function it is in (the last line at column 0 with a call or a definition before it: the
code's style puts every function's head there) and its line of code, comments off; one listing covers the like lines of
one function. Listings: file, function, code, when (WHEN), why, tab-separated.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "tests" / "scale_bounds.tsv"
USE = re.compile(r"\b[a-z_]+\.N\b")
HEAD = re.compile(r"([A-Za-z_]\w*(?:::~?\w+)*)\s*\(")
WHEN = {"start", "request", "period", "decision", "poll", "number", "budget", "requester"}
WHEN = {"start", "request", "step", "move", "period", "meeting", "decision", "poll", "due", "number", "budget", "requester",
WHEN_NOT = {"message", "question", "tick"}


def uses():
    for p in sorted((ROOT / "protocol").rglob("*")):
        if p.suffix not in (".h", ".cpp"):
            continue
        head = "-"
        for i, line in enumerate(p.read_text().splitlines(), 1):
            code = line.split("//")[0].rstrip()
            if code and not code[0].isspace() and code[0] not in "#}" and "(" in code:
                m = HEAD.search(code)
                head = m.group(1) if m else "-"
            if USE.search(code):
                yield str(p.relative_to(ROOT)), head, code.strip(), i


def listed():
    out = {}
    for n, ln in enumerate(LIST.read_text().splitlines(), 1):
        if not ln.strip() or ln.startswith("#"):
            continue
        f = ln.split("\t")
        if len(f) != 5:
            sys.exit(f"{LIST.name}:{n}: five fields, tab-separated: file, function, code, when, why")
        out[tuple(f[:3])] = (f[3], f[4], n)
    return out


def main():
    lst = listed()
    bad, seen = [], set()
    for path, head, code, line in uses():
        key = (path, head, code)
        seen.add(key)
        if key not in lst:
            bad.append(f"{path}:{line}: {head}: not listed: {code}")
            continue
        when = lst[key][0]
        if when in WHEN_NOT:
            bad.append(f"{path}:{line}: {head}: grows with the nodes in a {when}'s work: {code}")
        elif when not in WHEN:
            bad.append(f"{LIST.name}:{lst[key][2]}: no such when: {when}")
    for key, (_, _, n) in lst.items():
        if key not in seen:
            bad.append(f"{LIST.name}:{n}: listed, not in use: {key[0]}: {key[1]}: {key[2]}")
    for b in bad:
        print(b)
    if bad:
        sys.exit(1)
    print(f"scale_bounds: {len(seen)} uses of the number of nodes, each listed, none in a message's, a question's or a "
          "tick's work")


if __name__ == "__main__":
    main()
