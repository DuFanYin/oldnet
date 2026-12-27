"""What the protocol builds and walks by the size of the layout: every container sized by the number of nodes and every
loop over it; every loop over the layout's other counts (its shards, its stages, a stage's shards); and every walk of a
table that has an entry a node (tests/scale_tables.tsv: the endpoints heard of, those asked and not answered, the nodes
away from their shards) or an entry a node of one shard or of one stage (a shard's nodes, a stage's, those a value is
asked of), each listed in tests/scale_bounds.tsv with when it runs and why its bound holds. None in what a message, a
question or a tick does (WHEN_NOT): a node's work and its memory for an event are the same at any number of nodes, of
nodes a shard and of shards a stage; what grows with them is built at the start, or done once a request, once a refresh
interval, and the budget counts what is kept (max_memory_bytes). One that is in such work, known and not yet taken out
of it, is listed as owed (owed-message, owed-question, owed-tick) and said each time.

  tests/scale_bounds.py    exit 0 if every use in protocol/ is listed, none in a message's, a question's or a tick's
                           work but those owed, every listing is still in use and every table still declared; else each
                           that is not, and exit 1

A use is a statement with the number of nodes (`<a layout>.N`); a loop whose head has another of the layout's counts
(`<a layout>.S`, `.G`, `.P`: COUNT); or a statement that names a table (a member, or the function that hands it out,
called with arguments if the list names it with some) other than to declare it or to get at one entry of it (POINT:
find, at, count, insert, put, take, erase, [], has, before, end, size, empty): a loop over it, an algorithm from its
begin, the whole of it handed on. A table is named in tests/scale_tables.tsv by the file that declares it: by its bare
name in that file and the one beside it (x.h, x.cpp), elsewhere as a member of something (.name, ->name), or, a function
that is no member, where it is called and not declared; another member of that name reads as the table, and is listed
with what it is; two files may each declare one of a name. A list a function handed out is seen where it is handed out:
the walk of it some lines on, by the name it was given there, is that listing's to tell. A use is keyed by its file, the
function it is in (the last line at column 0 with a call or a definition before it: the code's style puts every
function's head there) and its code, comments off, however it is folded into lines; one listing covers the like
statements of one function. Listings: file, function, code, when (WHEN), why, tab-separated. Tables: file, name (a
function's with its ()), what its entries are of, tab-separated.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIST = ROOT / "tests" / "scale_bounds.tsv"
TABLES = ROOT / "tests" / "scale_tables.tsv"
NUMBER = re.compile(r"\b[a-z_]+\.N\b")
COUNT = re.compile(r"\b(?:for|while)\s*\(.*\b[a-z_]+\.[SGP]\b")
ARGS = r"\((?:[^()]|\([^()]*\))+\)"  # a call's arguments, a call among them
HEAD = re.compile(r"([A-Za-z_]\w*(?:::~?\w+)*)\s*\(")
POINT = (r"\s*(?:(?:\.|->)\s*(?:find|at|count|contains|insert|emplace|try_emplace|erase|end|cend|size|empty|has|before|"
         r"put|take)\s*\(|\[)")
WHEN = {"start", "request", "step", "move", "period", "gossip", "due", "number", "budget", "requester",
        "check"}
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
    """by where it is declared and its name: the line of the list, how it reads in its own files and in the others, how
    where it is declared (a function: its definition too)"""
    out = {}
    for n, (path, name, _) in rows(TABLES, 3, "file, name, what its entries are of"):
        if fn := re.fullmatch(r"(\w+)\((.*)\)", name):
            word, call = fn.group(1), ARGS if fn.group(2) else r"\(\)"
            declared = re.compile(rf"^\s*(?:(?:mutable|static|const)\s+)*(?!return\b)[\w:]+(?:<.*>)?\s*[&*]?"
                                  rf"\s*(?:\w+::)*{word}{call}\s*(?:[;{{]|const\b|$)")
        else:
            word, call = re.escape(name), r"(?![\w(])"
            declared = re.compile(rf"^\s*(?:(?:mutable|static|const)\s+)*(?:std::\w+<.*>|Places)\s*[&*]?"
                                  rf"\s*(?:\w+\s*,\s*)*{word}\s*(?:[;={{,]|const\b)")
        used = re.compile(rf"(?<![\w]){word}{call}(?!{POINT})")
        member = re.compile(rf"(?:\.|->)\s*{word}{call}(?!{POINT})")
        out[path, name] = (n, used, member, declared, bool(fn))
    return out


CONTROL = re.compile(r"(?:else\s+)?(?:for|if|while|switch)\b|else$|do$")


def statements(text):
    """the code, comments off, a statement or a head at a time, however many lines it is folded into: the number of its
    first line, and the code. A head (a function's, a loop's, an if's) is apart from its body, and each initializer of a
    constructor is by itself."""
    first, parts = 0, []
    depth = [0]  # open parentheses and braced lists, in each open block
    for i, line in enumerate(text.splitlines(), 1):
        code = line.split("//")[0].rstrip()
        if not code:
            continue
        if code.strip() == "{" and parts and depth[-1] == 0:  # a body begins after a head that did not say it ended
            yield first, " ".join(parts)
            parts = []
        if not parts:
            first = i
        parts.append(code.strip() if parts else code)
        for at, c in enumerate(code):
            if c == "{":
                before = code[:at].rstrip()[-1:]
                if depth[-1] == 0 or before in (")", "]"):  # a block, a lambda's among them; else a braced list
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
    """as two pieces of code are compared: without white space, the case label before a statement, the colon and the
    comma about an initializer"""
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
                elif fn and own.search(code) and not declares.search(code):  # a function that is no member, called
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
    print(f"scale_bounds: {len(seen)} uses of the layout's counts and of the tables with an entry a node, each listed; "
          f"{len(owed)} owed, in a message's, a question's or a tick's work")


if __name__ == "__main__":
    main()
