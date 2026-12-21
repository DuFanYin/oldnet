"""The protocol's spec and its code name the same things: a table says where each name of the spec is.

  tests/spec_names.py [--logs]   exit 0 if spec/conformance/code.tsv names every top-level name of
                                 spec/integrated/Integrated.tla and nothing else, each symbol it gives is defined in
                                 the file it gives, and docs/protocol.md's table of the actions is the one the table
                                 makes; with --logs, also that the protocol writes each transition log action it gives
                                 (the action's name, a string in protocol/'s code), writes a spec action's line in the
                                 functions the table gives for it alone, and that each of those functions writes one;
                                 else each one that does not hold, and exit 1
  tests/spec_names.py --table    write that table of the actions into docs/protocol.md

A name of the spec is an action (a transition of the protocol), a definition (a conclusion the protocol draws), the
world's (what the simulation does or knows: faults, the ground truth) or the spec's own (constants, helpers, ghosts,
properties). An action or a definition has its place in the code, one for each participant that draws it (a node's, a
coordinator's); the world's may. The table is where the spec and the code meet, so a rename on either side changes it,
and this check says when the two have drifted apart. The spec is of the protocol's core: no place it gives is in
pushing (PUSHING), the optimization that is a layer of its own over the core.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "spec/integrated/Integrated.tla"
TABLE = ROOT / "spec/conformance/code.tsv"
DOC = ROOT / "docs/protocol.md"
# where docs/protocol.md's table of the actions is, between these lines
DOC_FROM = "<!-- the spec's actions, made of spec/conformance/code.tsv: tests/spec_names.py --table -->"
DOC_TO = "<!-- end of the spec's actions -->"
KINDS = ("action", "definition", "world", "spec")
PUSHING = "protocol/node/pushing/"

# a top-level operator of a module: at the start of a line, its name, its parameters if any, then ==
OPERATOR = re.compile(r"^([A-Za-z_]\w*)\s*(\([^)]*\))?\s*==", re.M)
# a transition log line written (NodeLog::transition and the coordinator's): its action's name, the first string
LOG_CALL = re.compile(r'\b(?:transition|trace_transition)\([^"]*"(\w+)"')
# a function's definition in this code's style: its head at the start of a line, its body up to a line that is "}"
DEF_HEAD = re.compile(r"^[A-Za-z_][\w:<>,\s\*&]*?\b((?:\w+::)*\w+)\s*\([^;]*$")


def spec_names():
    return {m[0] for m in OPERATOR.findall(SPEC.read_text())}


def defines(text, symbol):
    """whether text defines symbol: a class, or a function (Class::name, or a member inline in its class)"""
    if "::" in symbol:
        return re.search(re.escape(symbol) + r"\s*\(", text) is not None
    if re.search(r"\b(class|struct)\s+" + re.escape(symbol) + r"\b", text):
        return True
    # a function's head: its name, its parameters, then its body or nothing more on the line (not a call, which ends
    # in ";" or sits inside an expression)
    head = re.compile(r"^[^;()/]*\b" + re.escape(symbol) + r"\s*\([^;]*\)\s*(const)?\s*(override)?\s*(\{.*|)$", re.M)
    return head.search(text) is not None


def logs_written(text):
    """(function, line, action) of each transition log line a .cpp writes: the function whose definition it is in"""
    out = []
    current = None
    for i, line in enumerate(text.splitlines(), 1):
        if line.startswith("}"):
            current = None
            continue
        if line.strip() and not line.startswith(("\t", " ", "/", "#")) and (m := DEF_HEAD.match(line)):
            current = m.group(1)
        out += [(current, i, a) for a in LOG_CALL.findall(line)]
    return out


def actions_table(rows):
    """docs/protocol.md's table of the spec's actions: each, what it does, and where it is (a function a participant)"""
    out = ["| action | what it does | where |", "|---|---|---|"]
    for name, (_i, kind, code, _log, what) in rows.items():
        if kind == "action":
            where = ", ".join(f"`{p.partition(':')[2]}` (`{p.partition(':')[0]}`)" for p in code.split(" ; "))
            out.append(f"| `{name}` | {what} | {where} |")
    return "\n".join(out)


def doc_parts():
    """docs/protocol.md before its table of the actions (with the line that begins it), the table, and after it"""
    text = DOC.read_text()
    a, b = text.find(DOC_FROM), text.find(DOC_TO)
    if a < 0 or b < a:
        return None
    a += len(DOC_FROM) + 1
    return text[:a], text[a:b].rstrip("\n"), text[b:]


def main(logs, table=False):
    errors = []
    rows = {}
    for i, line in enumerate(TABLE.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) != 5:
            errors.append(f"code.tsv:{i}: {len(f)} fields, not 5")
            continue
        name, kind, code, log, what = f
        if name in rows:
            errors.append(f"code.tsv:{i}: {name} twice")
        if kind not in KINDS:
            errors.append(f"code.tsv:{i}: {name}: kind {kind!r} is not one of {', '.join(KINDS)}")
        if kind in ("action", "definition") and code == "-":
            errors.append(f"code.tsv:{i}: {name}: an {kind} has a place in the code")
        if kind == "spec" and (code != "-" or log != "-"):
            errors.append(f"code.tsv:{i}: {name}: the spec's own has no code and no log")
        if (kind == "action") == (what == "-"):
            errors.append(f"code.tsv:{i}: {name}: what it does is said of an action alone")
        rows[name] = (i, kind, code, log, what)

    parts = doc_parts()
    if table:
        if errors or not parts:
            print(*errors, "docs/protocol.md: no place for the table" if not parts else "", sep="\n")
            return 1
        DOC.write_text(parts[0] + actions_table(rows) + "\n" + parts[2])
        return 0
    if not parts:
        errors.append("docs/protocol.md: no table of the spec's actions (between its two lines: DOC_FROM, DOC_TO)")
    elif parts[1] != actions_table(rows):
        errors.append("docs/protocol.md: its table of the spec's actions is not code.tsv's (spec_names.py --table)")

    names = spec_names()
    for n in sorted(names - rows.keys()):
        errors.append(f"Integrated.tla: {n} is not in code.tsv")
    for n in sorted(rows.keys() - names):
        errors.append(f"code.tsv:{rows[n][0]}: {n} is not a name of Integrated.tla")

    texts = {}
    for name, (i, _kind, code, _log, _what) in rows.items():
        if code == "-":
            continue
        for place in code.split(" ; "):
            path, _, symbol = place.partition(":")
            if path.startswith(PUSHING):
                errors.append(f"code.tsv:{i}: {name}: {path} is pushing's, not the core's")
            p = ROOT / path
            if not p.is_file():
                errors.append(f"code.tsv:{i}: {name}: no file {path}")
                continue
            texts.setdefault(path, p.read_text())
            if not symbol or not defines(texts[path], symbol):
                errors.append(f"code.tsv:{i}: {name}: {path} does not define {symbol}")

    if logs:
        protocol = "\n".join(p.read_text() for p in (ROOT / "protocol").rglob("*.cpp"))
        for name, (i, _kind, _code, log, _what) in rows.items():
            for action in log.split(", ") if log != "-" else []:
                if f'"{action}"' not in protocol:
                    errors.append(f"code.tsv:{i}: {name}: the protocol writes no {action}")
        # a spec action's line is the transition itself: written where the table says the action is, nowhere else, and
        # by each function the table gives for it
        where = {}
        for _i, kind, code, log, _what in rows.values():
            if kind == "action" and log != "-":
                for action in log.split(", "):
                    where.setdefault(action, set()).update(place.partition(":")[2] for place in code.split(" ; "))
        writes = {}
        for p in sorted((ROOT / "protocol").rglob("*.cpp")):
            for function, line, action in logs_written(p.read_text()):
                writes.setdefault(function, set()).add(action)
                if action in where and function not in where[action]:
                    errors.append(f"{p.relative_to(ROOT)}:{line}: {action} is written in {function}, not in what "
                                  f"code.tsv gives ({', '.join(sorted(where[action]))})")
        for name, (i, kind, code, log, _what) in rows.items():
            if kind == "action" and log != "-":
                for place in code.split(" ; "):
                    function = place.partition(":")[2]
                    if not writes.get(function, set()) & set(log.split(", ")):
                        errors.append(f"code.tsv:{i}: {name}: {function} writes no line of it ({log})")

    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main("--logs" in sys.argv[1:], "--table" in sys.argv[1:]))
