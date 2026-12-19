"""The protocol's spec and its code name the same things: a table says where each name of the spec is.

  tests/spec_names.py [--logs]   exit 0 if spec/conformance/code.tsv names every top-level name of
                                 spec/integrated/Integrated.tla and nothing else, and each symbol it gives is defined in
                                 the file it gives; with --logs, also that the protocol writes each transition log
                                 action it gives (the action's name, a string in protocol/'s code); else each one that
                                 does not hold, and exit 1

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
KINDS = ("action", "definition", "world", "spec")
PUSHING = "protocol/node/pushing/"

# a top-level operator of a module: at the start of a line, its name, its parameters if any, then ==
OPERATOR = re.compile(r"^([A-Za-z_]\w*)\s*(\([^)]*\))?\s*==", re.M)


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


def main(logs):
    errors = []
    rows = {}
    for i, line in enumerate(TABLE.read_text().splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        f = line.split("\t")
        if len(f) != 4:
            errors.append(f"code.tsv:{i}: {len(f)} fields, not 4")
            continue
        name, kind, code, log = f
        if name in rows:
            errors.append(f"code.tsv:{i}: {name} twice")
        if kind not in KINDS:
            errors.append(f"code.tsv:{i}: {name}: kind {kind!r} is not one of {', '.join(KINDS)}")
        if kind in ("action", "definition") and code == "-":
            errors.append(f"code.tsv:{i}: {name}: an {kind} has a place in the code")
        if kind == "spec" and (code != "-" or log != "-"):
            errors.append(f"code.tsv:{i}: {name}: the spec's own has no code and no log")
        rows[name] = (i, kind, code, log)

    names = spec_names()
    for n in sorted(names - rows.keys()):
        errors.append(f"Integrated.tla: {n} is not in code.tsv")
    for n in sorted(rows.keys() - names):
        errors.append(f"code.tsv:{rows[n][0]}: {n} is not a name of Integrated.tla")

    texts = {}
    for name, (i, _kind, code, _log) in rows.items():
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
        for name, (i, _kind, _code, log) in rows.items():
            for action in log.split(", ") if log != "-" else []:
                if f'"{action}"' not in protocol:
                    errors.append(f"code.tsv:{i}: {name}: the protocol writes no {action}")

    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main("--logs" in sys.argv[1:]))
