"""Prints six numbers on how the code of protocol/ is written. It judges nothing.

  tests/shape.py [ROOT] [--list FILE] [-j N]
                 one line, for protocol/ in the tree ROOT (by default this one). FILE gets what each number counts, with
                 file and line. -j: clang processes at once. Exit 2 if clang could not read the code

A function is one defined in protocol/. A template and its instantiations count once, and a lambda is a part of the
function it is written in.
  1  functions with more than PARAMETERS parameters, constructors apart
  2  functions longer than LINES lines, from the first of the declaration to the closing brace
  3  functions nested deeper than NESTING: ifs, loops and switches in one another. An `else if` is as deep as its `if`
  4  functions that only hand a call on: the body is one call of a function of protocol/, with all of the function's own
     parameters and nothing else. Constructors and destructors do not count
  5  callbacks: the fields and parameters that are a std::function or the like (CALLABLE), the lambdas made into one,
     and the lambdas kept in a variable
  6  the fields and methods of protocol/node/'s class Node. Methods of one name count once
"""

import os
import re
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from units import FUNCS, RECORDS, ROOT, dump, strip

PARAMETERS, LINES, NESTING = 5, 80, 3
NESTS = ("IfStmt", "ForStmt", "CXXForRangeStmt", "WhileStmt", "DoStmt", "SwitchStmt")
CALLABLE = re.compile(r"\bstd::(function|move_only_function|copyable_function|function_ref)<")


def inner(n):
    return n.get("inner") or []


def type_of(n):
    t = n.get("type", {})
    return t.get("desugaredQualType") or t.get("qualType", "")


def is_callable(n):
    return any(CALLABLE.search(t) for t in n.get("type", {}).values() if isinstance(t, str))


def depth(n):
    under = [depth(c) for c in inner(n)]
    if n.get("kind") == "IfStmt" and n.get("hasElse") and inner(n)[-1].get("kind") == "IfStmt":
        under[-1] -= 1
    return max(under, default=0) + (n.get("kind") in NESTS)


def bare(e):
    """An expression without its casts, copies, moves, std::move and std::forward."""

    def same(a, b):
        return re.sub(r"\bconst\b|[&\s]", "", type_of(a)) == re.sub(r"\bconst\b|[&\s]", "", type_of(b))

    while True:
        e = strip(e) or {}
        of = inner(e)
        if e.get("kind") == "CXXConstructExpr" and len(of) == 1 and same(e, of[0]):
            e = of[0]
        elif (
            e.get("kind") == "CallExpr"
            and len(of) == 2
            and (strip(of[0]) or {}).get("referencedDecl", {}).get("name") in ("move", "forward")
        ):
            e = of[1]
        else:
            return e


def the_lambda(e):
    """The lambda that an expression is, converted to another type or not. None if it is no lambda."""
    e = strip(e) or {}
    while e.get("kind") == "CXXConstructExpr" and len(inner(e)) == 1:
        e = strip(inner(e)[0]) or {}
    return e if e.get("kind") == "LambdaExpr" else None


def hands_on(function, body, known):
    """Whether the body is one call of a known function with all of the function's own parameters and nothing else."""
    if len(inner(body)) != 1:
        return False
    call = inner(body)[0]
    if call.get("kind") == "ReturnStmt":
        call = (inner(call) or [{}])[0]
    call = strip(call) or {}
    if call.get("kind") not in ("CallExpr", "CXXMemberCallExpr"):
        return False
    callee = strip(inner(call)[0]) or {}
    if (callee.get("referencedMemberDecl") or callee.get("referencedDecl", {}).get("id")) not in known:
        return False
    given = [
        bare(a).get("referencedDecl", {}).get("id") for a in inner(call)[1:] if a.get("kind") != "CXXDefaultArgExpr"
    ]
    own = {c["id"] for c in inner(function) if c.get("kind") == "ParmVarDecl"}
    if callee.get("kind") == "MemberExpr":  # a method, called on `this`, a field or a variable
        on = callee
        while on.get("kind") == "MemberExpr" or (on.get("kind") == "CXXOperatorCallExpr" and len(inner(on)) == 2):
            on = strip(inner(on)[-1]) or {}
        if on.get("kind") not in ("CXXThisExpr", "DeclRefExpr"):
            return False
        if on.get("referencedDecl", {}).get("id") in own:
            given.append(on["referencedDecl"]["id"])
    return own == set(given)


def read(args):
    """One file's functions and callbacks, each by where it begins, its class Node, and clang's errors."""
    root, path = args
    objs, errors, stderr = dump(root, path)
    here = {"file": "", "line": 0}
    known, records = set(), {}  # the functions' ids; a class's id -> its name, as a prefix
    functions, callbacks, node = {}, {}, None
    made = {}  # a lambda's id -> (made into a std::function or kept, the variable's name)

    def index(n, outer):
        if n.get("kind") in FUNCS:
            known.add(n["id"])
        elif n.get("kind") in RECORDS and n.get("name"):
            outer = records[n["id"]] = outer + n["name"] + "::"
        for c in inner(n):
            index(c, outer)

    def place(n):
        """A node's file, first line, last line and offset. clang leaves out a file or line equal to the last one
        printed, so each node must pass here, in order."""

        def go(loc):
            for part in (loc.get("spellingLoc"), loc.get("expansionLoc")) if "expansionLoc" in loc else (loc,):
                here.update({k: part[k] for k in ("file", "line") if k in (part or {})})
            return here["line"]

        go(n.get("loc") or {})
        span = n.get("range") or {}
        begin = span.get("begin") or {}
        first = go(begin)
        file = os.path.normpath(here["file"])
        return file, first, go(span.get("end") or {}), begin.get("expansionLoc", begin).get("offset")

    def walk(n, cls, within, closure):
        nonlocal node
        kind = n.get("kind")
        file, first, last, offset = place(n)
        ours = file.startswith("protocol/")
        if kind in RECORDS:
            closure = not n.get("name")
            cls = cls if closure else records[n["id"]]
            if cls == "Node::" and n.get("completeDefinition") and file.startswith("protocol/node/"):
                members = [(c.get("kind"), c.get("name")) for c in inner(n) if not c.get("isImplicit")]
                node = (
                    file,
                    first,
                    sorted({name for k, name in members if k == "FieldDecl"}),
                    sorted({name for k, name in members if k in FUNCS or k == "FunctionTemplateDecl"}),
                )
        elif kind in FUNCS and not n.get("isImplicit"):
            body = next((c for c in inner(n) if c.get("kind") == "CompoundStmt"), None)
            params = [c for c in inner(n) if c.get("kind") == "ParmVarDecl"]
            if not closure:
                name = n.get("name", "?")  # a class template's constructor has the arguments in its name
                within = records.get(n.get("parentDeclContextId"), cls) + (
                    name if name.startswith("operator") else name.split("<")[0]
                )
            if ours and (body or n.get("pure")):
                for i, p in enumerate(params):
                    if is_callable(p):
                        callbacks[file, offset, i] = ("parameters", file, first, f"{within}: {p.get('name', '?')}")
            if ours and body and not closure:
                f = functions.setdefault(
                    (file, offset),
                    {
                        "name": within,
                        "file": file,
                        "line": first,
                        "lines": last - first + 1,
                        "params": len(params),
                        "depth": depth(body),
                        "constructor": kind == "CXXConstructorDecl",
                        "hands_on": False,
                    },
                )
                if kind not in ("CXXConstructorDecl", "CXXDestructorDecl"):
                    f["hands_on"] = f["hands_on"] or hands_on(n, body, known)
        elif kind == "FieldDecl" and n.get("name") and ours and is_callable(n):
            callbacks[file, offset, "field"] = ("fields", file, first, cls + n["name"])
        elif kind == "LambdaExpr" and ours and n["id"] in made:
            how, name = made[n["id"]]
            callbacks[file, offset, "lambda"] = (how, file, first, within + (f": {name}" if name else ""))
        if kind in ("VarDecl", "FieldDecl") and inner(n) and (lam := the_lambda(inner(n)[-1])):
            made[lam["id"]] = ("made" if is_callable(n) else "kept", n.get("name", ""))
        elif kind == "CXXConstructExpr" and is_callable(n) and (lam := the_lambda(n)):
            made.setdefault(lam["id"], ("made", ""))
        for c in inner(n):
            walk(c, cls, within, closure)

    for o in objs:
        index(o, "")
    for o in objs:
        walk(o, "", "", False)
    return functions, callbacks, node, f"{path}: {stderr[-2000:]}" if errors else ""


def shape(root, jobs=None):
    """The functions, the callbacks, the class Node (or None) and clang's errors, of protocol/ in the tree `root`."""
    sources = sorted(str(p.relative_to(root)) for p in (root / "protocol").rglob("*.cpp"))
    headers = sorted(str(p.relative_to(root)) for p in (root / "protocol").rglob("*.h"))
    with tempfile.TemporaryDirectory() as tmp:
        every = Path(tmp) / "every_header.cpp"
        every.write_text("".join(f'#include "{h}"\n' for h in headers))
        with ProcessPoolExecutor(jobs or min(8, os.cpu_count() or 1)) as ex:
            parts = list(ex.map(read, [(str(root), s) for s in [*sources, str(every)]]))
    functions, callbacks, node, errors = {}, {}, None, []
    for fs, cs, nd, err in parts:
        for at, f in fs.items():
            f["hands_on"] = f["hands_on"] or functions.get(at, f)["hands_on"]
            functions[at] = f
        callbacks |= cs
        node = node or nd
        errors += [err] if err else []
    return list(functions.values()), sorted(callbacks.values()), node, errors


def main():
    args = sys.argv[1:]
    options = {o: args.pop(args.index(o) + 1) for o in ("--list", "-j") if o in args}
    root = Path(next((a for a in args if not a.startswith("-")), ROOT)).resolve()
    functions, callbacks, node, errors = shape(root, int(options.get("-j", 0)))
    if errors or not functions:
        print("\n".join([*errors, f"shape: protocol/ of {root} could not be read"]), file=sys.stderr)
        sys.exit(2)

    def most(key, over):
        return sorted((f for f in functions if f[key] > over), key=lambda f: (-f[key], f["file"], f["line"]))

    wide, wide_constructors = ([f for f in most("params", PARAMETERS) if f["constructor"] == c] for c in (False, True))
    long, deep, by_length = most("lines", LINES), most("depth", NESTING), most("lines", 0)
    handing = sorted((f for f in functions if f["hands_on"]), key=lambda f: (f["file"], f["line"]))
    back = {k: [c for c in callbacks if c[0] == k] for k in ("fields", "parameters", "made", "kept")}
    longest = f" (the longest {by_length[0]['name']} {by_length[0]['lines']})"
    of_node = f"{len(node[2])} fields, {len(node[3])} methods" if node else "none"
    if "--list" in options:
        said = []

        def group(title, rows):
            said.extend([f"{title}: {len(rows)}", *(f"  {r}" for r in rows), ""])

        def of(fs, key):
            return [f"{f[key]:4}  {f['file']}:{f['line']}  {f['name']}" for f in fs]

        group(f"functions of more than {PARAMETERS} parameters", of(wide, "params"))
        group(f"constructors of more than {PARAMETERS} parameters", of(wide_constructors, "params"))
        group(f"functions over {LINES} lines", of(long, "lines"))
        group(f"functions nested over {NESTING} deep", of(deep, "depth"))
        group("functions that only hand a call on", [f"{f['file']}:{f['line']}  {f['name']}" for f in handing])
        for kind, title in (
            ("fields", "fields that are a std::function"),
            ("parameters", "parameters that are one"),
            ("made", "lambdas made into one"),
            ("kept", "lambdas kept in a variable"),
        ):
            group(title, [f"{file}:{line}  {what}" for _, file, line, what in back[kind]])
        if node:
            group(f"class Node ({node[0]}:{node[1]}), fields", node[2])
            group("class Node, methods", node[3])
        Path(options["--list"]).write_text("\n".join(said))
    print(
        f"shape: {len(functions)} functions: over {PARAMETERS} parameters {len(wide)} (and constructors "
        f"{len(wide_constructors)}), over {LINES} lines {len(long)}{longest}, nested over {NESTING} deep "
        f"{len(deep)}, only hand a call on {len(handing)}; callbacks: std::function fields {len(back['fields'])}, "
        f"parameters {len(back['parameters'])}, lambdas made into one {len(back['made'])}, lambdas kept in a "
        f"variable {len(back['kept'])}; class Node: {of_node}"
    )


if __name__ == "__main__":
    main()
