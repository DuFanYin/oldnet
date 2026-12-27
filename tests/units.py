"""Who touches whose fields in protocol/, held against a table of its units (tests/units.tsv).

The protocol is cut into units by what each holds, not by what its files include: a unit is a file (x.h and x.cpp) with
its classes and free functions, and the table says of each its kind, and which other units it reads and which it writes
(through their methods). This reads, from clang's syntax tree, what each function really touches: every field of every
class, read or written, reached through a parameter, a member, a reference or a chain of them, and every method and
free function called. A bundle of references handed down does not hide a touch: it is seen where the field is named.

  tests/units.py            exit 0 if what the code does that the table forbids is what the table lists as owed, no
                            more and no less; else each that is not, what to do about it, and exit 1 (2: the tool
                            could not tell). Its last line counts what is owed, check by check
  tests/units.py --prune    first takes out of the table all that holds no more (owed lines, claims of what is gone,
                            members listed and touched no more, leaving classes gone or smaller), saying each; it
                            never adds anything. Then the same check
  tests/units.py --summary [REV]
                            one line, of the table alone (no check run): what is owed, check by check, and against
                            the table at REV (HEAD unless given) how many lines were taken out and how many added, each
                            added one after it. The owed list only shrinks: one added is a debt renamed, or a new one
  tests/units.py --touches  besides: of each unit, the members of each other unit it touches (to write a row from)
  tests/units.py --blind    besides: where the tool does not see (the counts are said every time)
  options: -j N (clang's runs at once), --facts FILE (the facts read, written there as JSON)

The checks:
  1  every class and every file's free functions are a unit's (its own file's, or claimed), or a class listed as leaving
  2  a field of a unit that keeps state is written by that unit's own functions alone
  3  what a function touches of another unit is in its unit's reads or writes (a write, a non-const method: in its
     writes); of a unit in another folder, the member touched is listed too
  4  no class is a bundle of references (every field const or a reference, one of them to another unit's state); a
     reference a unit keeps is to a unit in its reads or writes, const if in its reads alone, and that comes before it
  5  what a decision does that nothing takes back is done in the one place the table names
  6  the core does not include protocol/optimize/, no class there keeps a reference to the core that is not const, and
     the switches are read where the table says alone (in force once the table says `optimize on`)

The table (tab-separated; `-` for nothing), in the order of the layers, the lowest first:
  unit     name, kind, has, cells, reads, writes. The name is the unit's file under protocol/ without its extension:
           every class and free function of that file is the unit's unless another unit claims it. has: what it claims
           of other files: `Class`, `Class::member` (a field or a method), `file:function`. cells: the cells of the
           protocol's tables it is the one place of (not checked here). reads, writes: units, one in another folder
           with the members touched, `serving/log(put,reach)`; `*`: every unit.
           kind: value, interface, mechanism (anyone's to use, as every unit of base/ and io/ is); state, kept (made of
           state and kept), part, right-of-the-line (their fields are their own to write); rule (functions; what it
           hands back is a value). Kinds join with `+`.
  leaving  Class, members, what takes its place: a class of today's that the target has no place for. What is claimed
           of it is checked as the claimer's; the rest is owed whole, as this one line, until the class is gone: its
           members (fields and methods) may not be more than the line says.
  only     decision, action (`call:Class::method`, `call:function`, `write:Class::field`), the functions it may be in
  wiring   the functions that may read a switch (check 6)
  optimize on | off
  owed     check, then what names it: what the code does against the table today. The check passes when these are
           what it finds: a new one fails it, and one that holds no more must be taken out, so the list only shrinks.
           An owed touch is named by units and bare names (unit, function, unit, member): moving a function or a field
           to its unit's own file leaves its line as it is.

What it does not see is counted and said every time: a call in a template or a generic lambda that is never
instantiated in protocol/ (its target not known), and what a callback does when another unit runs it (it is counted for
whoever wrote it; that the other unit runs the writer's code is not counted against either), and what a template's
instantiation touches of a unit above the template's own (it came with the template's arguments: counted for no one).
"""
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("base", "io", "transport", "evidence", "serving", "exchange", "optimize", "requester", "node", "")
OPEN_FOLDERS = ("base", "io")
OPEN_KINDS = {"value", "interface", "mechanism"}
OWN_KINDS = {"state", "kept", "part", "right-of-the-line"}
KINDS = OPEN_KINDS | OWN_KINDS | {"rule"}
CORE = ("base", "io", "transport", "evidence", "serving", "exchange")
SIZES = ("the node's fields over 20, its methods over 30; the asking and the giving part's fields over 12; a file over "
         "400 lines")

CHECKS = {1: "a class or a function that is no unit's", 2: "a field written from outside its unit",
          3: "a touch of another unit that its own unit's row does not allow",
          4: "a bundle of references, or a reference kept that the table does not allow",
          5: "what a decision does that nothing takes back, outside its one place",
          6: "the line between the core and the optimizations crossed"}
HELP = """What to do, by how a line above begins:
  NEW       The code does something the table forbids, and it is not owed. Change the code. If it is the table that is
            wrong, change that unit's row in tests/units.tsv (what it has, reads or writes): a line of the table changed
            is what a reviewer looks at. Only where the same debt was owed before under another name (a function or a
            field renamed) write the owed line shown and take the old one out. The owed list never grows.
  NO MORE   The table lists what holds no more. `python3 tests/units.py --prune` takes every such thing out of
            tests/units.tsv and adds nothing.
  TABLE     The table itself cannot be read there, or names what does not exist."""

CASTS = {"ImplicitCastExpr", "ParenExpr", "MaterializeTemporaryExpr", "CXXBindTemporaryExpr", "ExprWithCleanups",
         "CXXFunctionalCastExpr", "CStyleCastExpr", "CXXStaticCastExpr", "ConstantExpr", "CXXConstCastExpr", "FullExpr",
         "CXXDefaultArgExpr"}
# a class, and a class template's instantiations: what these touch is counted for the template's own members
RECORDS = ("CXXRecordDecl", "ClassTemplateSpecializationDecl", "ClassTemplatePartialSpecializationDecl")
FUNCS = ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "CXXConversionDecl")
TOUCHES = ("access", "calls", "inst_access", "inst_calls")
CALLS = ("CallExpr", "CXXMemberCallExpr", "CXXOperatorCallExpr")
# functions of the standard library that take what they are given by a forwarding reference and do not write it
TAKES_TO_READ = {"format", "print", "println", "emplace", "emplace_back", "emplace_front", "try_emplace", "make_pair",
                 "make_tuple", "make_optional", "min", "max", "forward"}
DEPENDENT = ("CXXDependentScopeMemberExpr", "UnresolvedMemberExpr", "UnresolvedLookupExpr", "DependentScopeDeclRefExpr")


# ---------------------------------------------------------------------------------------------------- the facts

def dump(root, path):
    """clang's syntax tree of one file, the declarations of namespace protocol alone: its JSON objects, its errors"""
    r = subprocess.run(["clang++", "-std=c++23", "-fsyntax-only", "-I.", "-Ithird_party/llama.cpp/ggml/include",
                        "-Ithird_party/llama.cpp/include", "-Xclang", "-ast-dump=json", "-Xclang",
                        "-ast-dump-filter=protocol", path], capture_output=True, text=True, cwd=root)
    dec, i, objs, out = json.JSONDecoder(), 0, [], r.stdout
    while i < len(out):
        if out[i].isspace():
            i += 1
        elif out[i] != "{":     # a "Dumping ...:" line between the objects
            i = out.find("\n", i) + 1 or len(out)
        else:
            o, i = dec.raw_decode(out, i)
            objs.append(o)
    return objs, r.stderr.count("error:"), r.stderr


def strip(e):
    while e is not None and e.get("kind") in CASTS and e.get("inner"):
        e = e["inner"][0]
    return e


def refers(t):
    """a type that is a reference or a pointer: what is reached through it is not the holder's own"""
    t = t.strip()
    return not t.endswith("&&") and (t.endswith("&") or t.endswith("*"))


def refers_mutably(t):
    t = t.strip()
    if not refers(t):
        return False
    base = t[:-1].strip()
    return not (base.startswith("const ") or base.endswith(" const"))


def analyse(args):
    """One file's records and functions. A function: what it touches (a field of a record: read or written, and
    whether through a local value of its own), what it calls, where its calls cannot be told, and its lambdas."""
    root, path = args
    objs, errors, stderr = dump(root, path)
    here = {"file": None, "line": None}
    at = {}             # a declaration's id -> (file, line)
    records, outer_of = {}, {}
    fields = {}         # a field's id -> (record id, name, type)
    methods = {}        # a method's id -> (record id, name, const, static)
    free = {}           # a free function's id -> name

    def track(n):
        """the file and line clang's JSON is at: each is left out where it is the same as the one printed before"""
        line = None
        for key in ("loc", "range"):
            v = n.get(key)
            if not isinstance(v, dict):
                continue
            for loc in ([v] if key == "loc" else [v.get("begin", {}), v.get("end", {})]):
                for part in ([loc.get("spellingLoc"), loc.get("expansionLoc")] if "expansionLoc" in loc else [loc]):
                    if isinstance(part, dict):
                        if "file" in part:
                            here["file"] = part["file"]
                        if "line" in part:
                            here["line"] = part["line"]
                if line is None and (key == "loc" or "loc" not in n) and loc:
                    line = here["line"]
        return here["file"], line

    def named_outer(parents):
        for p in reversed(parents):
            if p.get("kind") in RECORDS and p.get("name"):
                return p["id"]
        return None

    def in_closure(parents):
        """a lambda's own member: what it does is counted for the function it is written in"""
        return bool(parents) and parents[-1].get("kind") in RECORDS and not parents[-1].get("name")

    def plain(name):
        """a function's name without a class template's arguments (its constructor's: X<T>)"""
        return name if name.startswith("operator") else re.sub(r"<.*>$", "", name)

    def index(n, parents):
        f, line = track(n)
        k = n.get("kind")
        if k in FUNCS or k in RECORDS or k == "LambdaExpr":
            at[n["id"]] = (f, line)
        if k in RECORDS and n.get("name"):
            if n.get("completeDefinition"):
                records[n["id"]] = {"name": n["name"]}
                outer_of[n["id"]] = named_outer(parents)
            else:
                records.setdefault(n["id"], {"name": n["name"], "forward": True})
                outer_of.setdefault(n["id"], named_outer(parents))
        elif k == "FieldDecl" and named_outer(parents) and n.get("name") and not in_closure(parents):
            fields[n["id"]] = (named_outer(parents), n["name"], n.get("type", {}).get("qualType", ""))
        elif k in FUNCS:
            if k == "FunctionDecl":
                free[n["id"]] = n.get("name", "?")
            elif not in_closure(parents):
                rid = named_outer(parents) or n.get("parentDeclContextId")
                const = bool(re.search(r"\)\s*const\b", n.get("type", {}).get("qualType", "")))
                static = n.get("storageClass") == "static"
                methods[n["id"]] = (rid, plain(n.get("name", "?")), const, static, bool(n.get("isImplicit")))
        for c in n.get("inner") or ():
            index(c, parents + (n,))

    for o in objs:
        index(o, ())

    def record_name(rid):
        chain = []
        while rid in records:
            chain.insert(0, records[rid]["name"])
            rid = outer_of.get(rid)
        return "::".join(chain)

    whole = {}          # a record's name -> the id of its complete definition
    for rid, r in records.items():
        if not r.get("forward"):
            whole.setdefault(record_name(rid), rid)
    out_records = {}
    for name, rid in whole.items():
        f, line = at.get(rid, (None, None))
        out_records[name] = {"file": f, "line": line, "fields": [], "methods": []}
    for rid, fname, t in fields.values():
        r = out_records.get(record_name(rid))
        if r is not None and all(x["name"] != fname for x in r["fields"]):
            r["fields"].append({"name": fname, "type": t})
    for rid, mname, _, _, implicit in methods.values():
        r = out_records.get(record_name(rid))
        if r is not None and not implicit and mname not in r["methods"]:
            r["methods"].append(mname)

    def bodies(template):
        return [c for c in template.get("inner") or ()
                if c.get("kind") in FUNCS and not c.get("isImplicit") and has_body(c)]

    def function(n, parents, made=False):
        """made: a template that is instantiated here (what its instantiations touch is seen)"""
        rid = named_outer(parents) or (n.get("parentDeclContextId") if n.get("kind") != "FunctionDecl" else None)
        cls = record_name(rid) if rid in records else None
        f, line = at.get(n["id"], (None, None))
        fn = {"name": (cls + "::" if cls else "") + plain(n.get("name", "?")), "class": cls, "file": f, "line": line,
              "unknown": [0, 0], "lambdas": [], **{key: set() for key in TOUCHES},
              "instance": any(p.get("kind") in RECORDS[1:] for p in parents)}
        returns = n.get("type", {}).get("qualType", "").split("(")[0]
        var = {}        # a parameter's, a local's or a binding's id -> its type
        lambda_of = {}  # a local's id -> the lambda it is
        inside = []     # the lambdas the walk is in
        seen = [made]   # whether the template the walk is in is instantiated: a generic lambda's is its own

        def chain(e):
            """a chain of members, the outermost last, and what it starts from: this, a declaration, or else"""
            e, path = strip(e), []
            while e is not None and e.get("kind") == "MemberExpr":
                path.insert(0, (e.get("referencedMemberDecl"), e.get("name")))
                e = strip(e["inner"][0]) if e.get("inner") else None
            if e is not None and e.get("kind") == "DeclRefExpr":
                return e.get("referencedDecl", {}).get("id"), path
            return None, path

        def is_const(e):
            t = (e or {}).get("type", {}).get("qualType", "")
            return t.startswith("const ") or t.endswith(" const") or re.search(r"\bconst\s*[*&]\s*$", t) is not None

        def mode_of(stack, i):
            """Read or write, of the expression at stack[i], up through the casts and the chain it is the base of.
            clang marks a read: the value taken (LValueToRValue) or the object bound as const (a NoOp cast to a const
            type). What reaches a method call, an argument, a reference or an assignment without one is written
            through, whoever's the function."""
            j = i
            while j > 0:
                par, k = stack[j - 1], stack[j - 1].get("kind")
                if k == "ImplicitCastExpr":
                    if par.get("castKind") == "LValueToRValue" or (par.get("castKind") == "NoOp" and is_const(par)):
                        return "r"
                elif k == "MemberExpr" and par.get("inner") and par["inner"][0] is stack[j]:
                    if par.get("referencedMemberDecl") not in fields:    # the object of a method call
                        return "r" if is_const(stack[j]) else "w"
                elif k in ("BinaryOperator", "CompoundAssignOperator"):
                    assigns = par.get("opcode") == "=" or k == "CompoundAssignOperator"
                    return "w" if par["inner"][0] is stack[j] and assigns else "r"
                elif k == "UnaryOperator":
                    if par.get("opcode") != "&":      # (an address: by what is done with it)
                        return "w" if par.get("opcode") in ("++", "--") else "r"
                elif k in CALLS:
                    idx = next((x for x, c in enumerate(par["inner"]) if c is stack[j]), 0)
                    if idx == 0 or is_const(stack[j]):
                        return "r"
                    if callee_of(par) is None:      # not the protocol's: one known to read what it is given
                        c = strip(par["inner"][0]) or {}
                        name = c.get("name") or c.get("referencedDecl", {}).get("name")
                        if name in TAKES_TO_READ or (name == "operator=" and idx == 2):
                            return "r"
                    return "w"
                elif k in ("CXXConstructExpr", "InitListExpr", "CXXTemporaryObjectExpr"):
                    ctor = par.get("ctorType", {}).get("qualType", "")
                    takes = k == "CXXConstructExpr" and "&" in ctor and "const" not in ctor
                    return "w" if takes and not is_const(stack[j]) else "r"
                elif k == "VarDecl":
                    t = par.get("type", {}).get("qualType", "")
                    loops = j >= 2 and stack[j - 2].get("kind") == "CXXForRangeStmt"
                    if par.get("name", "").startswith("__range") and loops:      # (by the loop's variable)
                        loop = [c for c in stack[j - 2].get("inner") or () if not c.get("name", "").startswith("__")
                                and c.get("kind") in ("VarDecl", "DecompositionDecl")]
                        t = loop[-1].get("type", {}).get("qualType", "") if loop else ""
                    return "w" if refers_mutably(t) else "r"
                elif k == "ReturnStmt":
                    return "w" if refers_mutably(returns) else "r"
                elif k not in CASTS:
                    return "r"
                j -= 1
            return "r"

        def callee_of(x):
            c = strip(x["inner"][0]) if x.get("inner") else None
            cid = (c or {}).get("referencedMemberDecl") or (c or {}).get("referencedDecl", {}).get("id")
            if cid in methods:
                rid, name, const, static, implicit = methods[cid]      # (one not written: a whole value copied)
                if rid not in records or implicit:
                    return None
                return (record_name(rid), name, "r" if const or static else "w")
            if cid in free:
                return ("", free[cid], "r")
            return None

        def walk(x, stack):
            stack = stack + [x]
            k = x.get("kind")
            if k in ("VarDecl", "ParmVarDecl"):
                var[x["id"]] = x.get("type", {}).get("qualType", "")
                if k == "VarDecl" and x.get("inner") and (strip(x["inner"][0]) or {}).get("kind") == "LambdaExpr":
                    lambda_of[x["id"]] = strip(x["inner"][0])["id"]
            elif k == "DecompositionDecl":
                for c in x.get("inner") or ():
                    if c.get("kind") == "BindingDecl":
                        var[c["id"]] = x.get("type", {}).get("qualType", "")
            elif k == "LambdaExpr":
                inside.append({"id": x["id"], "line": at.get(x["id"], (None, None))[1], "writes": set(), "to": set()})
                for c in x.get("inner") or ():
                    if c.get("kind") != "CompoundStmt":     # (the body is in the closure's operator() too)
                        walk(c, stack)
                fn["lambdas"].append(inside.pop())
                return
            elif k == "MemberExpr":
                par = stack[-2] if len(stack) > 1 else {}
                base_of_field = par.get("kind") == "MemberExpr" and par.get("inner") and par["inner"][0] is x and \
                    par.get("referencedMemberDecl") in fields
                if x.get("referencedMemberDecl") in fields and not base_of_field:
                    ref, path = chain(x)
                    mode = mode_of(stack, len(stack) - 1)
                    local = ref in var and not refers(var[ref])     # a value of its own: a copy, or one it is making
                    for fid, _ in path:
                        if fid in fields:
                            rec = record_name(fields[fid][0])
                            fn["access"].add((rec, fields[fid][1], mode, local))
                            if mode == "w" and not local:
                                for lam in inside:
                                    lam["writes"].add(rec + "::" + fields[fid][1])
            if k in DEPENDENT or (k in CALLS and x.get("type", {}).get("qualType") == "<dependent type>"):
                par = stack[-2] if len(stack) > 1 else {}
                called = par.get("kind") in CALLS and par.get("inner") and strip(par["inner"][0]) is x
                if not (k in DEPENDENT and called):      # (a call and its callee are one place)
                    fn["unknown"][seen[-1]] += 1
            if k in CALLS:
                callee = callee_of(x)
                if callee:
                    obj = strip(x["inner"][0])
                    ref = chain(obj["inner"][0])[0] if obj.get("kind") == "MemberExpr" and obj.get("inner") else None
                    if ref in var and not refers(var[ref]):     # on a value of its own: no one else's is written
                        callee = callee[:2] + ("r",)
                    fn["calls"].add(callee)
                    if callee[2] == "w":
                        for lam in inside:
                            lam["writes"].add(callee[0] + "::" + callee[1] + "()")
                    for a in (x.get("inner") or ())[1:]:
                        a = strip(a)
                        while a is not None and a.get("kind") == "CXXConstructExpr" and len(a.get("inner") or ()) == 1:
                            a = strip(a["inner"][0])       # (made a std::function on the way)
                        lam = None
                        if a is not None and a.get("kind") == "LambdaExpr":
                            lam = a["id"]
                        elif a is not None and a.get("kind") == "DeclRefExpr":
                            lam = lambda_of.get(a.get("referencedDecl", {}).get("id"))
                        if lam is not None:
                            to = (callee[0] + "::" if callee[0] else "") + callee[1]
                            fn.setdefault("handed", []).append((lam, to))
            if k == "FunctionTemplateDecl":
                seen.append(seen[-1] or len(bodies(x)) > 1)
            for c in x.get("inner") or ():
                walk(c, stack)
            if k == "FunctionTemplateDecl":
                seen.pop()

        for c in n.get("inner") or ():
            if c.get("kind") != "ParmVarDecl":
                walk(c, [n])
            else:
                var[c["id"]] = c.get("type", {}).get("qualType", "")
        handed = defaultdict(set)
        for lam, to in fn.pop("handed", []):
            handed[lam].add(to)
        fn["lambdas"] = [{"line": lam["line"], "writes": sorted(lam["writes"]), "to": sorted(handed.get(lam["id"], ()))}
                         for lam in fn["lambdas"] if lam["writes"]]
        return fn

    out_funcs = []

    def has_body(n):
        return any(c.get("kind") == "CompoundStmt" for c in n.get("inner") or ())

    def visit(n, parents):
        k = n.get("kind")
        if k == "FunctionTemplateDecl":
            # the template as written, then its instantiations: what they touch is the template's
            made = bodies(n)
            if made:
                fn = function(made[0], parents, len(made) > 1)
                for inst in made[1:]:
                    other = function(inst, parents)
                    fn["inst_access"] |= other["access"] | other["inst_access"]
                    fn["inst_calls"] |= other["calls"] | other["inst_calls"]
                    fn["lambdas"] += other["lambdas"]
                out_funcs.append(fn)
            return
        if k in FUNCS:
            if has_body(n) and not n.get("isImplicit"):
                out_funcs.append(function(n, parents))
            return
        for c in n.get("inner") or ():
            visit(c, parents + (n,))

    for o in objs:
        visit(o, ())

    def rel(f):
        if not f:
            return f
        f = os.path.normpath(os.path.join(root, f) if not os.path.isabs(f) else f)
        return os.path.relpath(f, root)

    for r in out_records.values():
        r["file"] = rel(r["file"])
    for f in out_funcs:
        f["file"] = rel(f["file"])
        for key in TOUCHES:
            f[key] = sorted(f[key])
    return {"records": out_records, "functions": out_funcs, "errors": errors,
            "stderr": stderr[-2000:] if errors else ""}


def facts(root=ROOT, jobs=None):
    """protocol/'s records and functions, of every .cpp and of every header (one more file that includes them all)"""
    root = Path(root)
    sources = sorted(str(p.relative_to(root)) for p in (root / "protocol").rglob("*.cpp"))
    headers = sorted(str(p.relative_to(root)) for p in (root / "protocol").rglob("*.h"))
    with tempfile.TemporaryDirectory() as tmp:
        every = Path(tmp) / "every_header.cpp"
        every.write_text("".join(f'#include "{h}"\n' for h in headers))
        todo = [(str(root), s) for s in sources + [str(every)]]
        if jobs == 1:
            parts = [analyse(t) for t in todo]
        else:
            with ProcessPoolExecutor(jobs or min(8, os.cpu_count() or 1)) as ex:
                parts = list(ex.map(analyse, todo))
    records, functions, errors = {}, {}, []
    for (_, path), part in zip(todo, parts, strict=True):
        if part["errors"]:
            errors.append(f"{path}: {part['errors']} errors of clang's\n{part['stderr']}")
        for name, r in part["records"].items():
            if not (r["file"] or "").startswith("protocol/"):
                continue
            cur = records.setdefault(name, {"file": r["file"], "line": r["line"], "fields": [], "methods": []})
            cur["fields"] += [x for x in r["fields"] if x not in cur["fields"]]
            cur["methods"] += [x for x in r["methods"] if x not in cur["methods"]]
        for f in part["functions"]:
            if not (f["file"] or "").startswith("protocol/"):
                continue
            # the same function of several files, and a class template's member with its instantiations, are one:
            # what the instantiations touch is kept apart (inst_access, inst_calls), as a function template's is
            cur = functions.get((f["name"], f["file"], f["line"]))
            if cur is None:
                cur = functions[(f["name"], f["file"], f["line"])] = dict(
                    f, lambdas=[], unknown=[0, 0], instance=False, **{key: set() for key in TOUCHES})
            for key in TOUCHES:
                cur["inst_" + key.removeprefix("inst_") if f["instance"] else key] |= set(map(tuple, f[key]))
            cur["lambdas"] += [x for x in f["lambdas"] if x not in cur["lambdas"]]
            if f["unknown"][1] > cur["unknown"][1] or not sum(cur["unknown"]):     # (instantiated in this file)
                cur["unknown"] = f["unknown"]
            cur["instance"] = cur["instance"] or f["instance"]
    for f in functions.values():
        for key in TOUCHES:
            f[key] = sorted(f[key])
        if f["instance"]:       # a class template's member, instantiated: what it touches was seen there
            f["unknown"] = [0, sum(f["unknown"])]
    # each where clang said: its name is on that line of that file (a location told wrong would move a unit's bounds)
    text = {}

    def on_its_line(file, line, name):
        if file not in text:
            text[file] = (root / file).read_text().splitlines()
        short = name.split("::")[-1].lstrip("~")
        if not line or line > len(text[file]):
            return False
        return short in text[file][line - 1] or short.startswith("operator")

    named = [(r, "class " + name) for name, r in records.items()]
    named += [(f, "function " + f["name"]) for f in functions.values()]
    for x, what in named:
        if not on_its_line(x["file"], x["line"], what.split(" ", 1)[1]):
            errors.append(f"{x['file']}:{x['line']}: {what} is not on that line: the tree's locations read wrong")
    return {"records": records, "functions": list(functions.values()), "errors": errors}


# ---------------------------------------------------------------------------------------------------- the table

class Table:
    def __init__(self, path, text=None):
        self.path = Path(path)
        self.units, self.order = {}, []
        self.claims = {}        # what a unit claims -> the unit
        self.leaving = {}       # a class -> (members at most, what takes its place, the table's line)
        self.only, self.wiring, self.optimize = [], set(), False
        self.owed = {}          # an owed key -> the table's line
        self.bad = []
        self.lines = (self.path.read_text() if text is None else text).splitlines()
        for n, ln in enumerate(self.lines, 1):
            if not ln.strip() or ln.startswith("#"):
                continue
            f = [x.strip() for x in ln.split("\t")]
            kind, f = f[0], [("" if x == "-" else x) for x in f[1:]]
            if kind == "unit" and len(f) == 6:
                self.unit(n, *f)
            elif kind == "leaving" and len(f) == 3 and f[1].isdigit():
                self.leaving[f[0]] = (int(f[1]), f[2], n)
            elif kind == "only" and len(f) == 3 and f[1].split(":")[0] in ("call", "write"):
                self.only.append((f[0], f[1], set(f[2].split())))
            elif kind == "wiring":
                self.wiring |= set(" ".join(f).split())
            elif kind == "optimize" and f in (["on"], ["off"]):
                self.optimize = f == ["on"]
            elif kind == "owed" and len(f) == 5 and f[0] in "123456":
                key = (int(f[0]),) + tuple(x or "-" for x in f[1:])
                if key in self.owed:
                    self.bad.append(f"{self.path.name}:{n}: owed twice")
                self.owed[key] = n
            else:
                self.bad.append(f"{self.path.name}:{n}: not a line of the table: {ln[:80]}")

    def unit(self, n, name, kind, has, cells, reads, writes):
        kinds = set(kind.split("+"))
        if name in self.units or not kinds <= KINDS or self.folder(name) not in FOLDERS:
            self.bad.append(f"{self.path.name}:{n}: unit {name}: named twice, of no folder, or of no kind ({kind})")
            return
        if self.order and FOLDERS.index(self.folder(name)) < FOLDERS.index(self.folder(self.order[-1])):
            self.bad.append(f"{self.path.name}:{n}: unit {name} comes after one of a folder above its own")
        u = {"kinds": kinds, "cells": cells, "line": n, "has": has.split(), "all": [False, False], "may": [{}, {}]}
        for col, cell in enumerate((reads, writes)):
            for m in re.finditer(r"(\*|[\w/]+)(?:\(([^)]*)\))?", cell):
                if m.group(1) == "*":
                    u["all"][col] = True
                else:
                    u["may"][col][m.group(1)] = set(filter(None, re.split(r"[,\s]+", m.group(2) or "")))
        for c in u["has"]:
            if c in self.claims:
                self.bad.append(f"{self.path.name}:{n}: {c} is claimed by {self.claims[c]} and by {name}")
            self.claims[c] = name
        self.units[name] = u
        self.order.append(name)

    @staticmethod
    def folder(unit):
        return unit.rsplit("/", 1)[0] if "/" in unit else ""

    def open(self, unit):
        return self.folder(unit) in OPEN_FOLDERS or self.units[unit]["kinds"] <= OPEN_KINDS

    def owns(self, unit):
        return bool(self.units[unit]["kinds"] & OWN_KINDS)

    def may(self, u, v, member, write):
        """None if unit u may touch that member of unit v (write: as one who writes it), else what is missing"""
        if u == v or self.open(v):
            return None
        cols = (1,) if write else (0, 1)
        if any(self.units[u]["all"][c] for c in cols):
            return None
        listed = [self.units[u]["may"][c][v] for c in cols if v in self.units[u]["may"][c]]
        if not listed:
            return f"{v} is not in its {'writes' if write else 'reads'}"
        if self.folder(u) != self.folder(v) and not any(member in m for m in listed):
            return f"{member} of {v}, a unit of another folder, is not listed in its {'writes' if write else 'reads'}"
        return None

    def unused(self, touched):
        """the members listed of a unit in another folder that nothing of the unit touches any more: (unit, column, the
        other unit, member)"""
        for name, u in self.units.items():
            for col in (0, 1):
                for v, members in u["may"][col].items():
                    got = touched.get(name, {}).get(v, [set(), set()])
                    for m in sorted(members - (got[0] | got[1])):
                        yield name, col, v, m

    def counts(self):
        """what is owed: the classes leaving, then the owed lines of each check"""
        return [len(self.leaving)] + [sum(1 for k in self.owed if k[0] == c) for c in range(1, 7)]

    def owed_lines(self):
        return {"leaving\t" + cls for cls in self.leaving} | {"owed\t" + "\t".join(map(str, k)) for k in self.owed}

    def pruned(self, no_more):
        """the table's text without what holds no more: (what, which) as check() finds them"""
        lines, drop = list(self.lines), set()

        def edit(n, col, how):
            f = lines[n - 1].split("\t")
            f[col] = how(f[col]) or "-"
            lines[n - 1] = "\t".join(f)

        for what, which in no_more:
            if what == "owed":
                drop.add(self.owed[which])
            elif what == "gone":
                drop.add(self.leaving[which][2])
            elif what == "fewer":
                edit(self.leaving[which[0]][2], 2, lambda _, now=which[1]: str(now))
            elif what == "claim":
                unit, claim = which
                edit(self.units[unit]["line"], 3, lambda has, c=claim: " ".join(w for w in has.split() if w != c))
            elif what == "member":
                unit, col, v, member = which

                def without(cell, v=v, member=member):
                    def listed(m):
                        left = [x for x in re.split(r"[,\s]+", m.group(1)) if x and x != member]
                        return f"{v}({','.join(left)})"
                    return re.sub(r"(?<![\w/])" + re.escape(v) + r"\(([^)]*)\)", listed, cell)
                edit(self.units[unit]["line"], 5 + col, without)
        return "".join(ln + "\n" for n, ln in enumerate(lines, 1) if n not in drop)


def stem(file):
    return re.sub(r"\.(h|cpp)$", "", file[len("protocol/"):])


class Units:
    """The facts read against the table: whose each class, field, method and free function is; what breaks a check"""

    def __init__(self, table, fx):
        self.t, self.records, self.functions = table, fx["records"], fx["functions"]
        self.found = defaultdict(list)     # a key -> where it is, for whoever reads the output
        self.used_claims, self.notes, self.above = set(), [], set()
        self.free_units = defaultdict(set)
        for f in self.functions:
            if not f["class"]:
                self.free_units[f["name"]].add(self.unit_of_function(f))

    def claimed(self, name):
        if name in self.t.claims:
            self.used_claims.add(name)
            return self.t.claims[name]
        return None

    def unit_of_member(self, record, member=None):
        """the unit of a class's member (None: the class's own), `!Class` of a leaving class's, None if no unit's"""
        parts = record.split("::")
        outward = ["::".join(parts[:i]) for i in range(len(parts), 0, -1)]
        for name in ([record + "::" + member] if member else []) + outward:
            if u := self.claimed(name):
                return u
        if parts[0] in self.t.leaving:
            return "!" + parts[0]
        r = self.records.get(record) or self.records.get(parts[0])
        s = stem(r["file"]) if r else None
        return s if s in self.t.units else None

    def unit_of_function(self, f):
        if f["class"]:
            return self.unit_of_member(f["class"], f["name"].split("::")[-1])
        s = stem(f["file"])
        return self.claimed(s + ":" + f["name"]) or (s if s in self.t.units else None)

    def touched(self, f, u):
        """What f, of unit u, touches of other units: (the unit, the class, the member, written, a field or a call).
        What an instantiation of a template touches of a unit above the template's own came with its arguments, from
        whoever instantiated it (the template can name no unit above): not counted against the template, and said
        among what is not seen (self.above)"""
        order = self.t.order
        for inst in ("", "inst_"):
            def counted(v, what, inst=inst):
                if v is None or v == u:
                    return False
                if inst and u in order and v in order and order.index(v) > order.index(u):
                    self.above.add(f"{f['file']}:{f['line']}: {f['name']}: {what}, of {v}")
                    return False
                return True
            for rec, field, mode, local in f[inst + "access"]:
                v = self.unit_of_member(rec, field)
                if counted(v, rec + "::" + field):
                    yield v, rec, field, mode == "w" and not local, True
            for cls, name, mode in f[inst + "calls"]:
                for v in ({self.unit_of_member(cls, name)} if cls else self.free_units.get(name, set())):
                    if counted(v, (cls + "::" if cls else "") + name):
                        yield v, cls, name, mode == "w", False

    def note(self, key, where):
        self.found[key].append(where)

    def run(self):
        t = self.t
        # 1: every class and every file's free functions a unit's
        for name, r in self.records.items():
            if self.unit_of_member(name) is None:
                self.note((1, name, "-", "-", "-"), f"{r['file']}:{r['line']}: class {name} is no unit's")
        for f in self.functions:
            u = self.unit_of_function(f)
            if u is None and not f["class"]:
                self.note((1, stem(f["file"]) + ":" + f["name"], "-", "-", "-"),
                          f"{f['file']}:{f['line']}: function {f['name']} is no unit's")
            if u is None or u.startswith("!"):
                continue
            # 2, 3: what it touches
            short = f["name"].split("::")[-1]
            where = f"{f['file']}:{f['line']}: {f['name']}"
            for v, cls, member, write, field in self.touched(f, u):
                if v.startswith("!"):
                    continue
                if field and write and t.owns(v):
                    self.note((2, u, short, v, member), f"{where} writes {cls}::{member}, a field of {v}")
                elif field and (why := t.may(u, v, member, False)):
                    self.note((3, u, short, v, member), f"{where} touches {cls}::{member}: {why}")
                elif not field and (why := t.may(u, v, member, write)):
                    self.note((3, u, short, v, member), f"{where} calls {cls + '::' if cls else ''}{member}: {why}")
        self.references()
        self.decisions()
        return self

    def pointees(self, record, type_):
        """the classes a field's type refers to: (class, through a const)"""
        for m in re.finditer(r"(const\s+)?((?:protocol::)?[A-Za-z_]\w*(?:::\w+)*)(\s+const)?\s*[*&]", type_):
            name = m.group(2).removeprefix("protocol::")
            for cand in (name, record + "::" + name, record.split("::")[0] + "::" + name):
                if cand in self.records:
                    yield cand, bool(m.group(1) or m.group(3))
                    break

    def references(self):
        """4: no bundle of references; a reference kept is to a unit listed, const if only read, and before"""
        t = self.t
        for name, r in self.records.items():
            u = self.unit_of_member(name)
            if u is None or u.startswith("!") or not r["fields"]:
                continue
            others = False
            for fld in r["fields"]:
                for cls, const in self.pointees(name, fld["type"]) if refers(fld["type"]) or "*" in fld["type"] else ():
                    v = self.unit_of_member(cls)
                    if v is None or v.startswith("!") or v == u or t.open(v):
                        continue
                    others = True
                    where = f"{r['file']}:{r['line']}: {name}::{fld['name']} ({fld['type']})"
                    listed = [c for c in (0, 1) if t.units[u]["all"][c] or v in t.units[u]["may"][c]]
                    key = (4, u, name + "::" + fld["name"], v)
                    if not listed:
                        self.note(key + ("not-listed",), f"{where}: {v} is not in {u}'s reads or writes")
                    elif listed == [0] and not const:
                        self.note(key + ("not-const",), f"{where}: {v} is in {u}'s reads alone, and this is not const")
                    if t.order.index(v) > t.order.index(u):
                        self.note(key + ("not-before",), f"{where}: {v} comes after {u}")
            own = [fld for fld in r["fields"] if not (refers(fld["type"]) or fld["type"].startswith("const "))]
            if others and not own:
                self.note((4, name, "-", "-", "bundle"), f"{r['file']}:{r['line']}: class {name}: every field const or "
                          "a reference, one to another unit's state: a bundle of references")

    def decisions(self):
        """5: what a decision does that nothing takes back, in the place named alone; 6: the optimizations' line"""
        t = self.t
        for decision, action, places in t.only:
            how, what = action.split(":", 1)
            cls, _, member = what.rpartition("::")
            seen = False
            for f in self.functions:
                if how == "call":
                    does = any(c == cls and n == member for c, n, _ in f["calls"] + f["inst_calls"])
                else:
                    does = any(r == cls and fl == member and m == "w" and not local
                               for r, fl, m, local in f["access"] + f["inst_access"])
                seen = seen or does
                makes = how == "write" and f["name"] == cls + "::" + cls.split("::")[-1]     # (its constructor)
                if does and f["name"] not in places and not makes:
                    self.note((5, decision, f["name"], action, "-"), f"{f['file']}:{f['line']}: {f['name']} does "
                              f"{action}, which {decision} has in {' '.join(sorted(places))} alone")
            if not seen:
                self.notes.append(f"{t.path.name}: only {decision}: no function does {action} (yet, or no more)")
        six = []
        for rel, text in self.sources():
            if Table.folder(stem(rel)) in CORE and '#include "protocol/optimize/' in text:
                six.append(((6, "include", rel, "-", "-"), f"{rel}: the core includes protocol/optimize/"))
        for name, r in self.records.items():
            if Table.folder(stem(r["file"])) != "optimize":
                continue
            for fld in r["fields"]:
                for cls, const in self.pointees(name, fld["type"]):
                    if not const and Table.folder(stem(self.records[cls]["file"])) in CORE:
                        six.append(((6, "reference", name + "::" + fld["name"], cls, "-"), f"{r['file']}:{r['line']}: "
                                    f"{name}::{fld['name']}: an optimization's reference to the core's {cls}, not "
                                    "const"))
        for f in self.functions:
            for rec, field, _, _ in f["access"] + f["inst_access"]:
                if rec == "Switches" and f["name"] not in t.wiring and f["class"] != "Switches":
                    six.append(((6, "switch", f["name"], field, "-"),
                                f"{f['file']}:{f['line']}: {f['name']} reads the switch {field}: only the wiring does"))
        if t.optimize:
            for key, where in six:
                self.note(key, where)
        self.six_off = len({k for k, _ in six}) if not t.optimize else None

    def sources(self):
        root = self.t.path.parent.parent
        for path in sorted((root / "protocol").rglob("*")):
            if path.suffix in (".h", ".cpp"):
                yield str(path.relative_to(root)), path.read_text()

    def members_of_leaving(self, cls):
        """a leaving class's fields and methods, nested classes' too, that no unit claims"""
        n = 0
        for name, r in self.records.items():
            if name.split("::")[0] == cls:
                n += sum(1 for x in r["fields"] if self.unit_of_member(name, x["name"]) == "!" + cls)
                n += sum(1 for x in r["methods"] if self.unit_of_member(name, x) == "!" + cls)
        return n

    def sizes(self):
        out = []
        node = self.records.get("Node")
        if node and (len(node["fields"]) > 20 or len(node["methods"]) > 30):
            out.append(f"Node: {len(node['fields'])} fields, {len(node['methods'])} methods")
        for name, r in self.records.items():
            if self.unit_of_member(name) in ("exchange/asking", "exchange/giving") and len(r["fields"]) > 12:
                out.append(f"{name}: {len(r['fields'])} fields")
        for rel, text in self.sources():
            if stem(rel) not in ("base/graph", "transport/datagram") and (n := len(text.splitlines())) > 400:
                out.append(f"{rel}: {n} lines")
        return out

    def blind(self):
        """where the tool does not see: (calls of a target not known, in templates and generic lambdas never
        instantiated; in those instantiated; callbacks that write, handed to another unit; fields that keep a callback;
        what a template's instantiation touches of a unit above), each with where"""
        never, made, handed, kept = [], [], [], []
        for f in self.functions:
            for lst, n in zip((never, made), f["unknown"], strict=True):
                if n:
                    lst.append(f"{f['file']}:{f['line']}: {f['name']}: {n}")
            u = self.unit_of_function(f)
            for lam in f["lambdas"]:
                to = set()
                for callee in lam["to"]:
                    cls, _, name = callee.rpartition("::")
                    vs = {self.unit_of_member(cls, name)} if cls else self.free_units.get(name, set())
                    to |= {f"{callee} ({v})" for v in vs if v != u}
                if to:
                    writes = ", ".join(lam["writes"][:4]) + (" ..." if len(lam["writes"]) > 4 else "")
                    handed.append(f"{f['file']}:{lam['line']}: {f['name']}: a lambda that writes {writes}, run by "
                                  + ", ".join(sorted(to)))
        for name, r in self.records.items():
            kept += [f"{r['file']}:{r['line']}: {name}::{x['name']}" for x in r["fields"]
                     if "std::function" in x["type"]]
        return never, made, handed, kept, sorted(self.above)

    def touches(self):
        out = defaultdict(lambda: defaultdict(lambda: [set(), set()]))
        for f in self.functions:
            u = self.unit_of_function(f)
            if u is None:
                continue
            for v, _, member, write, _ in self.touched(f, u):
                out[u][v][write].add(member)
        return out


def said_counts(c, six=None):
    return (f"owed {sum(c)}: {c[0]} classes leaving, check 1: {c[1]}, 2: {c[2]}, 3: {c[3]}, 4: {c[4]}, 5: {c[5]}, "
            f"6: {c[6] if six is None else six}")


def check(root=ROOT, table=None, jobs=None, prune=False, fx=None):
    """(exit code, lines to say, the Units)"""
    root = Path(root)
    t = Table(table or root / "tests" / "units.tsv")
    fx = fx or facts(root, jobs)
    if fx["errors"]:
        return 2, fx["errors"] + ["units: the facts could not be read"], None
    u = Units(t, fx).run()
    at = t.path.name
    wrong = list(t.bad)         # the table's own
    new, no_more = [], []       # what the code does and is not owed; what the table lists and holds no more
    names = set(u.records) | {r + "::" + x["name"] for r, rec in u.records.items() for x in rec["fields"]} | \
        {r + "::" + m for r, rec in u.records.items() for m in rec["methods"]} | \
        {stem(f["file"]) + ":" + f["name"] for f in u.functions if not f["class"]}
    for c, unit in t.claims.items():
        if c not in names:
            no_more.append(("claim", (unit, c), f"{at}:{t.units[unit]['line']}: unit {unit} claims {c}, which is not "
                            "there (gone, or in the unit's own file now)"))
    for name, row in t.units.items():
        wrong += [f"{at}:{row['line']}: unit {name} names {v} in its reads or writes, which is no unit"
                  for col in (0, 1) for v in row["may"][col] if v not in t.units]
    for unit, col, v, m in t.unused(u.touches()):
        if v in t.units:
            line, word = t.units[unit]["line"], ("reads", "writes")[col]
            no_more.append(("member", (unit, col, v, m),
                            f"{at}:{line}: unit {unit} lists {m} of {v} in its {word} and touches it no more"))
    for cls, (most, _, n) in t.leaving.items():
        if cls not in u.records:
            no_more.append(("gone", cls, f"{at}:{n}: {cls} is listed as leaving and is gone"))
        elif (now := u.members_of_leaving(cls)) < most:
            no_more.append(("fewer", (cls, now),
                            f"{at}:{n}: {cls}, leaving, has {now} members no unit claims, not {most}"))
        elif now > most:
            new.append(f"NEW: {at}:{n}: {cls}, leaving, has {now} members no unit claims, not {most}: it may not grow. "
                       "Put what was added where it is to be, or have its unit claim it")
    found, owed = set(u.found), set(t.owed)
    for key in sorted(owed - found):
        no_more.append(("owed", key, f"{at}:{t.owed[key]}: owed no more: " + " ".join(map(str, key))))
    if prune and no_more:
        t.path.write_text(t.pruned([x[:2] for x in no_more]))
        rc, say, u = check(root, t.path, jobs, False, fx)
        head = [f"taken out: {msg}" for _, _, msg in no_more]
        return rc, head + [f"pruned: {len(no_more)} things that hold no more taken out of {at}, nothing added"] + say, u
    say = [f"owed: {u.found[key][0]}" for key in sorted(found & owed)]
    for key in sorted(found - owed):
        line = "owed\t" + "\t".join(map(str, key))
        new.append(f"NEW, check {key[0]} ({CHECKS[key[0]]}): {u.found[key][0]}\n"
                   f"    (were it owed before under another name, its line would be: {line})")
    to_come = [name for name in t.order if name not in {stem(r["file"]) for r in u.records.values()} |
               {stem(f["file"]) for f in u.functions} and not any(t.claims.get(c) == name for c in u.used_claims)]
    never, made, handed, kept, above = u.blind()
    say += u.notes
    calls = [sum(int(x.rsplit(": ", 1)[1]) for x in lst) for lst in (never, made)]
    say.append(f"not seen: {calls[0]} calls of a target not known, in {len(never)} functions' templates and generic "
               f"lambdas never instantiated in protocol/ ({calls[1]} more in {len(made)} with ones instantiated: seen "
               f"through those); {len(handed)} callbacks that write, run by another unit; {len(kept)} fields that keep "
               f"a callback; {len(above)} touches of a unit above by a template's instantiation (its arguments': no "
               "one's)")
    sizes = u.sizes()
    say.append(f"sizes (said, not checked: {SIZES}): " + ("; ".join(sizes) or "none over"))
    if to_come:
        say.append(f"units to come ({len(to_come)}): " + " ".join(to_come))
    if new or no_more or wrong:
        say += new + [f"NO MORE: {msg}" for _, _, msg in no_more] + [f"TABLE: {msg}" for msg in wrong] + [HELP]
        return 1, say + [f"units: not as the table has it: {len(new)} new, {len(no_more)} that hold no more (--prune "
                         f"takes them out), {len(wrong)} of the table's own"], u
    six = None if t.optimize else f"off, {u.six_off} it would find"
    return 0, say + [f"units: {len(t.units)} units, {len(u.records)} classes, {len(u.functions)} functions; "
                     + said_counts(t.counts(), six)], u


def summary(root=ROOT, rev="HEAD"):
    """one line of the table alone: what is owed, and against the table at rev what was taken out and what added"""
    root = Path(root)
    t = Table(root / "tests" / "units.tsv")
    say = ["units: " + said_counts(t.counts())]
    r = subprocess.run(["git", "show", f"{rev}:tests/units.tsv"], capture_output=True, text=True, cwd=root)
    if r.returncode != 0:
        say[0] += f"; no table at {rev} to hold it against"
    else:
        was = Table(t.path, r.stdout)
        added = sorted(t.owed_lines() - was.owed_lines())
        out = len(was.owed_lines() - t.owed_lines())
        say[0] += f"; against {rev} ({sum(was.counts())}): {out} taken out, {len(added)} added"
        say += [f"    added: {ln}" for ln in added]
    return say


def main():
    args = sys.argv[1:]
    if "--summary" in args:
        rev = args[args.index("--summary") + 1:][:1]
        print("\n".join(summary(ROOT, *rev)))
        return
    jobs = int(args[args.index("-j") + 1]) if "-j" in args else None
    fx = facts(ROOT, jobs)
    if "--facts" in args:
        Path(args[args.index("--facts") + 1]).write_text(json.dumps(fx))
    rc, say, u = check(ROOT, jobs=jobs, prune="--prune" in args, fx=fx)
    if u and "--touches" in args:
        for a, of in sorted(u.touches().items()):
            for b, (reads, writes) in sorted(of.items()):
                said = [",".join(sorted(x)) or "-" for x in (reads, writes)]
                print(f"touches\t{a}\t{b}\treads {said[0]}\twrites {said[1]}")
    if u and "--blind" in args:
        kinds = ("template never instantiated", "template instantiated", "callback run by another unit",
                 "field that keeps a callback", "a unit above touched by a template's instantiation")
        for what, lst in zip(kinds, u.blind(), strict=True):
            for x in lst:
                print(f"blind\t{what}\t{x}")
    for ln in say:
        print(ln)
    sys.exit(rc)


if __name__ == "__main__":
    main()
