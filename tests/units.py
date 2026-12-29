"""Checks which functions of protocol/ touch which fields, against the table of its units (tests/units.tsv).

A unit is a file, x.h and x.cpp, with its classes and free functions. The table gives each unit its kind, and the units
it reads and writes. What a function touches is read from clang's syntax tree: every field it reads or writes, and every
method and free function it calls. A field reached through a reference is seen where the field is named.

  tests/units.py            exit 0 if what breaks a check is exactly what the table lists as owed; 1 if not, with each
                            difference and what to do about it; 2 if the code could not be read
  tests/units.py --prune    first takes out of the table what does not hold, and prints each. It adds nothing
  tests/units.py --summary [REV]
                            only counts what the table lists as owed, and compares it with the table at REV (HEAD)
  options: --touches (also prints the members each unit touches of each other unit), --blind (also prints each place
  that the tool does not see into), -j N (clang processes at once), --facts FILE (writes what was read, as JSON)

The checks:
  1  every class and free function belongs to a unit, or to a class listed as leaving
  2  a field of a unit that keeps state is written only by that unit's functions
  3  what a function touches of another unit is in its unit's reads or writes, and a method that is not const is in the
     writes. Of a unit in another folder, the member is listed too. Open units need no listing
  4  no class is a bundle of references: every field const or a reference, and one of them to another unit that is not
     open. A reference that a unit keeps is to a unit in its reads or writes that comes before it in the table, and it
     is const if that unit is only in the reads
  5  an action with an `only` line is done only in the functions named there
  6  the core (CORE) does not include protocol/optimize/, no class there keeps a reference to a class of the core that
     is not const, and only the wiring functions read a switch. It fails only if the table says `optimize on`

The table's lines are tab-separated, `-` for nothing. The units come in the order of the layers, the lowest first.
  unit      name, kind, has, cells, reads, writes
            name: the unit's file under protocol/, without the extension
            kind: one of these, or several joined by `+`. value, interface, mechanism: open, any unit may use it, as
            is every unit of base/ and io/. state, kept, part, right-of-the-line: it keeps state. rule: functions
            has: what it claims of other files, as `Class`, `Class::member` or `file:function`
            cells: the parts of the protocol it is the place of. Not checked
            reads, writes: units, or `*` for every unit. One in another folder comes with the members touched, as in
            `serving/log(put,reach)`
  leaving   class, number, what takes its place: a class that is to go, owed as a whole. It may have at most that number
            of fields and methods that no unit claims
  only      decision, action, functions. The action is `call:Class::method`, `call:function` or `write:Class::field`
  wiring    the functions that may read a switch
  optimize  `on` or `off`
  owed      check, then the four names the tool prints for it: something the code does against the table and may do for
            the time being. One that the code does not do fails the check, so the list only shrinks

What the tool does not see is counted in its output: calls in templates and generic lambdas never instantiated in
protocol/; what a callback does when another unit runs it, which counts for the unit that wrote it; and what a
template touches of a later unit through its arguments, which counts for no unit.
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
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent.parent
FOLDERS = ("base", "io", "transport", "membership", "serving", "exchange", "optimize", "requester", "node", "")
OPEN_FOLDERS = ("base", "io")
OPEN_KINDS = {"value", "interface", "mechanism"}
OWN_KINDS = {"state", "kept", "part", "right-of-the-line"}
KINDS = OPEN_KINDS | OWN_KINDS | {"rule"}
CORE = ("base", "io", "transport", "membership", "serving", "exchange")
SIZES = "the node's fields over 20, its methods over 30; the asking and the giving part's fields over 12"

CHECKS = {
    1: "a class or a function that is no unit's",
    2: "a field written from outside its unit",
    3: "a touch of another unit that its own unit's row does not allow",
    4: "a bundle of references, or a reference kept that the table does not allow",
    5: "what a decision does that nothing takes back, outside its one place",
    6: "the line between the core and the optimizations crossed",
}
HELP = """What to do, by how a line above begins:
  NEW       The code does something the table forbids, and it is not owed. Change the code. If it is the table that is
            wrong, change that unit's row in tests/units.tsv (what it has, reads or writes): a line of the table changed
            is what a reviewer looks at. Only where the same debt was owed before under another name (a function or a
            field renamed) write the owed line shown and take the old one out. The owed list never grows.
  NO MORE   The table lists what holds no more. `python3 tests/units.py --prune` takes every such thing out of
            tests/units.tsv and adds nothing.
  TABLE     The table itself cannot be read there, or names what does not exist."""

CASTS = {
    "ImplicitCastExpr",
    "ParenExpr",
    "MaterializeTemporaryExpr",
    "CXXBindTemporaryExpr",
    "ExprWithCleanups",
    "CXXFunctionalCastExpr",
    "CStyleCastExpr",
    "CXXStaticCastExpr",
    "ConstantExpr",
    "CXXConstCastExpr",
    "FullExpr",
    "CXXDefaultArgExpr",
}
# a class and a class template's instantiations
RECORDS = ("CXXRecordDecl", "ClassTemplateSpecializationDecl", "ClassTemplatePartialSpecializationDecl")
FUNCS = ("FunctionDecl", "CXXMethodDecl", "CXXConstructorDecl", "CXXDestructorDecl", "CXXConversionDecl")
TOUCHES = ("access", "calls", "inst_access", "inst_calls")
CALLS = ("CallExpr", "CXXMemberCallExpr", "CXXOperatorCallExpr")
# functions of the standard library that count as only reading their arguments
TAKES_TO_READ = {
    "format",
    "print",
    "println",
    "emplace",
    "emplace_back",
    "emplace_front",
    "try_emplace",
    "make_pair",
    "make_tuple",
    "make_optional",
    "min",
    "max",
    "forward",
}
DEPENDENT = ("CXXDependentScopeMemberExpr", "UnresolvedMemberExpr", "UnresolvedLookupExpr", "DependentScopeDeclRefExpr")


# ---------------------------------------------------------------------------------------------------- the facts


def dump(root, path):
    """The declarations of namespace protocol in clang's syntax tree of one file: the JSON objects, the number of errors
    and what clang printed."""
    r = subprocess.run(
        [
            "clang++",
            "-std=c++23",
            "-fsyntax-only",
            "-I.",
            "-Ithird_party/llama.cpp/ggml/include",
            "-Ithird_party/llama.cpp/include",
            "-Xclang",
            "-ast-dump=json",
            "-Xclang",
            "-ast-dump-filter=protocol",
            path,
        ],
        capture_output=True,
        text=True,
        cwd=root,
    )
    dec, i, objs, out = json.JSONDecoder(), 0, [], r.stdout
    while i < len(out):
        if out[i].isspace():
            i += 1
        elif out[i] != "{":  # a "Dumping ...:" line between the objects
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
    """Whether a type is an lvalue reference or a pointer."""
    t = t.strip()
    return not t.endswith("&&") and (t.endswith("&") or t.endswith("*"))


def refers_mutably(t):
    t = t.strip()
    if not refers(t):
        return False
    base = t[:-1].strip()
    return not (base.startswith("const ") or base.endswith(" const"))


class Field(NamedTuple):
    record: str  # its record's id
    name: str
    type: str


class Method(NamedTuple):
    record: str  # its record's id
    name: str
    const: bool
    static: bool
    implicit: bool


def leaves_its_object(method):
    """Whether a method is const, or the object it names as its first parameter is (this const Self &self)."""
    if re.search(r"\)\s*const\b", method.get("type", {}).get("qualType", "")):
        return True
    return any(c.get("explicitObjectParameter") and is_const(c) for c in method.get("inner") or ())


def named_outer(parents):
    for p in reversed(parents):
        if p.get("kind") in RECORDS and p.get("name"):
            return p["id"]
    return None


def in_closure(parents):
    """Whether a member is a lambda's own: its class has no name. It counts for the function around the lambda."""
    return bool(parents) and parents[-1].get("kind") in RECORDS and not parents[-1].get("name")


def plain(name):
    """A function's name without template arguments, which a class template's constructor has in its name."""
    return name if name.startswith("operator") else re.sub(r"<.*>$", "", name)


class Declarations:
    """What one file declares: its records, their fields and methods, and the free functions, by clang's ids."""

    def __init__(self, objs):
        self.at = {}  # a declaration's id -> (file, line)
        self.records, self.outer_of = {}, {}
        self.fields = {}  # a field's id -> Field
        self.methods = {}  # a method's id -> Method
        self.free = {}  # a free function's id -> name
        self._file = self._line = None
        for o in objs:
            self._index(o, ())

    def _track(self, n):
        """The file and first line of a node. clang leaves out a file or line equal to the last one printed, so each
        node must pass here, in order."""
        line = None
        for key in ("loc", "range"):
            v = n.get(key)
            if not isinstance(v, dict):
                continue
            for loc in [v] if key == "loc" else [v.get("begin", {}), v.get("end", {})]:
                for part in [loc.get("spellingLoc"), loc.get("expansionLoc")] if "expansionLoc" in loc else [loc]:
                    if isinstance(part, dict):
                        self._file, self._line = part.get("file", self._file), part.get("line", self._line)
                if line is None and (key == "loc" or "loc" not in n) and loc:
                    line = self._line
        return self._file, line

    def _index(self, n, parents):
        place = self._track(n)
        k = n.get("kind")
        if k in FUNCS or k in RECORDS or k == "LambdaExpr":
            self.at[n["id"]] = place
        if k in RECORDS and n.get("name"):
            if n.get("completeDefinition"):
                self.records[n["id"]] = {"name": n["name"]}
                self.outer_of[n["id"]] = named_outer(parents)
            else:
                self.records.setdefault(n["id"], {"name": n["name"], "forward": True})
                self.outer_of.setdefault(n["id"], named_outer(parents))
        elif k == "FieldDecl" and named_outer(parents) and n.get("name") and not in_closure(parents):
            self.fields[n["id"]] = Field(named_outer(parents), n["name"], n.get("type", {}).get("qualType", ""))
        elif k == "FunctionDecl":
            self.free[n["id"]] = n.get("name", "?")
        elif k in FUNCS and not in_closure(parents):
            self.methods[n["id"]] = Method(
                record=named_outer(parents) or n.get("parentDeclContextId"),
                name=plain(n.get("name", "?")),
                const=leaves_its_object(n),
                static=n.get("storageClass") == "static",
                implicit=bool(n.get("isImplicit")),
            )
        for c in n.get("inner") or ():
            self._index(c, parents + (n,))

    def place(self, declaration):
        return self.at.get(declaration, (None, None))

    def record_name(self, rid):
        chain = []
        while rid in self.records:
            chain.insert(0, self.records[rid]["name"])
            rid = self.outer_of.get(rid)
        return "::".join(chain)

    def by_name(self):
        """Each record that is defined here: where, its fields and the methods that are written."""
        whole = {}  # a record's name -> the id of its complete definition
        for rid, r in self.records.items():
            if not r.get("forward"):
                whole.setdefault(self.record_name(rid), rid)
        found = {}
        for name, rid in whole.items():
            file, line = self.place(rid)
            found[name] = {"file": file, "line": line, "fields": [], "methods": []}
        for field in self.fields.values():
            r = found.get(self.record_name(field.record))
            if r is not None and all(x["name"] != field.name for x in r["fields"]):
                r["fields"].append({"name": field.name, "type": field.type})
        for method in self.methods.values():
            r = found.get(self.record_name(method.record))
            if r is not None and not method.implicit and method.name not in r["methods"]:
                r["methods"].append(method.name)
        return found


def chain(e):
    """The declaration that a chain of members starts from (None for `this` and other expressions), and the ids of the
    members in the order they are written."""
    e, path = strip(e), []
    while e is not None and e.get("kind") == "MemberExpr":
        path.insert(0, e.get("referencedMemberDecl"))
        e = strip(e["inner"][0]) if e.get("inner") else None
    if e is not None and e.get("kind") == "DeclRefExpr":
        return e.get("referencedDecl", {}).get("id"), path
    return None, path


def is_const(e):
    t = (e or {}).get("type", {}).get("qualType", "")
    return t.startswith("const ") or t.endswith(" const") or re.search(r"\bconst\s*[*&]\s*$", t) is not None


def converted_from(e):
    """The expression that one is made from by casts and one-argument constructors, as a lambda made a std::function."""
    e = strip(e)
    while e is not None and e.get("kind") == "CXXConstructExpr" and len(e.get("inner") or ()) == 1:
        e = strip(e["inner"][0])
    return e or {}


class Function:
    """What one function touches and calls. `made`: it is a template with instantiations, where the targets of its
    calls are known."""

    def __init__(self, declared, n, parents, made=False):
        self.declared = declared
        rid = named_outer(parents) or (n.get("parentDeclContextId") if n.get("kind") != "FunctionDecl" else None)
        self.cls = declared.record_name(rid) if rid in declared.records else None
        self.name = (self.cls + "::" if self.cls else "") + plain(n.get("name", "?"))
        self.file, self.line = declared.place(n["id"])
        self.is_instance = any(p.get("kind") in RECORDS[1:] for p in parents)
        self.returns = n.get("type", {}).get("qualType", "").split("(")[0]
        self.touched = {key: set() for key in TOUCHES}
        self.unknown = [0, 0]
        self.var = {}  # a parameter's, a local's or a binding's id -> its type
        self.lambda_of = {}  # a local's id -> the lambda it is
        self.lambdas = []
        self.inside = []  # the lambdas the walk is in
        self.handed = defaultdict(set)  # a lambda's id -> the functions it is handed to
        self.seen = [made]  # whether there are instantiations: of the function, then of each template the walk is in
        for c in n.get("inner") or ():
            if c.get("kind") == "ParmVarDecl":
                self.var[c["id"]] = c.get("type", {}).get("qualType", "")
            else:
                self._walk(c, [n])

    def _mode_of(self, stack):
        """Whether the last expression of the stack is read ("r") or written ("w"), by the expressions around it. clang
        marks a read: the value is taken (LValueToRValue) or the object is bound as const (a NoOp cast to a const
        type). Without such a mark, an object that is not const counts as written where a method is called on it,
        a function of protocol/ takes it, a reference is bound to it or something is assigned to it."""
        for j in range(len(stack) - 1, 0, -1):
            par, k = stack[j - 1], stack[j - 1].get("kind")
            if k == "ImplicitCastExpr":
                if par.get("castKind") == "LValueToRValue" or (par.get("castKind") == "NoOp" and is_const(par)):
                    return "r"
            elif k == "MemberExpr" and par.get("inner") and par["inner"][0] is stack[j]:
                if par.get("referencedMemberDecl") not in self.declared.fields:  # the object of a method call
                    return "r" if is_const(stack[j]) else "w"
            elif k in ("BinaryOperator", "CompoundAssignOperator"):
                assigns = par.get("opcode") == "=" or k == "CompoundAssignOperator"
                return "w" if par["inner"][0] is stack[j] and assigns else "r"
            elif k == "UnaryOperator":
                if par.get("opcode") != "&":  # an address counts by what is done with it
                    return "w" if par.get("opcode") in ("++", "--") else "r"
            elif k in CALLS:
                return self._mode_of_argument(par, stack[j])
            elif k in ("CXXConstructExpr", "InitListExpr", "CXXTemporaryObjectExpr"):
                ctor = par.get("ctorType", {}).get("qualType", "")
                takes = k == "CXXConstructExpr" and "&" in ctor and "const" not in ctor
                return "w" if takes and not is_const(stack[j]) else "r"
            elif k == "VarDecl":
                t = par.get("type", {}).get("qualType", "")
                loops = j >= 2 and stack[j - 2].get("kind") == "CXXForRangeStmt"
                if par.get("name", "").startswith("__range") and loops:  # by the loop's own variable
                    loop = [
                        c
                        for c in stack[j - 2].get("inner") or ()
                        if not c.get("name", "").startswith("__") and c.get("kind") in ("VarDecl", "DecompositionDecl")
                    ]
                    t = loop[-1].get("type", {}).get("qualType", "") if loop else ""
                return "w" if refers_mutably(t) else "r"
            elif k == "ReturnStmt":
                return "w" if refers_mutably(self.returns) else "r"
            elif k not in CASTS:
                return "r"
        return "r"

    def _mode_of_argument(self, call, e):
        idx = next((x for x, c in enumerate(call["inner"]) if c is e), 0)
        if idx == 0 or is_const(e):
            return "r"
        if self._callee_of(call) is None:  # not a function of protocol/
            c = strip(call["inner"][0]) or {}
            name = c.get("name") or c.get("referencedDecl", {}).get("name")
            if name in TAKES_TO_READ or (name == "operator=" and idx == 2):
                return "r"
        return "w"

    def _callee_of(self, call):
        """The function of protocol/ that is called: its class, its name, and whether it reads or writes its object."""
        c = strip(call["inner"][0]) if call.get("inner") else None
        cid = (c or {}).get("referencedMemberDecl") or (c or {}).get("referencedDecl", {}).get("id")
        if cid in self.declared.methods:
            method = self.declared.methods[cid]
            if method.record not in self.declared.records or method.implicit:  # implicit: as a copy of a whole value
                return None
            return self.declared.record_name(method.record), method.name, "r" if method.const or method.static else "w"
        if cid in self.declared.free:
            return "", self.declared.free[cid], "r"
        return None

    def _is_own(self, ref):
        """Whether a declaration is a value of the function's own."""
        return ref in self.var and not refers(self.var[ref])

    def _walk(self, x, stack):
        stack = stack + [x]
        k = x.get("kind")
        if k == "LambdaExpr":
            self._enter_lambda(x, stack)
            return
        if k in ("VarDecl", "ParmVarDecl", "DecompositionDecl"):
            self._declare(x)
        elif k == "MemberExpr":
            self._touch_members(x, stack)
        if k in DEPENDENT or (k in CALLS and x.get("type", {}).get("qualType") == "<dependent type>"):
            par = stack[-2]
            called = par.get("kind") in CALLS and par.get("inner") and strip(par["inner"][0]) is x
            if not (k in DEPENDENT and called):  # a call and its callee count once
                self.unknown[self.seen[-1]] += 1
        if k in CALLS:
            self._call(x)
        if k == "FunctionTemplateDecl":
            self.seen.append(self.seen[-1] or len(bodies(x)) > 1)
        for c in x.get("inner") or ():
            self._walk(c, stack)
        if k == "FunctionTemplateDecl":
            self.seen.pop()

    def _declare(self, x):
        t = x.get("type", {}).get("qualType", "")
        if x["kind"] == "DecompositionDecl":
            self.var |= {c["id"]: t for c in x.get("inner") or () if c.get("kind") == "BindingDecl"}
            return
        self.var[x["id"]] = t
        if x["kind"] == "VarDecl" and x.get("inner"):
            made_from = strip(x["inner"][0]) or {}
            if made_from.get("kind") == "LambdaExpr":
                self.lambda_of[x["id"]] = made_from["id"]

    def _enter_lambda(self, x, stack):
        self.inside.append({"id": x["id"], "line": self.declared.place(x["id"])[1], "writes": set()})
        for c in x.get("inner") or ():
            if c.get("kind") != "CompoundStmt":  # the body is also in the closure's operator()
                self._walk(c, stack)
        self.lambdas.append(self.inside.pop())

    def _writes_in_lambdas(self, what):
        for lam in self.inside:
            lam["writes"].add(what)

    def _touch_members(self, x, stack):
        """The fields of a chain of members, at the chain's last field."""
        fields, par = self.declared.fields, stack[-2]
        base_of_field = (
            par.get("kind") == "MemberExpr"
            and par.get("inner")
            and par["inner"][0] is x
            and par.get("referencedMemberDecl") in fields
        )
        if x.get("referencedMemberDecl") not in fields or base_of_field:
            return
        ref, path = chain(x)
        mode, local = self._mode_of(stack), self._is_own(ref)
        for field in (fields[member] for member in path if member in fields):
            record = self.declared.record_name(field.record)
            self.touched["access"].add((record, field.name, mode, local))
            if mode == "w" and not local:
                self._writes_in_lambdas(f"{record}::{field.name}")

    def _call(self, x):
        callee = self._callee_of(x)
        if callee is None:
            return
        cls, name, mode = callee
        obj = strip(x["inner"][0])
        if obj.get("kind") == "MemberExpr" and obj.get("inner") and self._is_own(chain(obj["inner"][0])[0]):
            mode = "r"
        self.touched["calls"].add((cls, name, mode))
        if mode == "w":
            self._writes_in_lambdas(f"{cls}::{name}()")
        for argument in map(converted_from, x["inner"][1:]):
            lam = None
            if argument.get("kind") == "LambdaExpr":
                lam = argument["id"]
            elif argument.get("kind") == "DeclRefExpr":
                lam = self.lambda_of.get(argument.get("referencedDecl", {}).get("id"))
            if lam is not None:
                self.handed[lam].add((cls + "::" if cls else "") + name)

    def lambdas_that_write(self):
        return [
            {"line": lam["line"], "writes": sorted(lam["writes"]), "to": sorted(self.handed.get(lam["id"], ()))}
            for lam in self.lambdas
            if lam["writes"]
        ]


def has_body(n):
    return any(c.get("kind") == "CompoundStmt" for c in n.get("inner") or ())


def bodies(template):
    return [
        c for c in template.get("inner") or () if c.get("kind") in FUNCS and not c.get("isImplicit") and has_body(c)
    ]


def functions_in(n, parents, declared):
    """Each function with a body under a node, and the instantiations of it if it is a template."""
    k = n.get("kind")
    if k == "FunctionTemplateDecl":
        # the first is the template as written
        if made := bodies(n):
            instances = [Function(declared, instance, parents) for instance in made[1:]]
            yield Function(declared, made[0], parents, bool(instances)), instances
    elif k in FUNCS:
        if has_body(n) and not n.get("isImplicit"):
            yield Function(declared, n, parents), []
    else:
        for c in n.get("inner") or ():
            yield from functions_in(c, parents + (n,), declared)


def analyse(args):
    """One file's records and functions. A function comes with the fields it touches (read or written, and whether in a
    local value of its own), what it calls, how many calls have no known target, and its lambdas that write; what a
    template's instantiations touch counts for the template."""
    root, path = args
    objs, errors, stderr = dump(root, path)
    declared = Declarations(objs)

    def rel(f):
        if not f:
            return f
        return os.path.relpath(os.path.normpath(f if os.path.isabs(f) else os.path.join(root, f)), root)

    functions = []
    for function, instances in (found for o in objs for found in functions_in(o, (), declared)):
        touched = function.touched
        for instance in instances:
            touched["inst_access"] |= instance.touched["access"]
            touched["inst_calls"] |= instance.touched["calls"]
        functions.append(
            {
                "name": function.name,
                "class": function.cls,
                "file": rel(function.file),
                "line": function.line,
                "unknown": function.unknown,
                "lambdas": [lam for f in (function, *instances) for lam in f.lambdas_that_write()],
                **{key: sorted(touched[key]) for key in TOUCHES},
                "instance": function.is_instance,
            }
        )
    records = declared.by_name()
    for r in records.values():
        r["file"] = rel(r["file"])
    return {
        "records": records,
        "functions": functions,
        "errors": errors,
        "stderr": stderr[-2000:] if errors else "",
    }


def facts(root=ROOT, jobs=None):
    """The records and functions of protocol/, from every .cpp and from one more file that includes every header."""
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
            # One entry for a function that several files have, and for a class template's member and its
            # instantiations. What instantiations touch is kept apart (inst_access, inst_calls).
            cur = functions.get((f["name"], f["file"], f["line"]))
            if cur is None:
                cur = functions[(f["name"], f["file"], f["line"])] = dict(
                    f, lambdas=[], unknown=[0, 0], instance=False, **{key: set() for key in TOUCHES}
                )
            for key in TOUCHES:
                cur["inst_" + key.removeprefix("inst_") if f["instance"] else key] |= set(map(tuple, f[key]))
            cur["lambdas"] += [x for x in f["lambdas"] if x not in cur["lambdas"]]
            if f["unknown"][1] > cur["unknown"][1] or not sum(cur["unknown"]):  # best where it is instantiated
                cur["unknown"] = f["unknown"]
            cur["instance"] = cur["instance"] or f["instance"]
    for f in functions.values():
        for key in TOUCHES:
            f[key] = sorted(f[key])
        if f["instance"]:  # an instantiated class template's member: its calls' targets are known there
            f["unknown"] = [0, sum(f["unknown"])]
    # A wrong location would put a class or a function in the wrong unit, so its name must be on the line clang gave.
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
        self.claims = {}  # what a unit claims -> the unit
        self.leaving = {}  # a class -> (most members, what takes its place, the number of its line)
        self.only, self.wiring, self.optimize = [], set(), False
        self.owed = {}  # an owed key -> the number of its line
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
        """None if unit u may touch this member of unit v, else what its row lacks. `write`: by a call of a method that
        is not const."""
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
        """The members listed in a unit's reads or writes that the unit does not touch: (unit, column, the other unit,
        member)."""
        for name, u in self.units.items():
            for col in (0, 1):
                for v, members in u["may"][col].items():
                    got = touched.get(name, {}).get(v, [set(), set()])
                    for m in sorted(members - (got[0] | got[1])):
                        yield name, col, v, m

    def counts(self):
        """How many classes are leaving, then how many lines are owed of each check."""
        return [len(self.leaving)] + [sum(1 for k in self.owed if k[0] == c) for c in range(1, 7)]

    def owed_lines(self):
        return {"leaving\t" + cls for cls in self.leaving} | {"owed\t" + "\t".join(map(str, k)) for k in self.owed}

    def pruned(self, no_more):
        """The table's text without what check() found not to hold: `no_more` has a (what, which) for each."""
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
    return re.sub(r"\.(h|cpp)$", "", file[len("protocol/") :])


class Units:
    """The facts against the table: the unit of each class, member and free function, and what breaks a check."""

    def __init__(self, table, fx):
        self.t, self.records, self.functions = table, fx["records"], fx["functions"]
        self.found = defaultdict(list)  # a finding's key -> each place where it is, as a line to print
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
        """The unit of a class's member, or of the class if no member is given. For what no unit claims of a leaving
        class it is `!Class`, and for what is no unit's it is None."""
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
        """What function f of unit u touches of other units: (unit, class, member, whether it is written, whether it is
        a field). What a template's instantiation touches of a later unit comes from its arguments. That does not count
        against the template, and goes into self.above."""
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
                for v in {self.unit_of_member(cls, name)} if cls else self.free_units.get(name, set()):
                    if counted(v, (cls + "::" if cls else "") + name):
                        yield v, cls, name, mode == "w", False

    def note(self, key, where):
        self.found[key].append(where)

    def run(self):
        t = self.t
        # check 1
        for name, r in self.records.items():
            if self.unit_of_member(name) is None:
                self.note((1, name, "-", "-", "-"), f"{r['file']}:{r['line']}: class {name} is no unit's")
        for f in self.functions:
            u = self.unit_of_function(f)
            if u is None and not f["class"]:
                self.note(
                    (1, stem(f["file"]) + ":" + f["name"], "-", "-", "-"),
                    f"{f['file']}:{f['line']}: function {f['name']} is no unit's",
                )
            if u is None or u.startswith("!"):
                continue
            # checks 2 and 3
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
        """The classes that a field's type has pointers or references to: (class, whether as const)."""
        for m in re.finditer(r"(const\s+)?((?:protocol::)?[A-Za-z_]\w*(?:::\w+)*)(\s+const)?\s*[*&]", type_):
            name = m.group(2).removeprefix("protocol::")
            for cand in (name, record + "::" + name, record.split("::")[0] + "::" + name):
                if cand in self.records:
                    yield cand, bool(m.group(1) or m.group(3))
                    break

    def references(self):
        """Check 4."""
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
                self.note(
                    (4, name, "-", "-", "bundle"),
                    f"{r['file']}:{r['line']}: class {name}: every field const or "
                    "a reference, one to another unit's state: a bundle of references",
                )

    def decisions(self):
        """Checks 5 and 6."""
        t = self.t
        for decision, action, places in t.only:
            how, what = action.split(":", 1)
            cls, _, member = what.rpartition("::")
            seen = False
            for f in self.functions:
                if how == "call":
                    does = any(c == cls and n == member for c, n, _ in f["calls"] + f["inst_calls"])
                else:
                    does = any(
                        r == cls and fl == member and m == "w" and not local
                        for r, fl, m, local in f["access"] + f["inst_access"]
                    )
                seen = seen or does
                makes = how == "write" and f["name"] == cls + "::" + cls.split("::")[-1]  # its constructor
                if does and f["name"] not in places and not makes:
                    self.note(
                        (5, decision, f["name"], action, "-"),
                        f"{f['file']}:{f['line']}: {f['name']} does "
                        f"{action}, which {decision} has in {' '.join(sorted(places))} alone",
                    )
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
                        six.append(
                            (
                                (6, "reference", name + "::" + fld["name"], cls, "-"),
                                f"{r['file']}:{r['line']}: "
                                f"{name}::{fld['name']}: an optimization's reference to the core's {cls}, not "
                                "const",
                            )
                        )
        for f in self.functions:
            for rec, field, _, _ in f["access"] + f["inst_access"]:
                if rec == "Optimizations" and f["name"] not in t.wiring and f["class"] != "Optimizations":
                    six.append(
                        (
                            (6, "switch", f["name"], field, "-"),
                            f"{f['file']}:{f['line']}: {f['name']} reads the switch {field}: only the wiring does",
                        )
                    )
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
        """How many fields and methods of a leaving class and its nested classes no unit claims."""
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
            if self.unit_of_member(name) in ("exchange/fetcher", "exchange/provider") and len(r["fields"]) > 12:
                out.append(f"{name}: {len(r['fields'])} fields")
        return out

    def blind(self):
        """The places the tool does not see into, as five lists of lines: templates never instantiated that have calls
        with no known target; instantiated ones that have; lambdas that write and are handed to another unit; fields
        that keep a std::function; and what a template's instantiation touches of a later unit."""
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
                    handed.append(
                        f"{f['file']}:{lam['line']}: {f['name']}: a lambda that writes {writes}, run by "
                        + ", ".join(sorted(to))
                    )
        for name, r in self.records.items():
            kept += [
                f"{r['file']}:{r['line']}: {name}::{x['name']}" for x in r["fields"] if "std::function" in x["type"]
            ]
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


def describe_counts(c, six=None):
    return (
        f"owed {sum(c)}: {c[0]} classes leaving, check 1: {c[1]}, 2: {c[2]}, 3: {c[3]}, 4: {c[4]}, 5: {c[5]}, "
        f"6: {c[6] if six is None else six}"
    )


def check(root=ROOT, table=None, jobs=None, prune=False, fx=None):
    """The exit code, the lines to print, and the Units (None if the code could not be read)."""
    root = Path(root)
    t = Table(table or root / "tests" / "units.tsv")
    fx = fx or facts(root, jobs)
    if fx["errors"]:
        return 2, fx["errors"] + ["units: the facts could not be read"], None
    u = Units(t, fx).run()
    at = t.path.name
    wrong = list(t.bad)  # errors of the table itself
    new, no_more = [], []  # what the code does and is not owed; what the table lists and is not so
    names = (
        set(u.records)
        | {r + "::" + x["name"] for r, rec in u.records.items() for x in rec["fields"]}
        | {r + "::" + m for r, rec in u.records.items() for m in rec["methods"]}
        | {stem(f["file"]) + ":" + f["name"] for f in u.functions if not f["class"]}
    )
    for c, unit in t.claims.items():
        if c not in names:
            no_more.append(
                (
                    "claim",
                    (unit, c),
                    f"{at}:{t.units[unit]['line']}: unit {unit} claims {c}, which is not "
                    "there (gone, or in the unit's own file now)",
                )
            )
    for name, row in t.units.items():
        wrong += [
            f"{at}:{row['line']}: unit {name} names {v} in its reads or writes, which is no unit"
            for col in (0, 1)
            for v in row["may"][col]
            if v not in t.units
        ]
    for unit, col, v, m in t.unused(u.touches()):
        if v in t.units:
            line, word = t.units[unit]["line"], ("reads", "writes")[col]
            no_more.append(
                (
                    "member",
                    (unit, col, v, m),
                    f"{at}:{line}: unit {unit} lists {m} of {v} in its {word} and touches it no more",
                )
            )
    for cls, (max_member_count, _, n) in t.leaving.items():
        if cls not in u.records:
            no_more.append(("gone", cls, f"{at}:{n}: {cls} is listed as leaving and is gone"))
        elif (now := u.members_of_leaving(cls)) < max_member_count:
            no_more.append(
                (
                    "fewer",
                    (cls, now),
                    f"{at}:{n}: {cls}, leaving, has {now} members no unit claims, not {max_member_count}",
                )
            )
        elif now > max_member_count:
            new.append(
                f"NEW: {at}:{n}: {cls}, leaving, has {now} members no unit claims, not {max_member_count}: "
                "it may not grow. Put what was added where it is to be, or have its unit claim it"
            )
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
        new.append(
            f"NEW, check {key[0]} ({CHECKS[key[0]]}): {u.found[key][0]}\n"
            f"    (were it owed before under another name, its line would be: {line})"
        )
    to_come = [
        name
        for name in t.order
        if name not in {stem(r["file"]) for r in u.records.values()} | {stem(f["file"]) for f in u.functions}
        and not any(t.claims.get(c) == name for c in u.used_claims)
    ]
    never, made, handed, kept, above = u.blind()
    say += u.notes
    calls = [sum(int(x.rsplit(": ", 1)[1]) for x in lst) for lst in (never, made)]
    say.append(
        f"not seen: {calls[0]} calls of a target not known, in {len(never)} functions' templates and generic "
        f"lambdas never instantiated in protocol/ ({calls[1]} more in {len(made)} with ones instantiated: seen "
        f"through those); {len(handed)} callbacks that write, run by another unit; {len(kept)} fields that keep "
        f"a callback; {len(above)} touches of a unit above by a template's instantiation (its arguments': no "
        "one's)"
    )
    sizes = u.sizes()
    say.append(f"sizes (said, not checked: {SIZES}): " + ("; ".join(sizes) or "none over"))
    if to_come:
        say.append(f"units to come ({len(to_come)}): " + " ".join(to_come))
    if new or no_more or wrong:
        say += new + [f"NO MORE: {msg}" for _, _, msg in no_more] + [f"TABLE: {msg}" for msg in wrong] + [HELP]
        return (
            1,
            say
            + [
                f"units: not as the table has it: {len(new)} new, {len(no_more)} that hold no more (--prune "
                f"takes them out), {len(wrong)} of the table's own"
            ],
            u,
        )
    six = None if t.optimize else f"off, {u.six_off} it would find"
    return (
        0,
        say
        + [
            f"units: {len(t.units)} units, {len(u.records)} classes, {len(u.functions)} functions; "
            + describe_counts(t.counts(), six)
        ],
        u,
    )


def summary(root=ROOT, rev="HEAD"):
    """The lines of --summary: what the table lists as owed, and how that differs from the table at `rev`."""
    root = Path(root)
    t = Table(root / "tests" / "units.tsv")
    say = ["units: " + describe_counts(t.counts())]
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
        rev = args[args.index("--summary") + 1 :][:1]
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
        kinds = (
            "template never instantiated",
            "template instantiated",
            "callback run by another unit",
            "field that keeps a callback",
            "a unit above touched by a template's instantiation",
        )
        for what, lst in zip(kinds, u.blind(), strict=True):
            for x in lst:
                print(f"blind\t{what}\t{x}")
    for ln in say:
        print(ln)
    sys.exit(rc)


if __name__ == "__main__":
    main()
