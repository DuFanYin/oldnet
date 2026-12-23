"""A run's trace of one request, checked against the integrated model (Trace.tla).

  python3 spec/conformance/trace.py run TRACE [DIR]       a simulation's trace (simulator --trace), or each in a
                                                          directory of them (--suite or --random), each request
                                                          checked: its events and the faults while it runs, with
                                                          the constants its head gives. Exit 0 if every request's
                                                          trace is one Integrated allows; else say, for each that
                                                          is not, the first event it cannot take, and exit 1. DIR
                                                          keeps the events and TLC's files (a temporary one if not
                                                          given)
  python3 spec/conformance/trace.py check LOG CFG [DIR]  the same for the events of LOG (Trace.tla's, one a line:
                                                          action=<what> n= m= i= p= c= k=), with the constants of
                                                          CFG (a world of spec/2-decisions/integrated/worlds)
  python3 spec/conformance/trace.py gen CFG DEPTH SEED [WANT]
                                                          a behaviour of Integrated up to DEPTH steps, by TLC's
                                                          simulation of TraceGen.tla with SEED, as LOG above takes:
                                                          to test the mapping and this path. With WANT (an
                                                          action's name), one that takes it and 5 steps more

TLC runs at nice 19 on the CPUs in TLC_CPUS (a taskset list, default 6-7), one worker: a trace has one path.
"""
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Trace.tla and TraceGen.tla extend Integrated, which refines Ideal
LIBRARY = [HERE, HERE.parent / "2-decisions" / "integrated", HERE.parent / "1-observed" / "ideal"]
JAR = "/opt/tla/tla2tools.jar"
EVENT_KEYS = ("a", "n", "m", "i", "p", "c", "k")


def tlc(args, cwd, library):
    cpus = os.environ.get("TLC_CPUS", "6-7")
    cmd = ["nice", "-n", "19", "taskset", "-c", cpus, "java", "-Xmx4g", "-XX:+UseParallelGC",
           f"-DTLA-Library={library}", "-cp", JAR, "tlc2.TLC", "-workers", "1", "-noGenerateSpecTE",
           "-metadir", str(Path(cwd) / "meta"), *args]
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return r.stdout + r.stderr


def constants(cfg):
    """the CONSTANTS block of a .cfg, as written"""
    text = Path(cfg).read_text()
    m = re.search(r"CONSTANTS(.*?)(?=^[A-Z]+\b(?!\s*=))", text, re.S | re.M)
    return "CONSTANTS" + m.group(1)


def parse_log(lines):
    events = []
    for line in lines:
        kv = dict(f.split("=", 1) for f in line.split() if "=" in f)
        if "action" not in kv:
            continue
        e = {"a": kv["action"]} | {k: int(kv.get(k, -1)) for k in EVENT_KEYS[1:]}
        events.append(e)
    return events


def module(events, order=None):
    """TraceLog: the events, and with order (the nodes in the request's order of succession) TOrder, each node's
    place in it, which stands for Integrated's Order"""
    recs = ",\n  ".join(
        f"[a |-> \"{e['a']}\", " + ", ".join(f"{k} |-> {e[k]}" for k in EVENT_KEYS[1:]) + "]" for e in events)
    places = ""
    if order:
        place = {n: k for k, n in enumerate(order)}
        places = f"Place == <<{', '.join(str(place[n]) for n in range(len(order)))}>>\nTOrder(n) == Place[n + 1]\n"
    return f"---- MODULE TraceLog ----\nEXTENDS Integers, Sequences\nLog == <<\n  {recs}\n>>\n{places}====\n"


def check(events, consts, out, order=None, chunks=(0, 0)):
    """the events checked with constants consts; order: the nodes' order of succession (else Integrated's);
    chunks: the prompt's chunks and their window (else none)"""
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "TraceLog.tla").write_text(module(events, order))
    (out / "Trace.cfg").write_text(consts + f"    Chunks = {chunks[0]}\n    ChunksKept = {chunks[1]}\n"
                                   "    InRetention <- TInRetention\nSPECIFICATION TSpec\n")
    text = tlc(["-config", str(out / "Trace.cfg"), str(HERE / "Trace.tla")], out,
               ":".join(map(str, [out, *LIBRARY])))
    (out / "tlc.out").write_text(text)
    if "Model checking completed. No error has been found" in text:
        print(f"trace: {len(events)} events, each a step Integrated allows")
        return 0
    stalled = re.findall(r"/\\ l = (\d+)", text)
    if "Deadlock reached" in text and stalled:
        k = int(stalled[-1])
        print(f"trace: event {k} of {len(events)} is no step Integrated allows: {events[k - 1]}")
    else:
        print(f"trace: TLC did not finish ({out / 'tlc.out'})")
    return 1


# A run's trace: the simulator's head, then "<time> <endpoint> <line>" (simulator/cluster/simulated_cluster.cpp); a line
# is the protocol's action=<what> node=<endpoint> req=<request> attempt=<attempt> key=value ..., or a fault the
# simulator writes, fault=Stop|Restart node=<node>. Endpoints: node n is n, its coordinator N + n, a requester 2N + i.
HEAD_ALLREDUCE = 255
HANDOFF_ALLREDUCE = 254
MANY = 99  # the faults a run may have: Integrated bounds them for model checking alone


def read_run(path):
    head, lines = {"request": {}}, []
    text = Path(path).read_text()
    if text.count("# seed ") != 1:
        sys.exit(f"trace: {path}: not one run's trace (a single run's trace file is appended to: remove it first)")
    for line in text.splitlines():
        if line.startswith("# "):
            what, *fields = line[2:].split()
            kv = dict(f.split("=", 1) for f in fields if "=" in f)
            if what == "order":
                head.setdefault("order", {})[int(kv["req"])] = [int(n) for n in kv["nodes"].split(",")]
                continue
            kv = {k: int(v) for k, v in kv.items()}
            if what == "request":
                head["request"][kv["req"]] = kv
            else:
                head[what] = kv
        elif line.strip():
            _, ep, rest = line.split(None, 2)
            kv = dict(f.split("=", 1) for f in rest.split() if "=" in f)
            if "action" in kv or "fault" in kv:
                lines.append((int(ep), kv))
    return head, lines


def run_constants(head, req):
    """Integrated's constants for request req of a run"""
    lay, s, r = head["layout"], head["settings"], head["request"][req]
    m, steps, every = r["prompt_steps"], r["steps"], s["checkpoint_every"]

    def checkpoint(i):  # protocol/node/kv_cache/kv_cache_state.h: KvCacheState::checkpoint_step
        if every <= 0 or m < 1 or i < 0 or i >= steps - 1:
            return False
        if i < m - 1:
            return s["prompt_checkpoints"] and (i + 1) % every == 0
        return (i - (m - 1)) % every == 0

    c = {"G": lay["G"], "P": lay["P"], "N": lay["N"], "L": steps, "K": s["retention_steps"], "J": s["steps_in_flight"],
         "CP": "{" + ", ".join(str(i) for i in range(steps) if checkpoint(i)) + "}",
         "F": MANY, "RS": MANY, "WP": MANY, "HB": MANY, "ROLE": "TRUE", "MJ": MANY}
    return "CONSTANTS\n" + "".join(f"    {k} = {v}\n" for k, v in c.items()) + "    Order <- TOrder\n"


def value(name, G):
    """a value's name in the log, kind:at:step[:all-reduce[:slice]], as the trace's (k, p, i); None for what
    Integrated does not name (the head's input and all-reduce, the request, a checkpoint, a KV cache). The
    all-reduces of a step's own and the slices of one all-reduce are one value of Integrated's; the handoff's
    partial sums and sum (at: the shard, the stage that makes them) are HandPart and HandSum."""
    kind, at, step, *j = name.split(":")
    at, step, j = int(at), int(step), int(j[0]) if j else 0
    if kind == "token":
        return 1, G - 1, step
    if kind == "hidden" and at < G - 1:
        return 1, at, step
    if kind in ("partial", "sum") and j == HANDOFF_ALLREDUCE:
        return (3 if kind == "partial" else 4), at, step
    if kind in ("partial", "sum") and j != HEAD_ALLREDUCE:
        return (0 if kind == "partial" else 2), at, step
    return None


def run_events(head, lines, req):
    """request req's events as Trace.tla's, with the faults while it runs"""
    N, G, P = head["layout"]["N"], head["layout"]["G"], head["layout"]["P"]
    M = head["request"][req]["prompt_steps"]
    own = [k for k, (_, kv) in enumerate(lines) if kv.get("req") == str(req)]
    attempts = {}

    def node(ep):
        return ep if ep < N else ep - N if ep < 2 * N else -1

    def attempt(kv):
        return attempts.setdefault(kv["attempt"], len(attempts))

    def ev(a, n=-1, m=-1, i=-1, p=-1, c=-1, k=-1):
        events.append({"a": a, "n": n, "m": m, "i": i, "p": p, "c": c, "k": k})

    # what a node has of each of Integrated's values: the log's values that are it (every all-reduce of a step, each
    # slice); taken when the first comes, dropped when the last goes
    held = {}

    def take_or_drop(a, n, name, frm):
        v = value(name, G)
        if not v:
            return
        have = held.setdefault((n, v), set())
        if a == "Take":
            if not have:
                ev(a, n, m=node(int(frm)), i=v[2], p=v[1], k=v[0])
            have.add(name)
        elif name in have:
            have.discard(name)
            if not have:
                ev(a, n, i=v[2], p=v[1], k=v[0])

    def forget(n, tokens):  # what a node has goes as Trace.tla's taken does: at a restart all, at Follow and Assign
        for key in [key for key in held if key[0] == n and not (tokens and key[1][:2] == (1, G - 1))]:  # but tokens
            del held[key]

    events = []
    ev("Prompt", c=M - 1)
    for ep, kv in lines[own[0]:own[-1] + 1] if own else []:
        a, n = kv.get("action"), node(int(kv.get("node", ep)))
        if kv.get("fault") == "Stop":
            ev("Stop", n)
        elif kv.get("fault") == "Restart":
            forget(n, False)
            ev("Restart", n)
            if kv.get("wiped") == "1":
                ev("Wipe", n)
        elif kv.get("req") != str(req):
            continue
        elif a == "MakePart" and P > 1 and int(kv["allreduce"]) == 0:
            ev("MakePart", n, i=int(kv["step"]))
        elif a in ("Take", "Drop"):
            for name in kv["value" if a == "Take" else "values"].split(","):
                take_or_drop(a, n, name, kv.get("from"))
        elif a in ("Finish", "TakeStart"):
            ev(a, n, i=int(kv["step"]))
        elif a == "Follow":
            forget(n, True)
            ev(a, n, c=attempt(kv))
        elif a == "Snapshot":
            ev(a, n, i=int(kv["step"]), k=0 if kv["for"] == "transfer" else 1)
        elif a == "CatchUp":
            ev(a, n, m=node(int(kv["from"])), i=int(kv["step"]))
        elif a == "Save":
            ev(a, n, m=node(int(kv["from"])), i=int(kv["step"]), p=int(kv["shard"]))
        elif a == "CollectToken":
            ev("CollectToken", c=int(kv["collected"]) + M - 1)
        elif a == "Advance":
            ev(a, c=int(kv["completed"]))
        elif a == "Recompute":
            attempt(kv)
            ev(a, c=int(kv["start"]))
        elif a == "Assign":
            forget(n, True)
            ev(a, n, p=int(kv["shard"]))
        elif a in ("TakeOver", "StepDown"):
            ev(a, n)
        elif a == "PullRequest":
            ev("PullRequest", n)
        elif a in ("DeclareFailed", "HeardAgain"):  # the judgements that act: the coordinator's of a node, a node's
            of = int(kv["of"])                       # of the coordinator
            if (N <= ep < 2 * N and 0 <= of < N) or (ep < N and N <= of < 2 * N):
                ev(a, node(of))
    return events


def run(path, out):
    """a run's trace, or each in a directory (simulator --suite or --random with --trace)"""
    path = Path(path)
    bad = 0
    for f in sorted(path.glob("*.trace")) if path.is_dir() else [path]:
        head, lines = read_run(f)
        for req in sorted(head["request"]):
            events = run_events(head, lines, req)
            d = Path(out) / f.stem / f"req-{req}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "events.log").write_text("".join(
                "action=" + e["a"] + "".join(f" {k}={e[k]}" for k in EVENT_KEYS[1:] if e[k] >= 0) + "\n"
                for e in events))
            print(f"{f.stem} request {req}: ", end="", flush=True)
            chunks = (head["request"][req]["prompt_steps"], head["settings"]["retention_chunks"])
            bad += check(events, run_constants(head, req), d, head["order"][req], chunks)
    return 1 if bad else 0


def gen(cfg, depth, seed, want=""):
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "TraceGen.cfg").write_text(
            constants(cfg) + f"    Depth = {depth}\n    Want = \"{want}\"\n    After = 5\n"
            "SPECIFICATION GSpec\nINVARIANT Short\n")
        text = tlc(["-simulate", "-depth", str(depth + 1), "-seed", str(seed), "-deadlock", "-config",
                    str(Path(d) / "TraceGen.cfg"), str(HERE / "TraceGen.tla")], d, ":".join(map(str, LIBRARY)))
    hists = re.findall(r"/\\ hist = <<(.*?)>>\n", text, re.S)
    if not hists:
        sys.exit("trace: TLC gave no behaviour\n" + text[-2000:])
    for r in re.findall(r"\[(.*?)\]", hists[-1], re.S):
        kv = dict(re.findall(r"(\w+) \|-> (\"\w+\"|-?\d+)", r))
        fields = [f"action={kv['a'].strip(chr(34))}"]
        fields += [f"{k}={kv[k]}" for k in EVENT_KEYS[1:] if int(kv[k]) >= 0]
        print(" ".join(fields))
    return 0


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) in (2, 3) and a[0] == "run":
        sys.exit(run(a[1], a[2] if len(a) == 3 else tempfile.mkdtemp(prefix="trace-")))
    if len(a) in (3, 4) and a[0] == "check":
        out = a[3] if len(a) == 4 else tempfile.mkdtemp(prefix="trace-")
        sys.exit(check(parse_log(Path(a[1]).read_text().splitlines()), constants(a[2]), out))
    if len(a) in (4, 5) and a[0] == "gen":
        sys.exit(gen(a[1], int(a[2]), int(a[3]), a[4] if len(a) == 5 else ""))
    sys.exit(__doc__)
