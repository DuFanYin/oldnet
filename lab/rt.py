"""A run of real node processes on this host (swarm/runtime/), checked against one process.

  docker exec swarm python3 -m lab.rt --groups 2 --P 2 --copies 2 --prompt p0 --prompt long0:150 --n-gen 32

Writes the plan (swarm/runtime/plan.h) to runs/rt/<stamp>-<name>/, starts the N = copies * G * P
nodes (build/swarm-node, each logging to node<i>.log, its storage in n<i>/), waits until every node
says it is ready, then starts one client (build/swarm-client) per prompt, all at once. Faults are
given in seconds after the clients start:
  kill:I@T      node I killed (SIGKILL)
  restart:I@T   node I started again: its storage is kept (a new incarnation, memory empty)
  stop:I@T1-T2  node I stopped (SIGSTOP) from T1, continued (SIGCONT) at T2
When the clients end, every node is killed. A run passes when every conversation got the tokens of
the same model split over P ranks of one process (swarm-check --gen: every layer split as the
nodes split it, the prompt cut into the same steps, each rank with a node's threads, runs/ref/rt/),
no node logged WRONG and none ended by itself. A rank's thread count is part of the bits: ggml's
attention for one token over 512 positions or more splits the work by threads, and adds the pieces
in an order that depends on how many there are.

Prompts: p0-p3 (lab.check's PROMPTS, as tokenized for their llama.cpp references), long0:M (the
first M tokens of the first long one), or a file of token ids. --break-sum 1|2: every node adds the
parts of a sync in the reverse order, or makes each sum one unit in the last place off (a broken
run, to check the check; the plan says so). At most 32 node processes without the owner's approval.
"""
import argparse
import fcntl
import hashlib
import os
import resource
import shutil
import signal
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path

from lab import BUILD, MODEL, ROOT, model_tag
from lab.check import ref_dir, ref_dir_long

REF = ROOT / "runs" / "ref"
RT_REF = REF / "rt"
RUNS = ROOT / "runs" / "rt"
BASE_PORT = 7100
MAX_NODES = 32


def no_core():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def host_ip(ifname="eth0"):
    """this host's address on ifname: multicast looped back on it reaches the other processes"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname.encode()))[20:24])


def prompt_tokens(spec, model):
    """the token ids of a prompt spec (see the module's doc)"""
    if spec.startswith("p") and spec[1:].isdigit():
        k = int(spec[1:])
        return [int(x) for x in (ref_dir(model, k) / "tokens.txt").read_text().splitlines()[0].split()[1:]]
    if spec.startswith("long"):
        name, _, m = spec.partition(":")
        d = ref_dir_long(model, int(name[4:] or 0))
        toks = [int(x) for x in (d / "tokens.txt").read_text().splitlines()[0].split()[1:]]
        return toks[:int(m)] if m else toks
    return [int(x) for x in Path(spec).read_text().split()]


def references(model, P, seg, n_gen, prompts, threads):
    """the tokens each prompt must give (made once per model, P, seg, n_gen, a node's threads and prompt)"""
    RT_REF.mkdir(parents=True, exist_ok=True)
    paths, missing = [], []
    for p in prompts:
        h = hashlib.sha1(" ".join(map(str, p)).encode()).hexdigest()[:12]
        path = RT_REF / f"{model_tag(model)}-P{P}-L{seg}-n{n_gen}-t{threads}-{h}.txt"
        paths.append(path)
        if not path.exists():
            missing.append((p, path))
    if missing:
        tmp = RT_REF / f"tmp-{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        cmd = [BUILD / "swarm-check", "--gen", tmp / "gen", "--model", model, "--split", P, "--seg", seg,
               "--n-gen", n_gen, "-t", threads * P]       # each rank a node's threads
        for i, (p, _) in enumerate(missing):
            (tmp / f"prompt{i}.txt").write_text(" ".join(map(str, p)) + "\n")
            cmd += ["--prompt", tmp / f"prompt{i}.txt"]
        print(f"making {len(missing)} reference(s) in one process: {' '.join(map(str, cmd))}", flush=True)
        r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, preexec_fn=no_core)
        if r.returncode:
            sys.exit(f"lab.rt: the reference failed\n{(r.stdout + r.stderr)[-3000:]}")
        for i, (_, path) in enumerate(missing):
            src = tmp / ("gen" if len(missing) == 1 else f"gen.{i}")
            shutil.move(src, path)
        shutil.rmtree(tmp)
    return [[int(x) for x in path.read_text().splitlines()[1:]] for path in paths]


def options(argv=None):
    ap = argparse.ArgumentParser(prog="lab.rt", description=__doc__.split("\n")[0])
    ap.add_argument("--groups", "-G", type=int, default=1)
    ap.add_argument("--P", type=int, default=1, help="seats a group")
    ap.add_argument("--copies", type=int, default=1, help="nodes a seat (N = copies * G * P)")
    ap.add_argument("--nodes", type=int, default=0, help="N, instead of copies")
    ap.add_argument("--store", type=int, default=1, help="shares a node stores at first")
    ap.add_argument("--seg", type=int, default=64, help="a prompt's segments, tokens at most")
    ap.add_argument("--prompt", action="append", default=[], help="a conversation's prompt (repeat)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="compute threads a node")
    ap.add_argument("--set", action="append", default=[], help="a core setting: name=value (repeat)")
    ap.add_argument("--fault", action="append", default=[], help="kill:I@T, restart:I@T, stop:I@T1-T2")
    ap.add_argument("--storage-mbs", type=float, default=0)
    ap.add_argument("--netcopy-mbs", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=600, help="seconds the clients have")
    ap.add_argument("--break-sum", type=int, default=0,
                    help="a broken run: 1 parts added in the reverse order (P > 2), 2 sums one ulp off")
    ap.add_argument("--name", default="")
    ap.add_argument("--model", type=Path, default=MODEL)
    a = ap.parse_args(argv)
    if not a.prompt:
        a.prompt = ["p0"]
    S = a.groups * a.P
    a.N = a.nodes or a.copies * S
    if any(s.split("=")[0] == "seg_len" for s in a.set):
        sys.exit("lab.rt: the segments' length is --seg (the reference is cut by it too)")
    if a.N > MAX_NODES:
        sys.exit(f"lab.rt: {a.N} node processes: more than {MAX_NODES} needs the owner's approval")
    if a.N < S:
        sys.exit(f"lab.rt: {a.N} nodes for {S} seats")
    return a


def write_plan(a, d, ip):
    lines = [f"model {a.model}", f"dir {d}", f"layout {a.groups} {a.P} {a.N}", f"store {a.store}",
             f"threads {a.threads}", f"multicast {BASE_PORT - 1} 0 1", f"storage_mbs {a.storage_mbs}",
             f"netcopy_mbs {a.netcopy_mbs}", f"set seg_len {a.seg}"]
    if a.break_sum:
        lines.append(f"break_sum {a.break_sum}")
    lines += [f"set {s.replace('=', ' ', 1)}" for s in a.set]
    lines += [f"node {i} {ip} {BASE_PORT + i}" for i in range(a.N)]
    (d / "plan.txt").write_text("\n".join(lines) + "\n")
    return d / "plan.txt"


def faults(specs):
    """[(t, what, node)] in time order: what is kill, restart, stop or cont"""
    ev = []
    for f in specs:
        kind, _, rest = f.partition(":")
        node, _, when = rest.partition("@")
        if kind == "stop":
            t1, _, t2 = when.partition("-")
            ev += [(float(t1), "stop", int(node)), (float(t2), "cont", int(node))]
        elif kind in ("kill", "restart"):
            ev.append((float(when), kind, int(node)))
        else:
            sys.exit(f"lab.rt: unknown fault {f}")
    return sorted(ev)


class Run:
    def __init__(self, a):
        self.a = a
        stamp = time.strftime("%m%d-%H%M%S")
        self.dir = RUNS / (stamp + (f"-{a.name}" if a.name else ""))
        self.dir.mkdir(parents=True)
        self.ip = host_ip()
        self.plan = write_plan(a, self.dir, self.ip)
        self.nodes = {}
        self.killed = set()     # processes ended by the run, not by themselves

    def start_node(self, i):
        old = self.nodes.get(i)
        if old is not None and old.poll() is None:      # a restart of a node still running: it goes first
            self.signal(i, signal.SIGKILL)
            old.wait()
        log = open(self.dir / f"node{i}.log", "a")
        self.nodes[i] = subprocess.Popen([str(BUILD / "swarm-node"), "--plan", str(self.plan), "--id", str(i)],
                                         stdout=log, stderr=subprocess.STDOUT, preexec_fn=no_core)

    def signal(self, i, sig):
        p = self.nodes[i]
        if p.poll() is None:
            if sig == signal.SIGKILL:
                self.killed.add(p.pid)
            p.send_signal(sig)

    def ended_by_themselves(self):
        """the nodes whose process ended without the run killing it"""
        return sorted(i for i, p in self.nodes.items() if p.poll() is not None and p.pid not in self.killed)

    def node_log(self, i):
        p = self.dir / f"node{i}.log"
        return p.read_text(errors="replace") if p.exists() else ""

    def wait_ready(self, timeout=900):
        t0 = time.time()
        while True:
            ready = [i for i in range(self.a.N) if "ready on seat" in self.node_log(i)]
            dead = [i for i, p in self.nodes.items() if p.poll() is not None]
            if dead:
                sys.exit(f"lab.rt: node(s) {dead} ended before being ready (see {self.dir})")
            if len(ready) == self.a.N:
                return time.time() - t0
            if time.time() - t0 > timeout:
                sys.exit(f"lab.rt: {self.a.N - len(ready)} node(s) not ready after {timeout} s (see {self.dir})")
            time.sleep(0.5)

    def stop_all(self):
        for p in self.nodes.values():
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGCONT)
                    self.killed.add(p.pid)
                    p.kill()
                except ProcessLookupError:
                    pass
        for p in self.nodes.values():
            p.wait()


def summary_of(out_path, want):
    """a client's result: its tokens against the reference, when they came"""
    lines = dict(l.split(" ", 1) for l in out_path.read_text().splitlines() if " " in l) if out_path.exists() else {}
    toks = [int(x) for x in lines.get("tokens", "").split()]
    ms = [float(x) for x in lines.get("ms", "").split()]
    rest = lines.get("startovers", "0 assigns 0").split()
    same = toks == want
    first = next((k for k in range(min(len(toks), len(want))) if toks[k] != want[k]), None)
    gaps = [b - a for a, b in zip(ms, ms[1:])]
    return {"same": same, "n": len(toks), "first_diff": first, "first_ms": ms[0] if ms else None,
            "rate": (len(ms) - 1) / ((ms[-1] - ms[0]) / 1000) if len(ms) > 1 and ms[-1] > ms[0] else 0,
            "pause_ms": max(gaps) if gaps else 0, "startovers": int(rest[0]), "assigns": int(rest[2])}


def main(argv=None):
    a = options(argv)
    prompts = [prompt_tokens(s, a.model) for s in a.prompt]
    want = references(a.model, a.P, a.seg, a.n_gen, prompts, a.threads)
    r = Run(a)
    print(f"lab.rt: {a.groups} x {a.P} seats, {a.N} nodes, {len(prompts)} conversation(s): {r.dir}", flush=True)
    for i in range(a.N):
        r.start_node(i)
    try:
        took = r.wait_ready()
        print(f"  every node ready after {took:.1f} s", flush=True)
        clients = []
        for k, p in enumerate(prompts):
            (r.dir / f"prompt{k}.txt").write_text(" ".join(map(str, p)) + "\n")
            cid = a.N + k
            cmd = [str(BUILD / "swarm-client"), "--plan", str(r.plan), "--id", str(cid), "--ip", r.ip,
                   "--port", str(BASE_PORT + cid), "--conv", str(k + 1), "--prompt", str(r.dir / f"prompt{k}.txt"),
                   "--n-gen", str(a.n_gen), "--out", str(r.dir / f"client{k}.out"), "--timeout", str(a.timeout)]
            clients.append(subprocess.Popen(cmd, stdout=open(r.dir / f"client{k}.log", "w"), stderr=subprocess.STDOUT,
                                            preexec_fn=no_core))
        t0 = time.time()
        pending = faults(a.fault)
        while any(c.poll() is None for c in clients):
            now = time.time() - t0
            while pending and pending[0][0] <= now:
                t, what, i = pending.pop(0)
                print(f"  at {now:.1f} s: {what} node {i}", flush=True)
                if what == "restart":
                    r.start_node(i)
                else:
                    r.signal(i, {"kill": signal.SIGKILL, "stop": signal.SIGSTOP, "cont": signal.SIGCONT}[what])
            time.sleep(0.05)
        took = time.time() - t0
        crashed = r.ended_by_themselves()
    finally:
        r.stop_all()
    wrong = [l for i in range(a.N) for l in r.node_log(i).splitlines() if "WRONG" in l]
    ok = not wrong and not crashed
    lines = []
    for k in range(len(prompts)):
        s = summary_of(r.dir / f"client{k}.out", want[k])
        ok = ok and s["same"]
        verdict = "same" if s["same"] else (f"DIFFERENT from token {s['first_diff']}" if s["first_diff"] is not None
                                            else f"{s['n']} of {len(want[k])} tokens")
        lines.append(f"  conversation {k + 1} ({len(prompts[k])} prompt tokens, {a.prompt[k]}): {verdict}; first token "
                     f"after {s['first_ms'] or 0:.0f} ms, then {s['rate']:.1f} tokens/s, longest pause "
                     f"{s['pause_ms']:.0f} ms; start-overs {s['startovers']}, seats filled {s['assigns']}")
    lines.append(f"  nodes' WRONG lines: {len(wrong)}" + (f" (first: {wrong[0]})" if wrong else ""))
    if crashed:
        lines.append(f"  nodes that ended by themselves: {crashed} (see their logs)")
    lines.append(f"{'PASS' if ok else 'FAIL'}: {r.dir} ({took:.1f} s of conversation)")
    text = "\n".join(lines)
    print(text, flush=True)
    (r.dir / "summary.txt").write_text(" ".join(sys.argv) + "\n" + text + "\n")
    for i in range(a.N):        # the nodes' storage: saves can be large
        shutil.rmtree(r.dir / f"n{i}" / "saves", ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
