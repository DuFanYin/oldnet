"""experiments.run's command line: the options, the prompts, the faults, the references, the plan file; main() runs
the run, report_dir() writes the report again from a run directory (--report)."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import experiments.run as package
from emulator import give_back, runs_dir
from emulator.network import TOPOLOGIES
from emulator.stats import parse_list
from experiments import BUILD, MODEL, model_tag
from experiments.model_check import ref_dir, ref_dir_long
from experiments.run import BASE_PORT, MAX_EMULATED, MAX_NODES, PROG, RUN_REF
from experiments.run.measure import budget_of, in_flight_of
from experiments.run.placement import default_cpus
from experiments.run.procs import Run, child_setup, pin_runner, place_of, run
from experiments.run.report import load_seen, report, seen_from_files, write_counts


def prompt_tokens(spec, model):
    """the token ids of a prompt spec (see the package's doc)"""
    if spec.startswith("p") and spec[1:].isdigit():
        k = int(spec[1:])
        return [int(x) for x in (ref_dir(model, k) / "tokens.txt").read_text().splitlines()[0].split()[1:]]
    if spec.startswith("long"):
        name, _, m = spec.partition(":")
        d = ref_dir_long(model, int(name[4:] or 0))
        toks = [int(x) for x in (d / "tokens.txt").read_text().splitlines()[0].split()[1:]]
        return toks[:int(m)] if m else toks
    return [int(x) for x in Path(spec).read_text().split()]


def references(model, P, chunk_len, n_gen, prompts, threads, bin_dir, make=True):
    """the tokens each prompt must give (made once per model, P, chunk_len, n_gen, a node's threads, prompt and
    model-check binary: a split layer's arithmetic is the binary's, and one made by another is not this one's);
    make False: only those there are (sys.exit if one is missing); bin_dir None: those made before they were kept
    by binary, which the runs of then were checked against (make False only)"""
    assert bin_dir is not None or not make
    runs_dir(RUN_REF)
    paths, missing = [], []
    arith = ""
    if bin_dir is not None:
        arith = "-m" + hashlib.sha1((Path(bin_dir) / "model-check").read_bytes()).hexdigest()[:10]
    for p in prompts:
        h = hashlib.sha1(" ".join(map(str, p)).encode()).hexdigest()[:12]
        path = RUN_REF / f"{model_tag(model)}-P{P}-C{chunk_len}-n{n_gen}-t{threads}-{h}{arith}.txt"
        paths.append(path)
        if not path.exists():
            missing.append((p, path))
    if missing and not make:
        sys.exit(f"{PROG}: no reference {missing[0][1]}")
    if missing:
        tmp = RUN_REF / f"tmp-{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        try:
            cmd = [bin_dir / "model-check", "--gen", tmp / "gen", "--model", model, "--split", P, "--chunk-len",
                   chunk_len, "--n-gen", n_gen, "-t", threads * P]       # each rank a node's threads
            for i, (p, _) in enumerate(missing):
                (tmp / f"prompt{i}.txt").write_text(" ".join(map(str, p)) + "\n")
                cmd += ["--prompt", tmp / f"prompt{i}.txt"]
            print(f"making {len(missing)} reference(s) in one process: {' '.join(map(str, cmd))}", flush=True)
            r = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, preexec_fn=child_setup)
            if r.returncode:
                sys.exit(f"{PROG}: the reference failed\n{(r.stdout + r.stderr)[-3000:]}")
            for i, (_, path) in enumerate(missing):
                shutil.move(tmp / ("gen" if len(missing) == 1 else f"gen.{i}"), path)
                give_back(path)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return [[int(x) for x in path.read_text().splitlines()[1:]] for path in paths]


def parser():
    ap = argparse.ArgumentParser(prog=PROG, description=package.__doc__.split("\n")[0])
    ap.add_argument("--stages", "-G", type=int, default=1)
    ap.add_argument("--P", type=int, default=1, help="shards a stage")
    ap.add_argument("--replicas", type=int, default=1, help="replicas of each shard (N = replicas * G * P + 1: one "
                    "more for the client's role)")
    ap.add_argument("--nodes", type=int, default=0, help="N, instead of replicas (at least G * P + 1)")
    ap.add_argument("--store", type=int, default=1, help="shards a node stores at first")
    ap.add_argument("--division", default=None, metavar="F1,..", help="the layers divided so: stages 1 to G - 1's "
                    "first layers (default: the budget's division)")
    ap.add_argument("--chunk-len", type=int, default=8, help="a prompt's chunks, tokens at most")
    ap.add_argument("--prompt", action="append", default=[], help="a request's prompt (repeat)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="compute threads a node")
    ap.add_argument("--set", action="append", default=[], help="a protocol setting: name=value (repeat)")
    ap.add_argument("--datagram-max", type=int, default=1200, help="the most bytes of data a message goes as a "
                    "datagram with, the network's (1200: one IP packet each of an MTU of 1500; more: IP fragments)")
    ap.add_argument("--fault", action="append", default=[], help="kill:I@T, restart:I@T, stop:I@T1-T2 (I: a node "
                    "or a set, 0-3,7)")
    ap.add_argument("--stops", action="store_true", help="the faults leave a shard no node can serve: every "
                    "request must end at --timeout with the reference's first tokens")
    ap.add_argument("--start", action="append", default=[], metavar="K@T",
                    help="request K (from 1) starts at T s, the others at 0 (repeat)")
    ap.add_argument("--storage-mbs", type=float, default=None, help="a node's storage, MB/s (default: the emulated "
                    "device's, duo256m 20; else 0, none)")
    ap.add_argument("--storage-ms", type=float, default=None, help="a node's storage's latency: each read or write "
                    "waits this long besides its bytes (default: the emulated device's, duo256m 0.5; else 0)")
    ap.add_argument("--fetch-mbs", type=float, default=0)
    ap.add_argument("--timeout", type=float, default=600, help="seconds the requesters have")
    ap.add_argument("--dilation", type=float, default=1, metavar="D", help="emulated: the run D times slower than "
                    "its devices: every node and requester keeps the device's clock, the links are D times slower, and "
                    "every time given (--timeout, --fault, --start) and reported is the device's (docs/emulator.md, "
                    "Time dilation)")
    ap.add_argument("--break-sum", type=int, default=0,
                    help="a broken run: 1 partial sums added in the reverse order (P > 2), 2 sums one ulp off")
    ap.add_argument("--emulate", default="", metavar="DEVICE",
                    help="every process on the emulator as DEVICE (src/emulator/devices.py: duo256m; "
                         "host: the network only)")
    ap.add_argument("--cpus", default=None, help="emulated: the hardware threads the processes share (default: one "
                    "thread of each core of CCD 0-2 but the first)")
    ap.add_argument("--topology", default="star", choices=TOPOLOGIES,
                    help="emulated: the switches (src/emulator/network.py): star, one access switch; tree, leaf-spine, "
                    "ring, an access switch each domain of --domain-size nodes (the switches do not route "
                    "multicast) and one for the requesters")
    ap.add_argument("--domain-size", type=int, default=None, metavar="D", help="not a star: the nodes in domains of "
                    "D in order, an access switch each (default P: a stage of a replica)")
    ap.add_argument("--spines", type=int, default=2, help="leaf-spine: the spine switches")
    ap.add_argument("--fabric", default=None, metavar="RATE/DELAY", help="not a star: the links between switches, "
                    "e.g. 1gbit/0.3ms (default src/emulator/topologies/tree32.toml's, 10gbit/0.3ms)")
    ap.add_argument("--graph-cap", default=None, metavar="MIB", help="the most a node keeps of its steps' graphs, "
                    "MiB or none (default: the emulated device's, duo256m 16; none on the host)")
    ap.add_argument("--node-mem", default=None, metavar="MIB", help="a node's memory, for its budget (emulated, "
                    "its cgroup's too; default the device's, none on the host), or fits:K, the least with which K "
                    "chunks in flight fit the plan's heaviest node (the nodes must take K)")
    ap.add_argument("--loss", default=None, help="emulated: every link's loss, e.g. 1%%")
    # past runs' command lines, for --report: --pad-sleep was the padding slept, now the only one; --pad-spin the
    # padding spun, retired (docs/compute.md, Nodes as devices)
    ap.add_argument("--pad-sleep", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--pad-spin", action="store_true", help=argparse.SUPPRESS)
    # emulated: the device's core not charged, its protocol and kernel running free as before item 122 (to compare)
    ap.add_argument("--no-core", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--bin", type=Path, default=BUILD,
                    help="the directory of compute-node, requester, model-check, model-info")
    ap.add_argument("--name", default="")
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--report", type=Path, metavar="RUN_DIR", help="run nothing: the summary's report again from "
                    "RUN_DIR's files and seen.json, to RUN_DIR/summary-report.txt (the other options are the run's)")
    ap.add_argument("--report-to", type=Path, metavar="FILE", help="with --report: the report to FILE instead")
    return ap


def options(argv=None, checking=True):
    """the options, checked (sys.exit with what is wrong); checking False: a past run's command line, nothing of
    this host checked (root, the CPUs)"""
    a = parser().parse_args(argv)
    if a.report:
        return a
    if not a.prompt:
        a.prompt = ["p0"]
    try:
        a.start = {int(k) - 1: float(t) for k, _, t in (x.partition("@") for x in a.start)}
    except ValueError:
        sys.exit(f"{PROG}: --start K@T")
    if any(not 0 <= k < len(a.prompt) for k in a.start):
        sys.exit(f"{PROG}: --start: no such request")
    S = a.stages * a.P
    a.N = a.nodes or a.replicas * S + 1
    a.slept = True              # the padding (report_dir: a past run's, as it recorded it)
    a.cpus_why = "given"
    if any(s.split("=")[0] == "chunk_len" for s in a.set):
        sys.exit(f"{PROG}: the chunks' length is --chunk-len (the reference is cut by it too)")
    if a.break_sum not in (0, 1, 2):
        sys.exit(f"{PROG}: --break-sum 1 or 2")
    if a.break_sum == 1 and a.P < 3:
        sys.exit(f"{PROG}: --break-sum 1 with P {a.P}: two parts added the other way round give the same bits, "
                 f"nothing is broken (--break-sum 2)")
    if a.emulate and a.N + len(a.prompt) > MAX_EMULATED:
        sys.exit(f"{PROG}: {a.N} nodes and {len(a.prompt)} requesters: more than {MAX_EMULATED} processes "
                 f"needs the owner's approval")
    if not a.emulate and a.N > MAX_NODES:
        sys.exit(f"{PROG}: {a.N} node processes: more than {MAX_NODES} needs the owner's approval")
    if a.N < S + 1:
        sys.exit(f"{PROG}: {a.N} nodes for {S} shards: {S + 1} at least, one for the client's role")
    a.faults = faults(a.fault, a.N)
    node_mem(a)
    if a.graph_cap is not None and a.graph_cap != "none":
        try:
            if float(a.graph_cap) < 0:
                raise ValueError
        except ValueError:
            sys.exit(f"{PROG}: --graph-cap MIB or none")
    if a.pad_spin and checking:
        sys.exit(f"{PROG}: --pad-spin: the padding spun is retired; a node's padding is slept (model/run/pad.h)")
    if a.emulate:
        from emulator.devices import DEVICES
        if a.emulate not in DEVICES:
            sys.exit(f"{PROG}: --emulate {a.emulate}: one of {', '.join(DEVICES)}")
        if a.graph_cap is None and DEVICES[a.emulate].graph_cap is not None:
            a.graph_cap = f"{DEVICES[a.emulate].graph_cap:g}"
        if a.storage_mbs is None:
            a.storage_mbs = DEVICES[a.emulate].storage_mbs
        if a.storage_ms is None:
            a.storage_ms = DEVICES[a.emulate].storage_ms
        if a.emulate != "host" and a.dilation < DEVICES[a.emulate].dilation:
            sys.exit(f"{PROG}: --emulate {a.emulate}: its nodes are emulated in dilated time: --dilation "
                     f"{DEVICES[a.emulate].dilation:g} or more")
        if checking:
            if os.geteuid() != 0:
                sys.exit(f"{PROG}: --emulate needs root: docker exec -u root oldnet uv run -m experiments.run ...")
            cpus_of(a)
    elif a.loss or a.cpus or a.topology != "star" or a.dilation != 1:
        sys.exit(f"{PROG}: --loss, --cpus, --topology and --dilation are the emulator's (--emulate)")
    if not a.dilation >= 1:
        sys.exit(f"{PROG}: --dilation 1 or more")
    a.storage_mbs = a.storage_mbs or 0.0
    a.storage_ms = a.storage_ms or 0.0
    if a.storage_mbs < 0 or a.storage_ms < 0:
        sys.exit(f"{PROG}: --storage-mbs and --storage-ms: 0 or more")
    switches(a)
    return a


def node_mem(a):
    """--node-mem checked: a.node_mem MiB (0: not given, or fits:K until check_budget() finds it), a.node_fits K
    (0: not fits:K)"""
    v, a.node_fits = a.node_mem or "0", 0
    try:
        if v.startswith("fits:"):
            a.node_fits, a.node_mem = int(v[5:]), 0.0
            if a.node_fits < 1:
                raise ValueError
        else:
            a.node_mem = float(v)
            if a.node_mem < 0 or a.node_mem > 1e9:
                raise ValueError
    except ValueError:
        sys.exit(f"{PROG}: --node-mem MIB, or fits:K (K at least 1)")


def switches(a):
    """--topology's options checked, and --fabric made the emulator's {"rate", "delay"}"""
    if a.topology == "star":
        if a.domain_size is not None or a.spines != 2 or a.fabric:
            sys.exit(f"{PROG}: --domain-size, --spines and --fabric are for a topology of several switches")
        return
    if a.domain_size is None:
        a.domain_size = a.P
    if a.domain_size < 1:
        sys.exit(f"{PROG}: --domain-size: at least 1")
    domains = -(-a.N // a.domain_size)        # a switch each, and one for the requesters
    if domains < 2:
        sys.exit(f"{PROG}: --topology {a.topology}: {domains} domain of {a.domain_size} nodes ({a.N} nodes): two at "
                 f"least (one: star)")
    if a.topology != "leaf-spine" and a.spines != 2:
        sys.exit(f"{PROG}: --spines: only for leaf-spine")
    if a.spines < 1:
        sys.exit(f"{PROG}: --spines: at least 1")
    if a.fabric:
        rate, _, delay = a.fabric.partition("/")
        if not rate or not delay:
            sys.exit(f"{PROG}: --fabric RATE/DELAY, e.g. 1gbit/0.3ms")
        a.fabric = {"rate": rate, "delay": delay}


def cpus_of(a):
    """a.cpus, the default unless given, checked (CPUs this host has); a.cpus_why says where it came from"""
    from emulator import cgroup
    from emulator.cpus import topology
    try:
        if a.cpus is None:
            a.cpus, a.cpus_why = default_cpus(topology(parse_list(cgroup.limits()[0])))
        cpus = parse_list(a.cpus)
        topology(cpus)
    except (OSError, ValueError) as e:
        sys.exit(f"{PROG}: --cpus {a.cpus}: {e}")
    if not cpus:
        sys.exit(f"{PROG}: --cpus: no CPUs")


def node_memory(a):
    """a node's memory, MiB: --node-mem's, or the emulated device's; None on the host unless given (not said:
    nothing refused)"""
    if a.node_mem:
        return a.node_mem
    if not a.emulate:
        return None
    from emulator.devices import DEVICES
    return DEVICES[a.emulate].memory_mib


def plan_lines(a, d, place=None, log_t0=0, memory=True):
    """the plan file's lines; place None: the nodes' addresses made up (a plan for its budget alone); memory False:
    no node's memory said (what the budget takes with no memory, fitting_memory())"""
    from emulator.devices import link_mbit, socket_max
    from emulator.harness import access_delay_ms
    multicast = place.multicast if place else "1 0"
    lines = [f"model {a.model}", f"dir {d}", f"layout {a.stages} {a.P} {a.N}", f"store {a.store}",
             f"threads {a.threads}", f"multicast {BASE_PORT - 1} {multicast}", f"storage_mbs {a.storage_mbs:g}",
             f"storage_ms {a.storage_ms:g}", f"fetch_mbs {a.fetch_mbs}", f"set chunk_len {a.chunk_len}",
             f"log_t0 {log_t0}", f"graph_cap {a.graph_cap or 'none'}",
             "socket_max {} {}".format(*socket_max(a.emulate)),     # the device's (src/emulator/devices.py)
             f"link_mbit {link_mbit(a.emulate):g}", f"datagram_max {a.datagram_max}",
             f"pace_link {0 if a.emulate else 1}",     # on the host the loopback has no rate: the runtime paces
             # two access links between two nodes; on the host, the loopback's none
             f"link_delay_ms {2 * access_delay_ms() if a.emulate else 0:g}"]
    if a.division:
        lines.append(f"division {a.division}")
    if log_t0 and a.dilation != 1:      # the run's plan (the budget's has no origin, and needs no clock)
        lines.append(f"dilation {a.dilation:g}")
    if memory and node_memory(a):
        lines.append(f"memory {node_memory(a):.2f}".rstrip("0").rstrip("."))
    if place:
        lines += place.pad      # the device's CPU and memory (src/emulator/devices.py, padding_lines)
    if a.break_sum:
        lines.append(f"break_sum {a.break_sum}")
    lines += [f"set {s.replace('=', ' ', 1)}" for s in a.set]
    if place:
        lines += [f"node {i} {place.ip(i)} {BASE_PORT + i}" + ("" if place.domain(i) is None else f" {place.domain(i)}")
                  for i in range(a.N)]
    else:
        lines += [f"node {i} 127.0.0.1 {BASE_PORT + i}" for i in range(a.N)]
    return lines


def write_plan(a, d, place, log_t0):
    """the plan file; log_t0 (CLOCK_MONOTONIC ns): every process's log times are since then"""
    (d / "plan.txt").write_text("\n".join(plan_lines(a, d, place, log_t0)) + "\n")
    return d / "plan.txt"


def model_budget(a, d, extra=(), memory=True):
    """model-info --budget on the plan's lines (and extra lines after them; memory False: none said)"""
    plan = d / "budget-plan.txt"
    plan.write_text("\n".join([*plan_lines(a, d, memory=memory), *extra]) + "\n")
    r = subprocess.run([str(a.bin / "model-info"), "--budget", str(plan)], capture_output=True, text=True,
                       preexec_fn=child_setup)
    plan.unlink()
    return r


def fitting_memory(a, d):
    """--node-mem fits:K: the least memory, to 0.01 MiB, with which the plan's heaviest node fits with K chunks in
    flight: its budget with K chunks and their tokens' decode steps in flight (what layout_budget takes for K,
    runtime/node/budget.cpp: no more decode steps than the chunks' tokens, and those in flight are the more of the
    two), one chunk kept (layout_budget chooses those in flight with one kept, then keeps more where they fit:
    here none) and no memory said, its peak as printed (to 0.005 MiB) and 0.01 MiB more; one chunk more in flight
    or kept takes at least its tokens' hidden states, 256 KiB at 8 tokens, so K is the most that fits. Sockets over
    the device's limits (exit 1 with no memory said) are check_budget()'s to refuse"""
    K = a.node_fits
    r = model_budget(a, d, [f"set chunks_in_flight {K}", f"set steps_in_flight {K * a.chunk_len}", "set chunks_kept 1"],
                     memory=False)
    peaks = [p for _, _, p in budget_of(r.stdout).values()]
    if r.returncode not in (0, 1) or not peaks:
        sys.exit(f"{PROG}: model-info --budget failed:\n{(r.stdout + r.stderr)[-3000:]}")
    return round(max(peaks) + 0.01, 2)


def check_budget(a, d):
    """a node's memory and sockets by the plan (model-info --budget: runtime/node/budget.h), to d/budget.txt: a layout
    whose heaviest node does not fit a node's memory, or whose sockets ask more than the device's limits
    (net.core.rmem_max, wmem_max), is refused here, before anything starts; with --node-mem fits:K, the memory
    found first (fitting_memory()), and the budget must take K chunks in flight"""
    if a.node_fits:
        a.node_mem = fitting_memory(a, d)
        print(f"{PROG}: --node-mem fits:{a.node_fits}: {a.node_mem:.2f} MiB", flush=True)
    r = model_budget(a, d)
    (d / "budget.txt").write_text(r.stdout + r.stderr)
    give_back(d / "budget.txt")
    if r.returncode == 1:
        why = "; ".join(ln for ln in r.stdout.splitlines() if "DOES NOT FIT" in ln)
        sys.exit(f"{PROG}: the plan does not fit the device by its budget ({why}); refused before anything started "
                 f"({d / 'budget.txt'}):\n{r.stdout}")
    if r.returncode:
        sys.exit(f"{PROG}: model-info --budget failed:\n{(r.stdout + r.stderr)[-3000:]}")
    taken = in_flight_of(r.stdout)
    if a.node_fits and (not taken or taken[0] != a.node_fits):
        sys.exit(f"{PROG}: --node-mem fits:{a.node_fits}: with {a.node_mem:.2f} MiB the budget takes "
                 f"{taken[0] if taken else '?'} chunks in flight ({d / 'budget.txt'})")


def faults(specs, N):
    """[(t, what, node)] in time order: what is kill, restart, stop or cont"""
    ev = []
    for f in specs:
        kind, _, rest = f.partition(":")
        nodes, _, when = rest.partition("@")
        try:
            ids = parse_list(nodes)
            if not ids:
                raise ValueError(nodes)
            if kind == "stop":
                t1, _, t2 = when.partition("-")
                ev += [(float(t1), "stop", i) for i in ids] + [(float(t2), "cont", i) for i in ids]
            elif kind in ("kill", "restart"):
                ev += [(float(when), kind, i) for i in ids]
            else:
                sys.exit(f"{PROG}: unknown fault {f}")
        except ValueError:
            sys.exit(f"{PROG}: --fault {f}: kill:I@T, restart:I@T, stop:I@T1-T2 (I: a node or a set, 0-3,7)")
        bad = [i for i in ids if not 0 <= i < N]
        if bad:
            sys.exit(f"{PROG}: --fault {f}: no node {bad[0]} of {N}")
    return sorted(ev)


def main(argv=None):
    a = options(argv)
    if a.report:
        return report_dir(a.report, a.report_to)
    from emulator.harness import ExperimentRecord, end_on
    end_on(PROG)
    r = Run(a)
    check_budget(a, r.dir)
    prompts = [prompt_tokens(s, a.model) for s in a.prompt]
    want = references(a.model, a.P, a.chunk_len, a.n_gen, prompts, a.threads, a.bin)
    for k, w in enumerate(want):     # what --report checks the run against
        (r.dir / f"reference{k}.txt").write_text(" ".join(map(str, w)) + "\n")
    rec = ExperimentRecord(r.dir, "run.log")
    ok = False
    try:
        if a.emulate:
            rec.log(f"  the nodes' CPUs: {a.cpus} ({a.cpus_why}); storage "
                    f"{a.storage_mbs:g} MB/s and {a.storage_ms:g} ms a read or write")
            if a.dilation != 1:
                rec.log(f"  time dilated {a.dilation:g} times: every process keeps the device's clock, the links are "
                        f"{a.dilation:g} times slower; every time below is the device's")
            rec.log(pin_runner(parse_list(a.cpus)))
        with place_of(a, r.dir, rec) as place:
            r.place = place
            r.log_t0 = time.monotonic_ns()      # CLOCK_MONOTONIC, as the processes' now_ns
            r.plan = write_plan(a, r.dir, place, r.log_t0)
            seen = run(a, r, prompts, rec)
            # the report, from the files and what the run saw (seen.json), before the emulator goes down
            command = " ".join(sys.argv)
            seen |= {"argv": sys.argv[1:] if argv is None else list(argv), "command": command,
                     "events": list(rec.lines), "noise": rec.noise, "padding": "slept"}
            (r.dir / "seen.json").write_text(json.dumps(seen, indent=1))
            ok, lines, counts = report(a, r.dir, prompts, want, load_seen(r.dir))
            write_counts(r.dir, counts)
            (r.dir / "summary.txt").write_text("\n".join([command, *seen["events"], *lines]) + "\n")
            for line in lines:
                rec.log(line)
    finally:
        for i in range(a.N):        # the nodes' storage: checkpoints can be large, however the run ended
            shutil.rmtree(r.dir / f"n{i}" / "checkpoints", ignore_errors=True)
        rec.close()
        give_back(r.dir)
    return 0 if ok else 1


def report_dir(d, out=None):
    """--report: the summary's report again from run directory d's files and seen.json (for a run without one,
    what its files hold: report.seen_from_files()), to out (default d/summary-report.txt) and printed; nothing
    run"""
    d = Path(d).resolve()
    seen = load_seen(d)
    if seen is not None:
        command, argv = seen["command"], seen["argv"]
    else:
        try:
            command = (d / "summary.txt").read_text().splitlines()[0]
        except (OSError, IndexError):
            sys.exit(f"{PROG}: --report {d}: no seen.json, and no summary.txt to take the command line from")
        argv = command.split()[1:]
    a = options(argv, checking=False)
    # the run's padding as it recorded it (slept, or before it was retired spun); a run before it did: slept
    # only with --pad-sleep (spun the default)
    a.slept = (seen or {}).get("padding", "slept" if a.pad_sleep else "spun") == "slept"
    if seen is None:
        seen = seen_from_files(d, a)
    prompts = []
    for k, spec in enumerate(a.prompt):
        p = d / f"prompt{k}.txt"
        prompts.append([int(x) for x in p.read_text().split()] if p.exists() else prompt_tokens(spec, a.model))
    # what the run was checked against: its own copy, or for a run before it kept one, the reference of then
    refs = [d / f"reference{k}.txt" for k in range(len(prompts))]
    want = ([[int(x) for x in f.read_text().split()] for f in refs] if all(f.exists() for f in refs)
            else references(a.model, a.P, a.chunk_len, a.n_gen, prompts, a.threads, None, make=False))
    ok, lines, _ = report(a, d, prompts, want, seen)
    text = "\n".join([command, *seen.get("events", []), *lines]) + "\n"
    out = Path(out) if out else d / "summary-report.txt"
    out.write_text(text)
    give_back(out)
    print(text, end="", flush=True)
    return 0 if ok else 1
