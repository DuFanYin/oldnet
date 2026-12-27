"""experiments.run's command line: the options, the prompts, the faults, the references, the plan file; main() runs
the run, report_dir() writes the report again from a run directory (--report)."""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import experiments.run as package
from common.device import device_lines
from common.record import ExperimentRecord, give_back, runs_dir
from common.signals import end_on
from emulator.host import parse_list
from emulator.network import BURST
from experiments import BUILD, MODEL, MODEL_FILE, MODELS_RAM, ROOT, model_tag
from experiments.llama.model_check import ref_dir, ref_dir_long
from experiments.run import BASE_PORT, MAX_EMULATED, MAX_NODES, MIB, PROG, RUN_REF, faults, kinds
from experiments.run.measure import budget_of, figures_of, logged_of
from experiments.run.placement import default_cpus
from experiments.run.procs import Run, child_setup, pin_runner, place_of, run
from experiments.run.report import load_seen, report, write_counts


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


def references(model, P, chunk_len, n_gen, prompts, threads, bin_dir, splits):
    """the tokens each prompt must give (made once per model, P, what of a layer is split (splits, as the run's budget
    says it: check_budget()), chunk_len, n_gen, a node's threads, prompt and model-check binary: a split layer's
    arithmetic is the binary's, and one made by another is not this one's)"""
    runs_dir(RUN_REF)
    paths, missing = [], []
    arith = f"-s{splits}-m" + hashlib.sha1((Path(bin_dir) / "model-check").read_bytes()).hexdigest()[:10]
    for p in prompts:
        h = hashlib.sha1(" ".join(map(str, p)).encode()).hexdigest()[:12]
        path = RUN_REF / f"{model_tag(model)}-P{P}-C{chunk_len}-n{n_gen}-t{threads}-{h}{arith}.txt"
        paths.append(path)
        if not path.exists():
            missing.append((p, path))
    if missing:
        tmp = RUN_REF / f"tmp-{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        try:
            cmd = [bin_dir / "model-check", "--gen", tmp / "gen", "--model", model, "--split", P, "--splits", splits,
                   "--chunk-len", chunk_len, "--n-gen", n_gen, "-t", threads * P]       # each rank a node's threads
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
    ap.add_argument("--stages", "-G", type=int, default=None, help="how many (to be said: with --shards-per-stage, of "
                    "two shards at the least)")
    ap.add_argument("--shards-per-stage", dest="P", type=int, default=1, help="shards a stage (default 1)")
    ap.add_argument("--replication", type=int, default=1, help="nodes of each shard (N = replication * G * P)")
    ap.add_argument("--nodes", type=int, default=0, help="N, instead of --replication (at least G * P)")
    ap.add_argument("--shards-per-node", type=int, default=1, help="shards a node stores at first")
    ap.add_argument("--division", default=None, metavar="F1,..", help="the layers divided so: stages 1 to G - 1's "
                    "first layers (default: the budget's division)")
    ap.add_argument("--chunk-len", type=int, default=8, help="a prompt's chunks, tokens at most")
    ap.add_argument("--prompt", action="append", default=[], help="a request's prompt (repeat)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="compute threads a node")
    ap.add_argument("--set", action="append", default=[], help="a protocol setting: name=value (repeat)")
    ap.add_argument("--fault", action="append", default=[], help="kill:I@T, restart:I@T[-U], wipe:I@T[-U] (started "
                    "again, its storage emptied), stop:I@T-U; emulated: cut:A[|B]@T[-U], oneway:A|B@T[-U] (I: a node "
                    "or a set, 0-3,7; A, B: requesters too, r or r0; experiments/run/faults.py)")
    ap.add_argument("--stops", action="store_true", help="the faults leave a shard no node can serve: every "
                    "request must end at --timeout with the reference's first tokens")
    ap.add_argument("--start", action="append", default=[], metavar="K@T",
                    help="request K (from 1) starts at T s, the others at 0 (repeat)")
    ap.add_argument("--storage-mbs", type=float, default=None, help="a node's storage, MB/s (default: the emulated "
                    "device's, duo256m 20; else 0, none)")
    ap.add_argument("--storage-ms", type=float, default=None, help="a node's storage's latency: each read or write "
                    "waits this long besides its bytes (default: the emulated device's, duo256m 0.5; else 0)")
    ap.add_argument("--timeout", type=float, default=600, help="seconds the requesters have")
    ap.add_argument("--dilation", type=float, default=1, metavar="D", help="emulated: the run D times slower than "
                    "its devices: every node and requester keeps the device's clock, the links are D times slower, and "
                    "every time given (--timeout, --fault, --start) and reported is the device's (docs/emulator.md, "
                    "Time dilation)")
    ap.add_argument("--emulate", default="", metavar="DEVICE",
                    help="every process on the emulator as DEVICE (device/spec.h: duo256m; "
                         "host: the network only)")
    ap.add_argument("--kind", action="append", default=[], metavar="NAME:NODES:WHAT=X,..",
                    help="emulated: these nodes (0-3,7) are another kind of device, named so: DEVICE but for what is "
                         "said (repeat, a kind each): slow, how many times slower its CPU, memory and core are; "
                         "mem-gbs, mem-mb, storage-mbs, storage-ms, storage-gb")
    ap.add_argument("--cpus", default=None, help="emulated: the hardware threads the processes share (default: one "
                    "thread of each core of CCD 0-2 but the first)")
    ap.add_argument("--up-mbit", type=float, default=None, metavar="R",
                    help="a node's link up, Mbit/s (default the network's, device/network.h: 20); on the host the "
                    "runtime paces to it")
    ap.add_argument("--down-mbit", type=float, default=None, metavar="R",
                    help="a node's link down, Mbit/s (default the network's, 100)")
    ap.add_argument("--delay-ms", type=float, default=None, metavar="MS", help="emulated: the network's delay one way "
                    "between any two nodes (default the network's, 20)")
    ap.add_argument("--jitter-ms", type=float, default=None, metavar="MS", help="emulated: a packet's delay this much "
                    "longer on average, from 0 to twice it (default the network's, 2)")
    ap.add_argument("--graph-cap", default=None, metavar="MIB", help="the most a node keeps of its steps' graphs, "
                    "MiB or none (default: the emulated device's, duo256m 16; none on the host)")
    ap.add_argument("--node-mem", default=None, metavar="MIB", help="a node's memory, for its budget (emulated, "
                    "its cgroup's too; default the device's, none on the host), or fits, the least the "
                    "plan's heaviest node fits")
    ap.add_argument("--node-storage", type=float, default=None, metavar="MIB", help="emulated: a node's storage, a "
                    "memory file system of this size at most (default: twice what its requests' logs can come to, "
                    "storage_each())")
    ap.add_argument("--loss", default=None, help="emulated: the packets every node's link up loses, e.g. 1%% (default "
                    "0.1%%, the network's)")
    ap.add_argument("--burst", type=float, default=None, metavar="B", help="emulated: the loss in runs of B packets on "
                    "average (Gilbert's model; default 1: each on its own)")
    # past runs' command lines, for --report: --replicas was --replication; --pad-sleep was the padding slept, now
    # the only one; --pad-spin the padding spun, retired (docs/compute.md, Nodes as devices)
    ap.add_argument("--replicas", type=int, dest="replication", help=argparse.SUPPRESS)
    ap.add_argument("--pad-sleep", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--pad-spin", action="store_true", help=argparse.SUPPRESS)
    # emulated: the device's core not charged, its protocol and kernel running free (to compare)
    ap.add_argument("--no-core", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--bin", type=Path, default=BUILD,
                    help="the directory of compute-node, requester, model-check, model-info, calibrate")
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
    if a.stages is None:
        if checking:
            sys.exit(f"{PROG}: --stages: the layout is to be said")
        a.stages = 1            # what a past run that said none had
    if not a.prompt:
        a.prompt = ["p0"]
    try:
        a.start = {int(k) - 1: float(t) for k, _, t in (x.partition("@") for x in a.start)}
    except ValueError:
        sys.exit(f"{PROG}: --start K@T")
    if any(not 0 <= k < len(a.prompt) for k in a.start):
        sys.exit(f"{PROG}: --start: no such request")
    S = a.stages * a.P
    a.N = a.nodes or a.replication * S
    a.slept = True              # the padding (report_dir: a past run's, as it recorded it)
    a.cpus_why = "given"
    if any(s.split("=")[0] == "chunk_len" for s in a.set):
        sys.exit(f"{PROG}: the chunks' length is --chunk-len (the reference is cut by it too)")
    if a.emulate and a.N + len(a.prompt) > MAX_EMULATED:
        sys.exit(f"{PROG}: {a.N} nodes and {len(a.prompt)} requesters: more than {MAX_EMULATED} processes, "
                 f"beyond the largest run planned")
    if not a.emulate and a.N > MAX_NODES:
        sys.exit(f"{PROG}: {a.N} node processes: more than {MAX_NODES}, beyond the largest run planned on the host")
    if a.N < S:
        sys.exit(f"{PROG}: {a.N} nodes for {S} shards: {S} at least, one a shard")
    try:
        a.faults, a.cuts = faults.parse(a.fault, a.N, len(a.prompt))
    except ValueError as e:
        sys.exit(f"{PROG}: {e}")
    if a.cuts and not a.emulate:
        sys.exit(f"{PROG}: --fault cut and oneway are the emulator's (--emulate)")
    try:
        a.kinds = kinds.parse(a.kind, a.N)
    except ValueError as e:
        sys.exit(f"{PROG}: --kind {e}")
    if a.kinds and not a.emulate:
        sys.exit(f"{PROG}: --kind is the emulator's (--emulate)")
    node_mem(a)
    if a.node_fits and any("mem-mb" in k.has for k in a.kinds):
        sys.exit(f"{PROG}: --node-mem fits is every node's memory: no --kind has its own then")
    if a.graph_cap is not None and a.graph_cap != "none":
        try:
            if float(a.graph_cap) < 0:
                raise ValueError
        except ValueError:
            sys.exit(f"{PROG}: --graph-cap MIB or none")
    if a.pad_spin and checking:
        sys.exit(f"{PROG}: --pad-spin: the padding spun is retired; a node's padding is slept (model/run/pad.h)")
    # the device's lines and the network's (model-info --device); with no device emulated, the host's sockets and
    # the network
    try:
        a.device = device_of(a)
    except ValueError as e:
        sys.exit(f"{PROG}: --emulate {a.emulate}: {str(e).partition(': ')[2]}")
    if "pad" not in a.device and any(k.has.keys() & {"slow", "mem-gbs"} for k in a.kinds):
        sys.exit(f"{PROG}: --kind: slow and mem-gbs are of a CPU emulated, and --emulate {a.emulate} emulates none")
    fact = {k: line.split()[1] for k, line in a.device.items()}
    if a.emulate:
        a.graph_cap = fact["graph_cap"] if a.graph_cap is None else a.graph_cap
        a.storage_mbs = float(fact["storage_mbs"]) if a.storage_mbs is None else a.storage_mbs
        a.storage_ms = float(fact["storage_ms"]) if a.storage_ms is None else a.storage_ms
        if a.model == MODEL:    # the nodes read the model's file from memory, never from a disk shared with others
            a.model = MODELS_RAM / MODEL_FILE
        if checking:
            if os.geteuid() != 0:
                sys.exit(f"{PROG}: --emulate needs root: docker exec -u root oldnet uv run -m experiments.run ...")
            cpus_of(a)
    elif (a.loss or a.cpus or a.delay_ms is not None or a.jitter_ms is not None or a.burst is not None or
          a.dilation != 1):
        sys.exit(f"{PROG}: --loss, --burst, --delay-ms, --jitter-ms, --cpus and --dilation are the emulator's "
                 f"(--emulate)")
    a.up_mbit = float(fact["link_up_mbit"]) if a.up_mbit is None else a.up_mbit
    a.down_mbit = float(fact["link_down_mbit"]) if a.down_mbit is None else a.down_mbit
    a.delay_ms = float(fact["link_delay_ms"]) if a.delay_ms is None else a.delay_ms
    a.jitter_ms = float(fact["link_jitter_ms"]) if a.jitter_ms is None else a.jitter_ms
    a.loss = a.loss or f"{float(fact['link_loss']) * 100:g}%"
    a.burst = BURST if a.burst is None else a.burst
    if not (a.up_mbit > 0 and a.down_mbit > 0 and a.delay_ms >= 0 and a.jitter_ms >= 0 and a.burst >= 1):
        sys.exit(f"{PROG}: --up-mbit and --down-mbit more than 0, --delay-ms and --jitter-ms 0 or more, "
                 f"--burst 1 or more")
    if not a.dilation >= 1:
        sys.exit(f"{PROG}: --dilation 1 or more")
    a.storage_mbs = a.storage_mbs or 0.0
    a.storage_ms = a.storage_ms or 0.0
    if a.storage_mbs < 0 or a.storage_ms < 0:
        sys.exit(f"{PROG}: --storage-mbs and --storage-ms: 0 or more")
    return a


def storage_each(tokens, budget):
    """an emulated node's storage, MiB: twice what the logs of requests of so many tokens in all can come to by the
    plan's budget (the text of model-info --budget), 8 MiB at least (its stores, tables and marks are a few KiB)"""
    return max(8, math.ceil(2 * tokens * logged_of(budget)))


def device_of(a, host_ghz=None):
    """the run's device's lines and the network's (common.device), its CPU at the host's clock host_ghz (None:
    the one its core's costs were measured at). Its core with what a message stands for where its work is reckoned
    before it is done, in the protocol's instructions as the layout's profile has them counted: what a simulation of
    the layout charges. 0, not reckoned, of a layout with no profile"""
    lines = device_lines(a.emulate or "host", host_ghz, core=not a.no_core)
    if "core" in lines:
        lines["core"] = " ".join([*lines["core"].split()[:-1], str(message_instructions(a.model, a.stages, a.P))])
    return lines


def message_instructions(model, G, P):
    """work_message of simulator/profiles/<the model's family>-<G>x<P>.txt; 0 without such a profile"""
    p = ROOT / "simulator" / "profiles" / f"{model_tag(model).partition('-')[0].lower()}-{G}x{P}.txt"
    m = re.search(r"^work_message (\d+)$", p.read_text(), re.M) if p.exists() else None
    return int(m[1]) if m else 0


def node_mem(a):
    """--node-mem checked: a.node_mem MiB (0: not given, or fits until check_budget() finds it), a.node_fits whether it
    is fits"""
    a.node_fits = a.node_mem == "fits"
    try:
        a.node_mem = 0.0 if a.node_fits else float(a.node_mem or "0")
        if a.node_mem < 0 or a.node_mem > 1e9:
            raise ValueError
    except ValueError:
        sys.exit(f"{PROG}: --node-mem MIB, or fits")


def cpus_of(a):
    """a.cpus, the default unless given, checked (CPUs this host has); a.cpus_why says where it came from"""
    from emulator.host import ccd_and_core_of, limits
    try:
        if a.cpus is None:
            a.cpus, a.cpus_why = default_cpus(ccd_and_core_of(parse_list(limits()[0])))
        cpus = parse_list(a.cpus)
        ccd_and_core_of(cpus)
    except (OSError, ValueError) as e:
        sys.exit(f"{PROG}: --cpus {a.cpus}: {e}")
    if not cpus:
        sys.exit(f"{PROG}: --cpus: no CPUs")


def node_memory(a, i=None):
    """node i's memory, MiB (None: one of the nominal device's): its kind's own, --node-mem's, or the emulated device's;
    None on the host unless given (not said: nothing refused)"""
    kind = None if i is None else kinds.of_node(a.kinds, i)
    if kind and "mem-mb" in kind.has:
        return kind.has["mem-mb"]
    if a.node_mem:
        return a.node_mem
    if not a.emulate:
        return None
    return float(a.device["memory"].split()[1])


def plan_lines(a, d, place=None, log_t0=0, memory=True):
    """the plan file's lines; place None: the nodes' addresses made up and the device's CPU taken at the clock its
    core's costs were measured at (a plan for its budget or the calibration alone: the device's memory and core, which
    the layout's splits and division are reckoned by, are the run's); memory False: no node's memory said (what the
    budget takes with no memory, fitting_memory())"""
    lines = [f"model {a.model}", f"dir {d}", f"layout {a.stages} {a.P} {a.N}", f"shards_per_node {a.shards_per_node}",
             f"threads {a.threads}", f"storage_mbs {a.storage_mbs:g}",
             f"storage_ms {a.storage_ms:g}", f"set chunk_len {a.chunk_len}",
             f"log_t0 {log_t0}", f"graph_cap {a.graph_cap or 'none'}",
             a.device["socket_max"], a.device["storage_gb"],
             f"link_up_mbit {a.up_mbit:g}", f"link_down_mbit {a.down_mbit:g}",
             f"link_delay_ms {a.delay_ms if a.emulate else 0:g}",     # on the host, none
             f"link_jitter_ms {a.jitter_ms if a.emulate else 0:g}",
             f"link_loss {float(str(a.loss).rstrip('%')) / 100 if a.emulate else 0:g}"]
    if a.division:
        lines.append(f"division {a.division}")
    if log_t0 and a.dilation != 1:      # the run's plan (the budget's has no origin, and needs no clock)
        lines.append(f"dilation {a.dilation:g}")
    if memory and node_memory(a):
        lines.append(f"memory {node_memory(a):.2f}".rstrip("0").rstrip("."))
    lines += place.pad if place else cpu_lines(a.device)
    lines += kinds.plan_lines(a.kinds, place.device if place else a.device, memory)
    lines += [f"set {s.replace('=', ' ', 1)}" for s in a.set]
    lines += getattr(a, "budget_says", [])      # after --set's: what the budget takes of them (check_budget())
    ip = place.ip if place else (lambda i: "127.0.0.1")
    named = {i: f" {k.name}" for k in a.kinds for i in k.nodes}
    lines += [f"node {i} {ip(i)} {BASE_PORT + i}{named.get(i, '')}" for i in range(a.N)]
    return lines


def cpu_lines(device):
    """of a device's lines (common.device), its CPU's and memory's: pad, cache_kib, core; none if its CPU is not
    emulated"""
    return [device[k] for k in ("pad", "cache_kib", "core") if k in device]


def write_plan(a, d, place, log_t0):
    """the plan file; log_t0 (CLOCK_MONOTONIC ns): every process's log times are since then"""
    (d / "plan.txt").write_text("\n".join(plan_lines(a, d, place, log_t0)) + "\n")
    return d / "plan.txt"


def model_budget(a, d, memory=True):
    """model-info --budget on the plan's lines (memory False: none said)"""
    plan = d / "budget-plan.txt"
    plan.write_text("\n".join(plan_lines(a, d, memory=memory)) + "\n")
    r = subprocess.run([str(a.bin / "model-info"), "--budget", str(plan)], capture_output=True, text=True,
                       preexec_fn=child_setup)
    plan.unlink()
    return r


def fitting_memory(a, d):
    """--node-mem fits: the least memory, to 0.01 MiB, the plan's heaviest node fits: the budget's with no memory said,
    its peak as printed (to 0.005 MiB) and 0.01 MiB more. Sockets over the device's limits (exit 1 with no memory said)
    are check_budget()'s to refuse"""
    r = model_budget(a, d, memory=False)
    peaks = [p for _, _, p in budget_of(r.stdout).values()]
    if r.returncode not in (0, 1) or not peaks:
        sys.exit(f"{PROG}: model-info --budget failed:\n{(r.stdout + r.stderr)[-3000:]}")
    return round(max(peaks) + 0.01, 2)


def refused_for(figures):
    """what a plan is refused for, by its budget's figures (planning/budget.h, Budget::figures): each thing taken
    against what there is of it, said"""
    f = figures

    def more(what, takes, has, unit=MIB, name="MiB"):
        return [f"{what} {f[takes] / unit:.2f} {name}, more than its device's {f[has] / unit:.2f}"
                ] if 0 < f[has] < f[takes] else []

    def buffer(way, takes, has):
        return [f"a UDP socket's {way} buffer asks {f[takes]:.0f} bytes, more than the device's net.core.{has}, "
                f"{f[has]:.0f}"] if 0 < f[has] < f[takes] else []

    def outside(what, x, least=None, most=None):
        return ([f"{what} of {f[x]:.0f} ms is less than the {f[least]:.0f} ms the plan's conditions leave it"]
                if least and f[x] < f[least] else []) + \
               ([f"{what} of {f[x]:.0f} ms is more than the {f[most]:.0f} ms the plan's conditions leave it"]
                if most and f[x] > f[most] else [])

    return "; ".join(
        ([f"{f['shards']:.0f} shard, and the protocol is of a model over {f['shards_least']:.0f} at the least"]
         if f["shards"] < f["shards_least"] else []) +
        more("its heaviest node takes", "peak_bytes", "memory_bytes") +
        more("its fullest storage holds", "stored_bytes", "storage_bytes", 1e9, "GB") +
        buffer("receive", "receive_bytes", "rmem_max") + buffer("send", "send_bytes", "wmem_max") +
        outside("a failure timeout", "F_ms", least="F_least_ms") +     # (more than its most only costs)
        outside("a refresh interval", "T_ms", "T_least_ms", "T_most_ms")
    ) or "by less than its figures are printed to"


def check_budget(a, d):
    """a node's memory and sockets by the plan (model-info --budget: planning/budget.h), to d/budget.txt: a layout
    whose heaviest node does not fit a node's memory, whose sockets ask more than the device's limits
    (net.core.rmem_max, wmem_max), or that the budget refuses for another reason, is refused here, before anything
    starts, with why, by its figures (refused_for()); with --node-mem fits, the memory found first (fitting_memory()).
    The plan's lines from here on say what the budget takes (its lines "plan: ...": the tables' stages, the model's
    shape a stage): every process runs by the plan as it reads it, and a node refuses one that says other than its
    budget takes; the budget in d/budget.txt is that plan's. What of a layer the layout splits (its line "splits: S",
    as model-check --splits takes it)"""
    if a.node_fits:
        a.node_mem = fitting_memory(a, d)
        print(f"{PROG}: --node-mem fits: {a.node_mem:.2f} MiB", flush=True)
    r = model_budget(a, d)
    says = [ln[len("plan: "):] for ln in r.stdout.splitlines() if ln.startswith("plan: ")]
    if r.returncode in (0, 1) and says:
        a.budget_says = says
        r = model_budget(a, d)
        if [ln[len("plan: "):] for ln in r.stdout.splitlines() if ln.startswith("plan: ")] != says:
            sys.exit(f"{PROG}: the budget of the plan that says what its budget takes ({'; '.join(says)}) takes "
                     f"other:\n{r.stdout}")
    (d / "budget.txt").write_text(r.stdout + r.stderr)
    give_back(d / "budget.txt")
    if r.returncode == 1 and r.stdout:  # (a budget made; else it could not be)
        sys.exit(f"{PROG}: the plan is refused by its budget ({refused_for(figures_of(r.stdout))}) before "
                 f"anything started ({d / 'budget.txt'}):\n{r.stdout}")
    if r.returncode:
        sys.exit(f"{PROG}: model-info --budget failed:\n{(r.stdout + r.stderr)[-3000:]}")
    splits = [ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith("splits: ")]
    if len(splits) != 1:
        sys.exit(f"{PROG}: model-info --budget said no splits ({d / 'budget.txt'})")
    return splits[0]


def main(argv=None):
    a = options(argv)
    if a.report:
        return report_dir(a.report, a.report_to)
    end_on(PROG)
    r = Run(a)
    splits = check_budget(a, r.dir)
    prompts = [prompt_tokens(s, a.model) for s in a.prompt]
    if a.emulate and a.node_storage is None:
        a.node_storage = storage_each(sum(len(p) + a.n_gen for p in prompts), (r.dir / "budget.txt").read_text())
    want = references(a.model, a.P, a.chunk_len, a.n_gen, prompts, a.threads, a.bin, splits)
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
        with place_of(a, r.dir, rec, plan_lines(a, r.dir)) as place:
            r.place = place
            r.log_t0 = time.monotonic_ns()      # CLOCK_MONOTONIC, as the processes' device_ns
            r.plan = write_plan(a, r.dir, place, r.log_t0)
            args = sys.argv[1:] if argv is None else list(argv)
            seen = run(a, r, prompts, rec, " ".join(args))
            # the report, from the files and what the run saw (seen.json), before the emulator goes down
            command = " ".join(sys.argv)
            seen |= {"argv": args, "command": command, "lines": list(rec.lines), "noise": rec.noise,
                     "padding": "slept"}
            (r.dir / "seen.json").write_text(json.dumps(seen, indent=1))
            ok, lines, counts = report(a, r.dir, prompts, want, load_seen(r.dir))
            write_counts(r.dir, counts)
            (r.dir / "summary.txt").write_text("\n".join([command, *seen["lines"], *lines]) + "\n")
            for line in lines:
                rec.log(line)
    finally:
        for i in range(a.N):        # the nodes' storage: the requests' logs can be large, however the run ended
            shutil.rmtree(r.dir / f"n{i}" / "logs", ignore_errors=True)
        rec.close()
        give_back(r.dir)
    return 0 if ok else 1


def report_dir(d, out=None):
    """--report: the summary's report again from run directory d's files and seen.json, to out (default
    d/summary-report.txt) and printed; nothing run. A run from before its processes wrote events is not read: the
    report it wrote then, its summary.txt, is its report."""
    d = Path(d).resolve()
    seen = load_seen(d)
    if seen is None:
        sys.exit(f"{PROG}: --report {d}: not a run whose processes wrote events as they do now (device/line.h), and "
                 f"one from before is not read: its report is the summary.txt it wrote")
    a = options(seen["argv"], checking=False)
    a.slept = seen["padding"] == "slept"
    prompts = [[int(x) for x in (d / f"prompt{k}.txt").read_text().split()] for k in range(len(a.prompt))]
    want = [[int(x) for x in (d / f"reference{k}.txt").read_text().split()] for k in range(len(a.prompt))]
    ok, lines, _ = report(a, d, prompts, want, seen)
    text = "\n".join([seen["command"], *seen["lines"], *lines]) + "\n"
    out = Path(out) if out else d / "summary-report.txt"
    out.write_text(text)
    give_back(out)
    print(text, end="", flush=True)
    return 0 if ok else 1
