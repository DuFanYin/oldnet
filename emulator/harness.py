"""Running experiments on the emulator: bring a config up, run programs in its nodes, record the
results with the code version and the host noise (run as root in the container).

Used by emulator.validate (the emulator's checks), emulator.verify, experiments.llama.baseline (llama.cpp's RPC)
and experiments.run. A Test writes to runs/<base>/<name>-<time>/: summary.txt, summary.json, the nodes' output,
and the configs it brought up. The emulator comes up and goes down in the experiment's own process
(emulator/lifecycle.py), and end_on() is the one way the experiments end on Ctrl-C, SIGTERM and SIGHUP:
through every finally, the emulator brought down.
"""
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from emulator import (
    ACTIVE,
    ROOT,
    cgroup,
    git_version,
    give_back,
    launch,
    lifecycle,
    need_root,
    network,
    new_run_dir,
    stats,
)
from emulator.cpus import sibling
from emulator.signals import ENDING, held

NOISY = 0.10            # runs with more CPU busy outside the nodes than this are flagged
SIBLING_BUSY = 0.10     # and node threads whose core's other thread was busier than this (it slows their CPU work:
                        # with the CPU emulated, not the device's time it is charged, but its steps may end late)
DILATION = 4            # pi5-class nodes: 15 x 10 GB/s / 4 = 37.5 GB/s, under what CCD 0 supplies at once
CCD0 = "0-7,32-39"      # both threads of CCD 0's 8 cores: where experiments run unless told otherwise
# tree32()'s: with all 32 nodes streaming at once a node gets ~1.75 GB/s, a Pi 5 ~10 GB/s, so links run 5.7 times
# slower (uv run -m emulator.validate calib). Right only when all nodes run at once: two nodes share each thread
# there, too many for per-node resctrl caps (docs/emulator.md).
TREE32_DILATION = 5.7


def end_on(prog):
    """From now on Ctrl-C, SIGTERM and SIGHUP raise SystemExit(128 + the signal) in the main thread, so that prog
    leaves through every finally (what it started stopped, the emulator brought down): the first says so on
    stderr; later ones are ignored, so that a second Ctrl-C does not cut that short. Every experiment's policy."""
    def ended_by(sig, frame):
        for s in ENDING:
            signal.signal(s, signal.SIG_IGN)
        os.write(2, f"{prog}: {signal.Signals(sig).name}: stopping, cleaning up first\n".encode())
        raise SystemExit(128 + sig)

    for s in ENDING:
        signal.signal(s, ended_by)


class ExperimentRecord:
    """What an experiment keeps as it goes: its directory (out), the lines it printed (lines; with log, each also
    appended to out/<log> at once), the host's noise (noise: HostNoise's records) and what goes to summary.json
    (data). What up() and HostNoise use of an experiment."""

    def __init__(self, out, log=None):
        self.out = Path(out)
        self.lines, self.data, self.noise = [], {}, []
        self._log = open(self.out / log, "a") if log else None

    def log(self, s=""):
        print(s, flush=True)
        self.lines.append(s)
        if self._log:
            self._log.write(s + "\n")
            self._log.flush()

    def close(self):
        if self._log:
            self._log.close()
            self._log = None


class ExperimentTest(ExperimentRecord):
    """an emulator check or a baseline: runs/<base>/<name>-<time>/, its summary.txt the lines it printed"""

    def __init__(self, name, base, quick=False):
        super().__init__(new_run_dir(ROOT / "runs" / base, name.replace("%", "%%") + "-%Y%m%d-%H%M%S"))
        self.name, self.quick = name, quick
        self.git = git_version(ROOT)        # the code this run used, recorded in summary.json

    def dur(self, normal, quick):
        return quick if self.quick else normal

    def save(self):
        (self.out / "summary.txt").write_text("\n".join(self.lines) + "\n")
        (self.out / "summary.json").write_text(json.dumps({"git": self.git, **self.data}, indent=1))
        give_back(self.out)


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in v.items()) + " }"
    if isinstance(v, list):
        return "[" + ", ".join(toml_value(x) for x in v) + "]"
    raise TypeError(v)


def to_toml(cfg):
    lines = [f"{k} = {toml_value(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {toml_value(vv)}" for kk, vv in v.items()]
    return "\n".join(lines) + "\n"


def access_delay_ms():
    """an access link's delay, ms: the network's (emulator/network.py), which nodes_config() gives each node's link
    unless told another"""
    return float(network.ACCESS["delay"].removesuffix("ms"))


def nodes_config(name, count, memory, dilation=DILATION, links=True, delay=None, placement="ccd",
             cpus=CCD0, device="pi5", loss=None, rate=None, topology="star", leaf_size=None,
             fabric=None, rdt=True, share=1, leaves=None):
    """A config of count nodes standing for device (emulator/devices.py), each a share of a hardware thread (1/k:
    placement "interleave" spreads neighbours over cores) on cpus (default CCD 0), memory bandwidth capped by resctrl
    at the device's / dilation (rdt False: no cap). links: one switch with the network's access links
    (emulator/network.py), or rate, delay and loss as given ("10gbit", "0.05ms", "1%"); or a tree, with access
    switches of leaf_size nodes (or as leaves gives) and the network's fabric links unless fabric ({"rate",
    "delay"}). links False: no network section. placement "ccd": both threads of a core in turn; "spread": one
    thread of every core first."""
    cfg = {"name": name, "nodes": {"count": count, "profile": "pi", "placement": placement, "cpus": cpus},
           "profiles": {"pi": {"cpu": int(share) if share >= 1 else f"1/{round(1 / share)}", "memory": memory,
                               "device": device}},
           "cpu": {"mode": "pin"}, "emulation": {"dilation": dilation, "rdt": rdt}}
    if links:
        access = dict(network.ACCESS)
        if rate is not None:
            access["rate"] = rate
        if delay is not None:
            access["delay"] = delay
        if loss is not None:
            access["loss"] = loss
        cfg["network"] = {"topology": topology, "access": access}
        if topology != "star":
            if leaves is not None:
                cfg["network"]["leaves"] = list(leaves)
            else:
                cfg["network"]["leaf_size"] = leaf_size
            cfg["network"]["fabric"] = fabric or dict(network.FABRIC)
    return cfg


def tree32(dilation=TREE32_DILATION):
    """The emulator's reference config: 32 pi5 nodes (half a CPU each, two per thread) on CCD 0, 8 on each of 4 access
    switches under a core switch, the network's links (emulator/network.py), at its time dilation unless another is
    given (named for it then). What `emulator check` and `up` take without a config, and the emulator's own checks
    (emulator.validate)."""
    return {"name": "tree32" if dilation == TREE32_DILATION else f"tree32-d{dilation:g}".replace(".", "p"),
            "nodes": {"count": 32, "profile": "pi5", "placement": "ccd", "cpus": CCD0},
            "network": {"topology": "tree", "leaf_size": 8, "access": dict(network.ACCESS),
                        "fabric": dict(network.FABRIC)},
            "cpu": {"mode": "pin"}, "emulation": {"dilation": dilation}}


@contextmanager
def up(t, cfg, log=None):
    """Bring up cfg (a dict, written next to the results, or a config path) in this process, and bring it down
    however the block ends; neither is cut short by a signal (emulator/lifecycle.py). log: where the emulator's
    lines go (none by default). Something the teardown could not remove is printed, and raised (NotDownError) unless
    the block is already ending on an error."""
    if isinstance(cfg, dict):
        path = t.out / f"{cfg['name']}.toml"
        path.write_text(to_toml(cfg))
    else:
        path = Path(cfg)
    say = log or (lambda s: None)
    st = None
    try:
        with held():
            st = lifecycle.up(path, say)
        yield st
    except BaseException:
        if st is not None:
            _down(say, raising=False)
        raise
    if st is not None:
        _down(say, raising=True)


def _down(log, raising):
    try:
        lifecycle.down(log)
    except lifecycle.NotDownError as e:
        print(f"emulator: {e}", file=sys.stderr, flush=True)
        if raising:
            raise


def spawn(t, st, node_id, cmd, tag):
    """Start cmd in a node (its namespace, cgroup and CPUs); output to <tag>.n<id>.out."""
    cluster = st["cluster"]
    out = t.out / f"{tag}.n{node_id}.out"
    with open(out, "w") as f:
        p = subprocess.Popen(launch.argv(cluster, cluster["nodes"][node_id], cmd),
                             stdout=f, stderr=subprocess.STDOUT)
    p.out_path = out
    return p


def collect(procs, parse=True):
    """{id: Popen} -> {id: last output line as JSON (or the whole output)}; every node must exit 0."""
    res = {}
    for i, p in procs.items():
        rc = p.wait()
        text = p.out_path.read_text()
        if rc != 0:
            raise RuntimeError(f"node {i} exited {launch.exit_code(rc)}:\n{text[-2000:]}")
        res[i] = json.loads(text.strip().splitlines()[-1]) if parse else text
    return res


def node_usage(cluster):
    """CPU time of the node cgroups (usec): summed ({"usage_usec", "user_usec", "system_usec"}), and
    each node's usage_usec ({node id: usec})"""
    tot = {"usage_usec": 0, "user_usec": 0, "system_usec": 0}
    each = {}
    for n in cluster["nodes"]:
        v = stats.keyed(cgroup.NODES / n["ns"] / "cpu.stat")
        for k in tot:
            tot[k] += v.get(k, 0)
        each[n["id"]] = v.get("usage_usec", 0)
    return tot, each


def thread_use(busy, used, pinned, burn, dt):
    """Per thread that nodes are pinned to, shares of dt seconds: busy (all of it, from /proc/stat), nodes (every
    node pinned to it, ours), burn (its burner, ours too, at the lowest priority) and others (the rest: other
    users of the host, interrupts and softirqs; not below 0). busy: {cpu: s}; used: {node: s of CPU};
    pinned: {node: the one CPU it is pinned to}; burn: {cpu: s}. Returns {cpu: {busy, nodes, burn, others}}."""
    ours = {}
    for i, c in pinned.items():
        ours[c] = ours.get(c, 0.0) + used.get(i, 0.0)
    out = {}
    for c in sorted(ours):
        b, n, u = busy.get(c, 0.0), ours[c], burn.get(c, 0.0)
        out[c] = {"busy": round(b / dt, 4), "nodes": round(n / dt, 4), "burn": round(u / dt, 4),
                  "others": round(max(0.0, b - n - u) / dt, 4)}
    return out


class HostNoise:
    """CPU time on the experiment's CPUs not charged to any node cgroup (nor to the burners) while it runs:
    other users of the shared host, plus interrupts and softirqs (network processing) that land there
    (other_cpu). Also per thread that nodes are pinned to (thread_use()): how busy it was in all, by our nodes, by
    its burner and by others; and how busy the other thread of its core was (whoever ran there: it shares the
    core) and whether nodes of ours are pinned there too."""

    def __init__(self, t, st, tag):
        self.t, self.cluster, self.tag = t, st["cluster"], tag
        self.cpus = stats.parse_list(self.cluster["cpu"]["cpus"])
        self.node_cpu = {n["id"]: stats.parse_list(n["cpus"]) for n in self.cluster["nodes"]}

    def __enter__(self):
        self.ps, (self.nu, self.each), self.t0 = stats.proc_stat(), node_usage(self.cluster), time.monotonic()
        self.burn = cgroup.burn_usage()
        return self

    def __exit__(self, *exc):
        ps, (nu, each), t1 = stats.proc_stat(), node_usage(self.cluster), time.monotonic()
        tick, dt = os.sysconf("SC_CLK_TCK"), t1 - self.t0
        busy = {c: (stats.busy(ps[c]) - stats.busy(self.ps[c])) / tick for c in ps if c in self.ps}
        burn = {c: (u - self.burn.get(c, 0)) / 1e6 for c, u in cgroup.burn_usage().items()}    # ours, idle
        other = max(0.0, sum(busy.get(c, 0.0) for c in self.cpus) - (nu["usage_usec"] - self.nu["usage_usec"]) / 1e6
                    - sum(burn.values())) / (len(self.cpus) * dt)
        pinned = {i: cs[0] for i, cs in self.node_cpu.items() if len(cs) == 1}
        used = {i: (each[i] - self.each.get(i, 0)) / 1e6 for i in each}
        threads = []
        for c, x in thread_use(busy, used, pinned, burn, dt).items():
            s = sibling(c)
            threads.append({"cpu": c, **x, "sibling": s, "sibling_nodes": s in pinned.values(),
                            "sibling_busy": round(busy[s] / dt, 4) if s in busy else None})
        self.t.noise.append({"tag": self.tag, "other_cpu": round(other, 4), "threads": threads})
        return False


def run_nodes(t, st, cmds, tag, parse=True):
    """Run cmds {id: argv} in their nodes at once, recording the host noise meanwhile."""
    with HostNoise(t, st, tag):
        return collect({i: spawn(t, st, i, c, tag) for i, c in cmds.items()}, parse)


def noise_lines(noise):
    """the lines that say what HostNoise recorded (its records, a list)"""
    xs = [n["other_cpu"] for n in noise]
    if not xs:
        return []
    worst = max(noise, key=lambda n: n["other_cpu"])
    out = [f"== CPU busy outside the node cgroups on the experiment's CPUs (other host users, irq, "
           f"softirq), per run: mean {statistics.mean(xs):.1%}, max {worst['other_cpu']:.1%} ({worst['tag']})"]
    noisy = [n for n in noise if n["other_cpu"] > NOISY]
    if noisy:
        out.append(f"   over {NOISY:.0%} (treat with care or rerun): " +
                   ", ".join(f"{n['tag']} {n['other_cpu']:.0%}" for n in noisy))
    for n in noise:
        ths = n.get("threads")
        if ths:
            w = max(ths, key=lambda x: x["others"])
            free = [x for x in ths if not x["sibling_nodes"] and x["sibling_busy"] is not None]
            line = (f"   {n['tag']}: per thread of our nodes, others up to {w['others']:.1%} (CPU {w['cpu']}: busy "
                    f"{w['busy']:.1%}, our nodes {w['nodes']:.1%}, burner {w['burn']:.1%}), mean "
                    f"{statistics.mean(x['others'] for x in ths):.1%}")
            if free:
                f = max(free, key=lambda x: x["sibling_busy"])
                line += (f"; their core's other thread, free of nodes, busy up to {f['sibling_busy']:.1%} "
                         f"(CPU {f['sibling']})")
            else:
                line += "; every other thread of their cores holds nodes too"
            out.append(line)
            busy = sorted((x for x in free if x["sibling_busy"] > SIBLING_BUSY), key=lambda x: -x["sibling_busy"])
            if busy:
                out.append(f"   {n['tag']}: over {SIBLING_BUSY:.0%} on the core's other thread of {len(busy)} of "
                           f"{len(ths)} node threads (it slows their CPU work: emulated, their steps may end late, "
                           f"which the report says; else treat with care or rerun): " +
                           ", ".join(f"CPU {x['cpu']} ({x['sibling']} {x['sibling_busy']:.0%})" for x in busy[:8]) +
                           (", ..." if len(busy) > 8 else ""))
    return out


def log_noise(t):
    for line in noise_lines(t.noise):
        t.log(line)
    t.data["other_cpu"] = t.noise


def needs_root_and_nothing_up(prog):
    need_root(prog)
    if ACTIVE.exists():
        sys.exit(f"{prog}: something is up: run `uv run -m emulator down` first")
