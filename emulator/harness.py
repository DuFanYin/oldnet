"""Running experiments on the emulator: bring a config up, run programs in its nodes, record the
results with the code version and the host noise (run as root in the container).

Used by emulator.validate (the emulator's checks), experiments.baseline_llama (llama.cpp's RPC),
experiments.run and the first phase's runtime. Each run writes to runs/<base>/<name>-<time>/: summary.txt,
summary.json, the nodes' output, and the configs it brought up.
"""
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

from emulator import ACTIVE, ROOT, cgroup, give_back, launch, need_root, rdt
from emulator import cpus as cpumod

NOISY = 0.10            # runs with more CPU busy outside the nodes than this are flagged
DILATION = 4            # pi5-class nodes: 15 x 10 GB/s / 4 = 37.5 GB/s, under what CCD 0 supplies at once
CCD0 = "0-7,32-39"      # both threads of CCD 0's 8 cores: where experiments run unless told otherwise


class Test:
    def __init__(self, name, base, quick=False):
        self.name, self.quick = name, quick
        while True:             # a run started in the same second as another waits for the next one
            self.out = ROOT / "runs" / base / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
            if not self.out.exists():
                break
            time.sleep(1)
        self.out.mkdir(parents=True)
        self.lines, self.data, self.noise = [], {}, []
        self.git = git_version(ROOT)        # the code this run used, recorded in summary.json

    def log(self, s=""):
        print(s, flush=True)
        self.lines.append(s)

    def dur(self, normal, quick):
        return quick if self.quick else normal

    def save(self):
        (self.out / "summary.txt").write_text("\n".join(self.lines) + "\n")
        (self.out / "summary.json").write_text(json.dumps({"git": self.git, **self.data}, indent=1))
        give_back(self.out)


def git_version(repo):
    """Commit of a git tree, with -dirty if it has uncommitted changes (run as root on a tree owned by
    the host user, hence safe.directory)."""
    p = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "describe", "--always", "--dirty",
                        "--abbrev=7"], capture_output=True, text=True)
    return p.stdout.strip() or None


def emulator(*args):
    """The emulator's command line (emulator/__main__.py), e.g. emulator("up", path); its output."""
    p = subprocess.run([sys.executable, "-m", "emulator", *map(str, args)], cwd=ROOT, text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"emulator {' '.join(map(str, args))} failed:\n{p.stderr}{p.stdout}")
    return p.stdout


def toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(v)


def to_toml(cfg):
    lines = [f"{k} = {toml_value(v)}" for k, v in cfg.items() if not isinstance(v, dict)]
    for k, v in cfg.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {toml_value(vv)}" for kk, vv in v.items()]
    return "\n".join(lines) + "\n"


def config_file(name):
    with open(ROOT / "emulator" / "topologies" / name, "rb") as fh:
        return tomllib.load(fh)


def pi_nodes(name, count, memory, dilation=DILATION, links=True, delay=None, initcwnd=None, placement="ccd",
             cpus=CCD0, device="pi5", loss=None, rate=None, topology="star", leaf_size=None, spines=None,
             fabric=None, rdt=True, share=1):
    """count nodes standing for device (emulator/devices.py): one hardware thread each, memory bandwidth
    capped by resctrl at the device's / dilation with 2 MB of L3 (also with dilation 1: a device slower
    than the host, emulator/devices.py), all on one switch with emulator/topologies/tree32.toml's access links (1 Gbit,
    0.2 ms; rate, delay and loss if given,
    e.g. "10gbit", "0.05ms", "1%") unless links is False; or another topology (emulator/network.py) of
    access switches of leaf_size nodes, with tree32's fabric links unless fabric is given ({"rate",
    "delay"}), and spines for leaf-spine. placement "ccd"
    puts nodes on both threads of a core in turn, "spread" on one thread of every core first. cpus:
    CCD 0 unless given (the container may have more; the host is shared, so wider runs are chosen).
    rdt False: no memory bandwidth cap (resctrl gives 15 groups a CCD; for testing what nodes do,
    not how fast). share: of a hardware thread per node, 1/k for more nodes than threads (placement
    "interleave": nodes next to each other on different cores)."""
    cfg = {"name": name, "nodes": {"count": count, "profile": "pi", "placement": placement, "cpus": cpus},
           "profiles": {"pi": {"cpu": int(share) if share >= 1 else f"1/{round(1 / share)}", "memory": memory,
                               "device": device}},
           "cpu": {"mode": "pin"}, "emulation": {"dilation": dilation, "rdt": rdt}}
    if links:
        access = dict(config_file("tree32.toml")["network"]["access"])
        if rate is not None:
            access["rate"] = rate
        if delay is not None:
            access["delay"] = delay
        if loss is not None:
            access["loss"] = loss
        cfg["network"] = {"topology": topology, "access": access}
        if topology != "star":
            cfg["network"]["leaf_size"] = leaf_size
            cfg["network"]["fabric"] = fabric or dict(config_file("tree32.toml")["network"]["fabric"])
        if topology == "leaf-spine":
            cfg["network"]["spines"] = spines
        if initcwnd:
            cfg["network"]["initcwnd"] = initcwnd
    return cfg


@contextmanager
def up(t, cfg):
    """Bring up cfg (a dict, written next to the results, or a config path); always bring it down."""
    if isinstance(cfg, dict):
        path = t.out / f"{cfg['name']}.toml"
        path.write_text(to_toml(cfg))
    else:
        path = Path(cfg)
    emulator("up", path)
    try:
        yield json.loads(ACTIVE.read_text())
    finally:
        emulator("down")


def spawn(t, st, node_id, cmd, tag):
    """Start cmd in a node (its namespace, cgroup and CPUs); output to <tag>.n<id>.out."""
    topo = st["topo"]
    out = t.out / f"{tag}.n{node_id}.out"
    with open(out, "w") as f:
        p = subprocess.Popen(launch.argv(topo, topo["nodes"][node_id], cmd),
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


def proc_stat(cpus):
    names = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
    want, tot = {f"cpu{c}" for c in cpus}, [0] * len(names)
    for line in open("/proc/stat"):
        f = line.split()
        if f[0] in want:
            for i in range(len(names)):
                tot[i] += int(f[1 + i])
    return dict(zip(names, tot, strict=True))


def node_usage(topo):
    """CPU time of the node cgroups (usec): summed ({"usage_usec", "user_usec", "system_usec"}), and
    each node's usage_usec ({node id: usec})"""
    tot = {"usage_usec": 0, "user_usec": 0, "system_usec": 0}
    each = {}
    for n in topo["nodes"]:
        for line in (cgroup.NODES / n["ns"] / "cpu.stat").read_text().splitlines():
            k, v = line.split()
            if k in tot:
                tot[k] += int(v)
            if k == "usage_usec":
                each[n["id"]] = int(v)
    return tot, each


def cpu_busy():
    """{cpu: busy ticks} for every logical CPU (all but idle and iowait)"""
    out = {}
    for line in open("/proc/stat"):
        f = line.split()
        if f[0].startswith("cpu") and f[0] != "cpu":
            v = list(map(int, f[1:9]))
            out[int(f[0][3:])] = sum(v) - v[3] - v[4]
    return out


def sibling(cpu):
    """the other hardware thread of cpu's core, or None"""
    p = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
    others = [c for c in cpumod.parse_list(p.read_text().strip()) if c != cpu] if p.exists() else []
    return others[0] if others else None


class Noise:
    """CPU time on the experiment's CPUs not charged to any node cgroup (nor to the burners) while it runs:
    other users of the shared host, plus interrupts and softirqs (network processing) that land there. Also,
    per node, the same on its own CPU, and how busy the other thread of its core was (whoever ran
    there: it shares the core) and whether a node of ours is pinned there."""

    def __init__(self, t, st, tag):
        self.t, self.topo, self.tag = t, st["topo"], tag
        self.cpus = cpumod.parse_list(self.topo["cpu"]["cpus"])
        self.node_cpu = {n["id"]: cpumod.parse_list(n["cpus"]) for n in self.topo["nodes"]}

    def __enter__(self):
        self.ps, (self.nu, self.each), self.t0 = proc_stat(self.cpus), node_usage(self.topo), time.monotonic()
        self.cb = cpu_busy()
        self.burn = cgroup.burn_usage()
        return self

    def __exit__(self, *exc):
        ps, (nu, each), t1 = proc_stat(self.cpus), node_usage(self.topo), time.monotonic()
        cb = cpu_busy()
        tick, dt = os.sysconf("SC_CLK_TCK"), t1 - self.t0
        busy = sum(ps[k] - self.ps[k] for k in ps if k not in ("idle", "iowait")) / tick
        burn = {c: (u - self.burn.get(c, 0)) / 1e6 for c, u in cgroup.burn_usage().items()}    # ours, idle
        other = max(0.0, busy - (nu["usage_usec"] - self.nu["usage_usec"]) / 1e6 - sum(burn.values())) / (
            len(self.cpus) * dt)
        pinned = {c: i for i, cs in self.node_cpu.items() if len(cs) == 1 for c in cs}
        nodes = []
        for i, cs in self.node_cpu.items():
            if len(cs) != 1:            # per node only for nodes with a CPU of their own
                continue
            c = cs[0]
            s = sibling(c)
            mine = (each[i] - self.each[i]) / 1e6
            nodes.append({"id": i, "cpu": c, "busy": round(mine / dt, 4),
                          "other": round(max(0.0, (cb[c] - self.cb[c]) / tick - mine - burn.get(c, 0)) / dt, 4),
                          "sibling": s, "sibling_node": pinned.get(s),
                          "sibling_busy": round((cb[s] - self.cb[s]) / tick / dt, 4) if s is not None else None})
        self.t.noise.append({"tag": self.tag, "other_cpu": round(other, 4), "nodes": nodes})
        return False


def run_nodes(t, st, cmds, tag, parse=True):
    """Run cmds {id: argv} in their nodes at once, recording the host noise meanwhile."""
    with Noise(t, st, tag):
        return collect({i: spawn(t, st, i, c, tag) for i, c in cmds.items()}, parse)


def log_noise(t):
    xs = [n["other_cpu"] for n in t.noise]
    if xs:
        worst = max(t.noise, key=lambda n: n["other_cpu"])
        t.log(f"== CPU busy outside the node cgroups on the experiment's CPUs (other host users, irq, "
              f"softirq), per run: mean {statistics.mean(xs):.1%}, max {worst['other_cpu']:.1%} ({worst['tag']})")
        noisy = [n for n in t.noise if n["other_cpu"] > NOISY]
        if noisy:
            t.log(f"   over {NOISY:.0%} (treat with care or rerun): " +
                  ", ".join(f"{n['tag']} {n['other_cpu']:.0%}" for n in noisy))
        for n in t.noise:
            if n.get("nodes"):
                on_own = max(x["other"] for x in n["nodes"])
                free = [x for x in n["nodes"] if x["sibling_node"] is None and x["sibling_busy"] is not None]
                t.log(f"   {n['tag']}: others on a node's own CPU up to {on_own:.1%}" +
                      (f"; on the free other thread of its core up to {max(x['sibling_busy'] for x in free):.1%}"
                       if free else "; every other thread holds a node"))
    t.data["other_cpu"] = t.noise


class AnonPeak:
    """Each node's most anonymous memory while it lasts (its cgroup's memory.stat anon, read every
    interval s): what its process holds, without the page cache its file reads leave, which memory.peak
    counts. .peak: bytes per node."""

    def __init__(self, topo, interval=2.0):
        self.topo, self.interval = topo, interval
        self.peak = [0] * len(topo["nodes"])
        self._stop = threading.Event()

    def sample(self):
        for i, n in enumerate(self.topo["nodes"]):
            try:
                stat = (cgroup.NODES / n["ns"] / "memory.stat").read_text()
            except OSError:
                continue
            anon = next((int(line.split()[1]) for line in stat.splitlines() if line.startswith("anon ")), 0)
            self.peak[i] = max(self.peak[i], anon)

    def _run(self):
        while not self._stop.wait(self.interval):
            self.sample()

    def __enter__(self):
        self.sample()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.sample()
        return False


def mbm_bytes(topo):
    """per node, the bytes it has read from memory so far: MBM's mbm_total_bytes of its resctrl group in
    its CCD's L3 domain (a group spans the k-th CPU set of every CCD); None where no counter is
    available or another node of its CCD shares its group"""
    def l3(n):      # its CCD's L3 id; no id, no counter (OSError)
        cpu = cpumod.parse_list(n["cpus"])[0]
        return int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/id").read_text())

    try:
        where = [(n["rdt"], l3(n)) for n in topo["nodes"]]
    except (KeyError, OSError, ValueError):
        return [None] * len(topo["nodes"])
    out = []
    for group, dom in where:
        try:
            out.append(None if where.count((group, dom)) > 1 else
                       int((rdt.group_dir(group) / "mon_data" / f"mon_L3_{dom:02d}" / "mbm_total_bytes").read_text()))
        except (OSError, ValueError):
            out.append(None)
    return out


def needs_root_and_nothing_up(prog):
    need_root(prog)
    if ACTIVE.exists():
        sys.exit(f"{prog}: something is up: run `uv run -m emulator down` first")
