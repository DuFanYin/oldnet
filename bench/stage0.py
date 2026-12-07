#!/usr/bin/env python3
"""Stage 0 checks and microbenchmarks at small scale (run as root in the swarm container).

  docker exec -u root swarm uv run bench/stage0.py cgroup v1 v5   # or: all
  docker exec -u root swarm uv run bench/stage0.py v2 --quick     # short runs, to try things out

Nothing may be up before. Each test brings up the configs it needs one after
another, runs the programs from bench/build inside the nodes (through
sim/build/launch, so in each node's network namespace and cgroup, with the
configured slice), and writes every node's raw output, summary.txt and
summary.json to runs/stage0/<test>-<time>/.

  cgroup  every node in its own cgroup and on its CPUs; a node over memory.max is
          OOM-killed and no other node is; the slice launch sets is the one in use
  calib   memory bandwidth per node at configs/tree32.toml's density, against the
          profile's mem_bw: the time dilation that config should use
  v1      CPU share accuracy: Q4 matvec throughput with 1, 2, 4, 8 nodes per CPU,
          share and quota mode; then placement (one node per core vs both SMT threads)
  v2      scheduling pauses of a busy node and wake-up delay of a sleeping one,
          over nodes per CPU and slice
  v3      memory bandwidth per node (triad, streaming read) as the node count grows
  v4      Q4 matvec throughput over working set size and node count: what L3 adds
  v5      network: ping on every neighbour pair, one-way delay of 4 KB messages
          between all nodes at three loads with the host CPU they cost, and
          iperf3 with 16 flows at once (tree32 without time dilation)
  dilation the v5 network checks on configs/tree32.toml with its time dilation,
          reported in emulated time (wall clock / dilation)
"""
import argparse
import json
import os
import statistics
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "sim"))
sys.dont_write_bytecode = True
import cgroup  # noqa: E402
import cpus as cpumod  # noqa: E402
import run  # noqa: E402
import topo as topomod  # noqa: E402

SWARM = ROOT / "sim" / "swarm"
BUILD = ROOT / "bench" / "build"
ACTIVE = ROOT / "runs" / "active.json"
CCD0 = "0-7,32-39"      # the container's normal cpuset: both threads of CCD 0's 8 cores
CORES8 = "0-7"          # one thread of each of those cores
CORES4 = "0-3"
NOISY = 0.10            # runs with more CPU busy outside the nodes than this are flagged


# ---------------------------------------------------------------- plumbing

class Test:
    def __init__(self, name, quick, base="stage0"):
        self.name, self.quick = name, quick
        self.out = ROOT / "runs" / base / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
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
        owner = ROOT.stat()
        for p in [self.out, *self.out.rglob("*")]:      # leave the results to the repo's owner
            os.chown(p, owner.st_uid, owner.st_gid)


def git_version(repo):
    """Commit of a git tree, with -dirty if it has uncommitted changes (run as root on a tree owned by
    the host user, hence safe.directory)."""
    p = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(repo), "describe", "--always", "--dirty",
                        "--abbrev=7"], capture_output=True, text=True)
    return p.stdout.strip() or None


def die(msg):
    print(f"stage0: {msg}", file=sys.stderr)
    sys.exit(1)


def swarm(*args):
    p = subprocess.run([str(SWARM), *map(str, args)], text=True, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"swarm {' '.join(map(str, args))} failed:\n{p.stderr}{p.stdout}")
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


def config(name, count, cpus, share, placement="pack", mode="share", slice_=None, memory="512M"):
    c = {"name": name,
         "nodes": {"count": count, "profile": "bench", "placement": placement, "cpus": cpus},
         "profiles": {"bench": {"cpu": share, "memory": memory}},
         "cpu": {"mode": mode}}
    if slice_:
        c["cpu"]["slice"] = slice_
    return c


@contextmanager
def up(t, cfg):
    """Bring up cfg (a dict, written next to the results, or a config path); always bring it down."""
    if isinstance(cfg, dict):
        path = t.out / f"{cfg['name']}.toml"
        path.write_text(to_toml(cfg))
    else:
        path = Path(cfg)
    swarm("up", path)
    try:
        yield json.loads(ACTIVE.read_text())
    finally:
        swarm("down")


def spawn(t, st, node_id, cmd, tag):
    topo = st["topo"]
    out = t.out / f"{tag}.swn{node_id}.out"
    with open(out, "w") as f:
        p = subprocess.Popen(run.launch_argv(topo, topo["nodes"][node_id], cmd),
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
            raise RuntimeError(f"node {i} exited {run.exit_code(rc)}:\n{text[-2000:]}")
        res[i] = json.loads(text.strip().splitlines()[-1]) if parse else text
    return res


def run_nodes(t, st, cmds, tag, parse=True):
    """Run cmds {id: argv} in their nodes at once. Also records how busy the experiment's CPUs
    were with work not charged to any node cgroup: other users of the shared host, plus
    interrupts and softirqs (network processing) that land there."""
    topo = st["topo"]
    cpus = cpumod.parse_list(topo["cpu"]["cpus"])
    ps0, nu0, t0 = proc_stat(cpus), node_usage(topo), time.monotonic()
    res = collect({i: spawn(t, st, i, c, tag) for i, c in cmds.items()}, parse)
    ps1, nu1, t1 = proc_stat(cpus), node_usage(topo), time.monotonic()
    tick = os.sysconf("SC_CLK_TCK")
    busy = sum(ps1[k] - ps0[k] for k in ps0 if k not in ("idle", "iowait")) / tick
    other = max(0.0, busy - (nu1["usage_usec"] - nu0["usage_usec"]) / 1e6) / (len(cpus) * (t1 - t0))
    t.noise.append({"tag": tag, "other_cpu": round(other, 4)})
    return res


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
    t.data["other_cpu"] = t.noise


def start_at(delay=2.0):
    """A common start time on CLOCK_MONOTONIC, which every node shares with us."""
    return time.monotonic_ns() + int(delay * 1e9)


def late(res):
    return max(r.get("late_us", 0) for r in res.values())


def by_cpu(topo):
    """Node ids grouped by the CPU list they are pinned to."""
    groups = {}
    for n in topo["nodes"]:
        groups.setdefault(n["cpus"], []).append(n["id"])
    return list(groups.values())


def hist_merge(hs):
    m = {"b": {}, "over": 0, "max_us": 0.0, "count": 0, "sum_us": 0.0}
    for h in hs:
        for us, c in h["b"]:
            m["b"][us] = m["b"].get(us, 0) + c
        m["over"] += h["over"]
        m["max_us"] = max(m["max_us"], h["max_us"])
        m["count"] += h["count"]
        m["sum_us"] += h["sum_us"]
    return m


def hist_stats(h):
    """Percentiles in us (bucket k holds [k, k+1) us)."""
    n = h["count"]
    if not n:
        return {"count": 0}
    keys = sorted(h["b"])

    def pct(p):
        acc = 0
        for k in keys:
            acc += h["b"][k]
            if acc >= p / 100 * n:
                return k
        return h["max_us"]
    return {"count": n, "mean": round(h["sum_us"] / n, 1), "p50": pct(50), "p90": pct(90),
            "p99": pct(99), "p999": pct(99.9), "max": round(h["max_us"], 1)}


def fmt_stats(s):
    if not s["count"]:
        return "none"
    return (f"n={s['count']} mean {s['mean']} p50 {s['p50']} p90 {s['p90']} p99 {s['p99']} "
            f"p99.9 {s['p999']} max {s['max']} us")


def spread_stats(xs):
    return {"mean": round(statistics.mean(xs), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}


# ---------------------------------------------------------------- cgroup

def t_cgroup(t):
    with up(t, ROOT / "configs" / "tree32.toml") as st:
        topo = st["topo"]
        nodes = topo["nodes"]
        res = run_nodes(t, st, {n["id"]: ["sh", "-c", "cat /proc/self/cgroup; nproc; "
                                          "grep Cpus_allowed_list /proc/self/status"] for n in nodes},
                        "where", parse=False)
        bad = []
        for n in nodes:
            lines = res[n["id"]].split()
            cg, cpus = lines[0], lines[-1]
            if cg != f"0::/swarm/{n['ns']}" or cpumod.parse_list(cpus) != cpumod.parse_list(n["cpus"]):
                bad.append(f"{n['ns']}: {cg} on {cpus}, want {n['cpus']}")
        t.log(f"== placement: {len(nodes)} nodes, {len(bad)} wrong" + "".join("\n  " + b for b in bad))
        t.data["placement_wrong"] = bad

        # memory: one node allocates half a GiB more than its memory.max
        victim, other = 1, 0
        limit = int((cgroup.SWARM / nodes[victim]["ns"] / "memory.max").read_text())

        def ooms():
            return {n["id"]: int(dict(l.split() for l in (cgroup.SWARM / n["ns"] / "memory.events")
                                      .read_text().splitlines())["oom_kill"]) for n in nodes}
        before = ooms()
        p = spawn(t, st, victim, ["python3", "-c", f"a = bytearray({limit + (512 << 20)}); print('allocated')"],
                  "oom")
        rc = run.exit_code(p.wait())
        after = ooms()
        killed = {i: after[i] - before[i] for i in after if after[i] != before[i]}
        alive = run.exit_code(spawn(t, st, other, ["true"], "alive").wait())
        t.log(f"== memory: node {victim} allocates {(limit >> 20) + 512} MiB over a {limit >> 20} MiB "
              f"memory.max: exit {rc} (137 = SIGKILL), oom kills by node {killed}; node {other} runs: exit {alive}")
        t.data["memory"] = {"exit": rc, "oom_kills": killed, "other_exit": alive}

        # slice: what launch -s sets is what the process runs with
        got = {}
        for s in (0, 300, 1000):
            topo_s = dict(topo, cpu=dict(topo["cpu"], slice_us=s))
            out = t.out / f"slice-{s}.out"
            with open(out, "w") as f:
                subprocess.run(run.launch_argv(topo_s, nodes[0], ["grep", "se.slice", "/proc/self/sched"]),
                               stdout=f, check=True)
            got[s] = int(out.read_text().split(":")[1]) // 1000
        t.log("== slice: launch -s -> se.slice: " +
              ", ".join(f"{'default' if s == 0 else f'{s} us'} -> {v} us" for s, v in got.items()))
        t.data["slice_us"] = got


# ---------------------------------------------------------------- v1

def matvec(t, st, mb, d, tag, ids=None):
    s = start_at()
    ids = ids if ids is not None else [n["id"] for n in st["topo"]["nodes"]]
    r = run_nodes(t, st, {i: [BUILD / "vb_matvec", "--mb", mb, "--start", s, "--dur", d] for i in ids}, tag)
    return [r[i]["weight_gbs"] for i in sorted(r)], late(r)


def v1(t):
    d = t.dur(5, 1)
    sizes = (0.5, 48)
    t.log(f"== share accuracy: Q4 matvec, {d} s, CPUs {CORES4} (4 cores, one thread each); per node "
          f"0.5 MB (fits L2: CPU only) and 48 MB (above L3: memory too)")
    t.log("expected per node = (1 node per CPU, share mode, same size) / nodes per CPU")
    base, rows = {}, []
    for mode in ("share", "quota"):
        for k in (1, 2, 4, 8):
            name = f"s0-v1-{mode}-{k}"
            with up(t, config(name, 4 * k, CORES4, 1 / k, mode=mode)) as st:
                runs = {mb: matvec(t, st, mb, d, f"{name}-{mb}") for mb in sizes}
            for mb, (g, lt) in runs.items():
                base.setdefault(mb, statistics.mean(g))
                exp = base[mb] / k
                errs = [x / exp - 1 for x in g]
                row = {"mode": mode, "per_cpu": k, "mb": mb, "nodes": len(g), "gbs": spread_stats(g),
                       "expected": round(exp, 3), "err_mean": round(statistics.mean(errs), 4),
                       "err_worst": round(max(errs, key=abs), 4), "late_us": lt}
                rows.append(row)
                t.log(f"{mode:5} {k} per CPU, {len(g):2} nodes, {mb:4} MB: GB/s per node mean "
                      f"{row['gbs']['mean']:6.3f} min {row['gbs']['min']:6.3f} max {row['gbs']['max']:6.3f}, "
                      f"expected {exp:6.3f}; error mean {row['err_mean']:+.1%} worst {row['err_worst']:+.1%}")
    t.data["share"] = rows

    t.log(f"== placement: one node per logical CPU, 1 CPU each, on {CCD0}")
    rows = []
    for placement, count in (("spread", 8), ("pack", 8), ("pack", 16)):
        name = f"s0-v1-{placement}-{count}"
        with up(t, config(name, count, CCD0, 1, placement=placement)) as st:
            cores = len({c for n in st["topo"]["nodes"] for c in [n["cpus"]]})
            for mb in (0.5, 48):
                g, _ = matvec(t, st, mb, d, f"{name}-{mb}")
                rows.append({"placement": placement, "nodes": count, "mb": mb, "gbs": spread_stats(g),
                             "total": round(sum(g), 2)})
                t.log(f"{placement:6} {count:2} nodes ({cores} CPUs), {mb:4} MB: GB/s per node mean "
                      f"{statistics.mean(g):.2f} (min {min(g):.2f}, max {max(g):.2f}), total {sum(g):.1f}")
    t.data["placement"] = rows


# ---------------------------------------------------------------- v2

def v2(t):
    d = t.dur(5, 1)
    t.log(f"== pauses and wake-ups, nodes on CPUs {CORES8} (8 cores, one thread each), {d} s per run")
    t.log("hiccup: every node spins; a gap over 20 us between clock reads is a pause")
    t.log("wake:   one node per CPU sleeps to 1 ms deadlines, the others on its CPU spin")
    rows = []
    for k in (1, 2, 4):
        for sl in ("default", "1ms", "0.3ms"):
            name = f"s0-v2-{k}-{sl.replace('.', '')}"
            with up(t, config(name, 8 * k, CORES8, 1 / k, slice_=sl)) as st:
                ids = [n["id"] for n in st["topo"]["nodes"]]
                s = start_at()
                hic = run_nodes(t, st, {i: [BUILD / "vb_tick", "--mode", "hiccup", "--start", s, "--dur", d]
                                        for i in ids}, f"{name}-hiccup")
                wakers = [g[0] for g in by_cpu(st["topo"])]
                s = start_at()
                cmds = {i: [BUILD / "vb_tick", "--mode", "wake" if i in wakers else "hiccup",
                            "--start", s, "--dur", d] for i in ids}
                wk = run_nodes(t, st, cmds, f"{name}-wake")
            pauses = hist_stats(hist_merge([r["hist"] for r in hic.values()]))
            ran = [r["ran"] for r in hic.values()]
            wake = hist_stats(hist_merge([wk[i]["hist"] for i in wakers]))
            row = {"per_cpu": k, "slice": sl, "pauses": pauses,
                   "pauses_per_node_s": round(pauses["count"] / len(ids) / d, 1),
                   "ran": spread_stats(ran), "wake": wake, "late_us": max(late(hic), late(wk))}
            rows.append(row)
            t.log(f"{k} per CPU, slice {sl:7}: ran {row['ran']['mean']:.3f} of the time "
                  f"(expected {1 / k:.3f}); pauses {row['pauses_per_node_s']}/s per node: {fmt_stats(pauses)}")
            t.log(f"{'':25}wake-up delay: {fmt_stats(wake)}")
    t.data["runs"] = rows


# ---------------------------------------------------------------- v3

def v3(t):
    d = t.dur(5, 1)
    t.log(f"== memory bandwidth, nodes on {CCD0} (one CCD, 32 MB L3), spread placement, {d} s per run")
    t.log("triad: 3 arrays of 32 MB per node; read: one 256 MB buffer per node")
    rows = []
    for count in (1, 2, 4, 8, 16, 32):
        share = 1 if count <= 16 else 0.5
        name = f"s0-v3-{count}"
        with up(t, config(name, count, CCD0, share, placement="spread")) as st:
            for mode, mb in (("triad", 32), ("read", 256)):
                s = start_at()
                r = run_nodes(t, st, {n["id"]: [BUILD / "vb_stream", "--mode", mode, "--mb", mb,
                                                "--start", s, "--dur", d] for n in st["topo"]["nodes"]},
                              f"{name}-{mode}")
                g = [r[i]["gbs"] for i in sorted(r)]
                rows.append({"nodes": count, "share": share, "mode": mode, "per_node": spread_stats(g),
                             "total": round(sum(g), 2), "late_us": late(r)})
                t.log(f"{count:2} nodes x {share} CPU, {mode:5}: per node mean {statistics.mean(g):6.2f} GB/s "
                      f"(min {min(g):.2f}, max {max(g):.2f}), total {sum(g):6.1f} GB/s")
    t.data["runs"] = rows


# ---------------------------------------------------------------- v4

def v4(t):
    d = t.dur(2, 0.5)
    sizes = (0.5, 1, 2, 4, 8, 16, 32, 64)
    t.log(f"== Q4 matvec over working set, nodes on {CCD0} (32 MB L3), spread placement, {d} s per run")
    t.log("GB/s of weights per node per CPU-second (per node / CPU share)")
    rows = []
    t.log("nodes  " + "".join(f"{s:>7} MB" for s in sizes))
    for count in (1, 8, 16, 32):
        share = 1 if count <= 16 else 0.5
        name = f"s0-v4-{count}"
        cells = []
        with up(t, config(name, count, CCD0, share, placement="spread")) as st:
            for mb in sizes:
                g, lt = matvec(t, st, mb, d, f"{name}-{mb}")
                per_cpu = statistics.mean(g) / share
                rows.append({"nodes": count, "share": share, "mb": mb, "total_mb": mb * count,
                             "per_node": spread_stats(g), "per_cpu_s": round(per_cpu, 3), "late_us": lt})
                cells.append(per_cpu)
        t.log(f"{count:5}  " + "".join(f"{c:10.2f}" for c in cells))
    t.data["runs"] = rows


# ---------------------------------------------------------------- rdt

def t_rdt(t):
    """Does resctrl make a node's speed independent of how many nodes run at once?"""
    d = t.dur(3, 1)
    cfg = {"name": "s0-rdt30", "nodes": {"count": 30, "profile": "pi5", "placement": "ccd"},
           "network": {"topology": "star", "access": {"rate": "1gbit", "delay": "0.2ms"}},
           "emulation": {"dilation": 4, "rdt": True}}
    t.log(f"== 30 pi5 nodes on 15 threads of CCD 0, resctrl caps a running node at 10 / 4 = 2.5 GB/s "
          f"and gives it 2 MB of L3; {d} s per run")
    rows = []
    with up(t, cfg) as st:
        pairs = by_cpu(st["topo"])
        sets = {"1 node": [0], "15 nodes, one per thread": [p[0] for p in pairs], "30 nodes, two per thread":
                [n["id"] for n in st["topo"]["nodes"]]}
        for what, cmd in (("read 256 MB", ["vb_stream", "--mode", "read", "--mb", 256]),
                          ("matvec 64 MB", ["vb_matvec", "--mb", 64]),
                          ("matvec 1 MB", ["vb_matvec", "--mb", 1]),
                          ("matvec 4 MB", ["vb_matvec", "--mb", 4])):
            for label, ids in sets.items():
                if what.endswith(("1 MB", "4 MB")) and len(ids) == 30:
                    continue
                s = start_at()
                r = run_nodes(t, st, {i: [BUILD / cmd[0], *cmd[1:], "--start", s, "--dur", d] for i in ids},
                              f"{what.replace(' ', '')}-{len(ids)}")
                g = [r[i].get("gbs", r[i].get("weight_gbs")) for i in sorted(r)]
                rows.append({"test": what, "nodes": len(ids), "per_node": spread_stats(g), "total": round(sum(g), 2)})
                t.log(f"{what:13} {label:26}: per node mean {statistics.mean(g):6.2f} GB/s "
                      f"(min {min(g):.2f}, max {max(g):.2f}), total {sum(g):6.1f}")
    t.data["runs"] = rows


# ---------------------------------------------------------------- calib

def t_calib(t, cfg_path=None):
    """Per-node memory bandwidth at a config's real density -> the time dilation for it."""
    path = Path(cfg_path or ROOT / "configs" / "tree32.toml")
    d = t.dur(5, 1)
    with up(t, path) as st:
        topo = st["topo"]
        ids = [n["id"] for n in topo["nodes"]]
        p = topo["profile"]
        t.log(f"== {topo['name']}: {len(ids)} nodes of {p['name']} ({p['cpu']:g} CPU) on {topo['cpu']['cpus']}, "
              f"all at once, {d} s")
        s = start_at()
        r = run_nodes(t, st, {i: [BUILD / "vb_stream", "--mode", "read", "--mb", 256, "--start", s, "--dur", d]
                              for i in ids}, "read")
        bw = [r[i]["gbs"] for i in ids]
        g, _ = matvec(t, st, 64, d, "matvec")
    target = p["mem_bw"]
    f = target / statistics.mean(bw)
    t.log(f"streaming read per node: mean {statistics.mean(bw):.2f} GB/s (min {min(bw):.2f}, max {max(bw):.2f})")
    t.log(f"Q4 matvec, 64 MB per node: mean {statistics.mean(g):.2f} GB/s of weights (min {min(g):.2f}, "
          f"max {max(g):.2f})")
    t.log(f"profile {p['name']} stands for a machine with ~{target} GB/s: dilation = {target} / "
          f"{statistics.mean(bw):.2f} = {f:.2f}")
    t.data = {"config": str(path), "read_gbs": spread_stats(bw), "matvec_gbs": spread_stats(g),
              "target_gbs": target, "dilation": round(f, 2)}


# ---------------------------------------------------------------- v5 and dilation

def time_us(s):
    return float(s[:-2]) * (1000 if s.endswith("ms") else 1)


def frames(udp_payload, mtu=1500):
    """Ethernet frame lengths (as the qdisc counts them) of one UDP datagram."""
    data, out = udp_payload + 8, []
    while data > 0:
        n = min(mtu - 20, data)
        out.append(14 + 20 + n)
        data -= n
    return out


def expected_oneway_us(topo, payload, far):
    """Wall-clock one-way time on the shaped links: delays plus serialization, the whole
    datagram on the first link, then one full frame on each later link (fragments pipeline)."""
    sh = topo["shaping"]
    hops = [sh["access"]] + ([sh["uplink"]] * 2 if far else []) + [sh["access"]]
    f = frames(payload)
    delay = sum(time_us(h["delay"]) for h in hops)
    ser = (sum(f) * 8 / topomod.rate_bps(hops[0]["rate"]) * 1e6 +
           sum(max(f) * 8 / topomod.rate_bps(h["rate"]) * 1e6 for h in hops[1:]))
    return delay, delay + ser


def proc_stat(cpus):
    names = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
    want, tot = {f"cpu{c}" for c in cpus}, [0] * len(names)
    for line in open("/proc/stat"):
        f = line.split()
        if f[0] in want:
            for i in range(len(names)):
                tot[i] += int(f[1 + i])
    return dict(zip(names, tot))


def node_usage(topo):
    tot = {"usage_usec": 0, "user_usec": 0, "system_usec": 0}
    for n in topo["nodes"]:
        for line in (cgroup.SWARM / n["ns"] / "cpu.stat").read_text().splitlines():
            k, v = line.split()
            if k in tot:
                tot[k] += int(v)
    return tot


def scaled(stats, f):
    """Histogram stats in emulated time (wall / dilation)."""
    return {k: (v if k == "count" else round(v / f, 1)) for k, v in stats.items()}


def net_checks(t, cfg):
    """ping, all-to-all one-way delays at three loads, iperf3. Everything reported in emulated
    time (wall clock / dilation); with dilation 1 the two are the same."""
    d = t.dur(10, 2)
    with up(t, cfg) as st:
        topo, nodes = st["topo"], st["topo"]["nodes"]
        f = topo["dilation"]
        hosts = Path(st["run_dir"]) / "hosts.tsv"
        cpus = cpumod.parse_list(topo["cpu"]["cpus"])
        acc, upl = topo["access"], topo["uplink"]
        t.log(f"== {topo['name']}: {len(nodes)} nodes in {topo['groups']} groups; access {acc['rate']} "
              f"{acc['delay']}, uplink {upl['rate']} {upl['delay']}; netem; time dilation {f:g}")
        if f != 1:
            t.log(f"   tc shapes {topo['shaping']}; all times below are wall clock / {f:g}")
        t.data["dilation"] = f

        t.log("== ping: node i -> i+1, 50 pings, one pair at a time (ms, emulated)")
        pings = []
        for n in nodes:
            m = nodes[(n["id"] + 1) % len(nodes)]
            far = n["group"] != m["group"]
            out = run_nodes(t, st, {n["id"]: ["ping", "-q", "-n", "-c", 50, "-i", round(0.01 * f, 3), m["ip"]]},
                            f"ping-{n['id']}", parse=False)[n["id"]]
            line = next(l for l in out.splitlines() if l.startswith("rtt"))
            mn, avg, mx, mdev = (float(x) / f for x in line.split("=")[1].split()[0].split("/"))
            loss = next(l for l in out.splitlines() if "packet loss" in l).split(",")[2].split()[0]
            exp = 2 * expected_oneway_us(topo, 56, far)[0] / 1000 / f
            pings.append({"from": n["id"], "to": m["id"], "far": far, "min": round(mn, 4), "avg": round(avg, 4),
                          "max": round(mx, 4), "mdev": round(mdev, 4), "loss": loss, "expected_ms": exp})
        for far in (False, True):
            ps = [p for p in pings if p["far"] == far]
            t.log(f"{'other group' if far else 'same group':11} ({len(ps):2} pairs, expected {ps[0]['expected_ms']:.3f}): "
                  f"avg {min(p['avg'] for p in ps):.3f}-{max(p['avg'] for p in ps):.3f}, "
                  f"min {min(p['min'] for p in ps):.3f}, max {max(p['max'] for p in ps):.3f}, "
                  f"mdev up to {max(p['mdev'] for p in ps):.3f}, loss {sorted({p['loss'] for p in ps})}")
        t.data["ping"] = pings

        size = 4096
        en, ef = ([x / f for x in expected_oneway_us(topo, size, far)] for far in (False, True))
        t.log(f"== all to all: {size} B UDP messages, every node to every other once per period, {d * f:g} s wall")
        t.log(f"expected one-way: same group {en[1]:.0f} us (delay {en[0]:.0f}), other group {ef[1]:.0f} us "
              f"(delay {ef[0]:.0f}); kernel = kernel receive time, app = when the receiver got it")
        mesh = []
        for period_us in (100000, 10000, 2000):         # emulated time
            s = start_at()
            ps0, nu0 = proc_stat(cpus), node_usage(topo)
            r = run_nodes(t, st, {n["id"]: [BUILD / "vb_net", "--hosts", hosts, "--self", n["id"], "--size", size,
                                            "--period-us", round(period_us * f), "--start", s,
                                            "--dur", d * f] for n in nodes}, f"mesh-{period_us}")
            ps1, nu1 = proc_stat(cpus), node_usage(topo)
            sent = sum(x["sent"] for x in r.values())
            recv = sum(x["recv"] for x in r.values())
            row = {"period_us": period_us, "msgs_per_s": round(sent / d), "wall_msgs_per_s": round(sent / d / f),
                   "sent": sent, "recv": recv, "send_err": sum(x["send_err"] for x in r.values()),
                   "late_us": late(r)}
            for k in ("kernel_near", "kernel_far", "app_near", "app_far"):
                row[k] = scaled(hist_stats(hist_merge([x[k] for x in r.values()])), f)
            dt = {k: ps1[k] - ps0[k] for k in ps0}
            total = sum(dt.values())
            row["host_cpu"] = {k: round(v / total, 4) for k, v in dt.items()}
            row["node_cpu_s"] = {k: round((nu1[k] - nu0[k]) / 1e6, 2) for k in nu0}
            mesh.append(row)
            mbit = sent / d * sum(frames(size)) * 8 / len(nodes) / 1e6
            t.log(f"period {period_us / 1000:g} ms: {row['msgs_per_s']} msg/s in all ({mbit:.0f} Mbit/s per node "
                  f"each way; wall {row['wall_msgs_per_s']} msg/s), sent {sent}, received {recv}, "
                  f"send errors {row['send_err']}")
            for k in ("kernel_near", "kernel_far", "app_near", "app_far"):
                t.log(f"  {k:11} {fmt_stats(row[k])}")
            hc = row["host_cpu"]
            t.log(f"  CPUs {topo['cpu']['cpus']} (wall): user {hc['user']:.1%} system {hc['system']:.1%} "
                  f"softirq {hc['softirq']:.1%} idle {hc['idle']:.1%}; node cgroups used "
                  f"{row['node_cpu_s']['usage_usec']} CPU-s (user {row['node_cpu_s']['user_usec']}, "
                  f"system {row['node_cpu_s']['system_usec']})")
        t.data["mesh"] = {"size": size, "expected_near_us": en, "expected_far_us": ef, "runs": mesh}

        di = t.dur(5, 2)
        limit = topomod.rate_bps(acc["rate"]) / 1e6 * 1448 / 1514
        t.log(f"== iperf3: 16 flows at once, {di * f:g} s wall; receiver Mbit/s per flow (emulated)")
        flows = {}
        for kind, pairs in (("same group", [(g * 8 + i, g * 8 + i + 4) for g in range(4) for i in range(4)]),
                            ("other group", [(i, i + 16) for i in range(16)])):
            srv = {b: spawn(t, st, b, ["iperf3", "-s", "-1", "-J"], f"iperf-{kind[0]}-srv") for _, b in pairs}
            time.sleep(1)
            cli = {a: spawn(t, st, a, ["iperf3", "-c", nodes[b]["ip"], "-t", round(di * f), "-J"],
                            f"iperf-{kind[0]}-cli") for a, b in pairs}
            res = collect(cli, parse=False)
            collect(srv, parse=False)
            mb = [json.loads(res[a])["end"]["sum_received"]["bits_per_second"] / 1e6 * f for a, _ in pairs]
            flows[kind] = {"pairs": pairs, "mbit": [round(x, 1) for x in mb]}
            t.log(f"{kind:11}: mean {statistics.mean(mb):.0f}, min {min(mb):.0f}, max {max(mb):.0f} "
                  f"(link limit ~{limit:.0f} for TCP)")
        t.data["iperf3"] = flows


def tree32(dilation=None):
    """configs/tree32.toml as a dict, optionally with another dilation."""
    with open(ROOT / "configs" / "tree32.toml", "rb") as fh:
        cfg = tomllib.load(fh)
    if dilation is not None:
        cfg["name"] = f"tree32-d{dilation:g}".replace(".", "p")
        cfg.setdefault("emulation", {})["dilation"] = dilation
    return cfg


def v5(t):
    net_checks(t, tree32(dilation=1))


def t_dilation(t):
    cfg = tree32()
    if cfg.get("emulation", {}).get("dilation", 1) == 1:
        die("configs/tree32.toml has no time dilation; set [emulation] dilation from `stage0.py calib`")
    net_checks(t, cfg)


TESTS = {"cgroup": t_cgroup, "rdt": t_rdt, "calib": t_calib, "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5,
         "dilation": t_dilation}


def main():
    ap = argparse.ArgumentParser(prog="stage0", description=__doc__.split("\n")[0])
    ap.add_argument("tests", nargs="+", choices=[*TESTS, "all"])
    ap.add_argument("--quick", action="store_true", help="short runs, to try the driver out")
    args = ap.parse_args()
    if os.geteuid() != 0:
        die("needs root: run it with docker exec -u root swarm ...")
    if ACTIVE.exists():
        die("something is up: run sim/swarm down first")
    owner = ROOT.stat()     # build as the repo's owner, not root
    subprocess.run(["setpriv", f"--reuid={owner.st_uid}", f"--regid={owner.st_gid}", "--clear-groups",
                    "make", "-s", "-C", str(ROOT / "bench")], check=True)
    names = list(TESTS) if "all" in args.tests else args.tests
    for name in names:
        t = Test(name, args.quick)
        t.log(f"### {name}{' (quick)' if args.quick else ''}: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        try:
            TESTS[name](t)
            log_noise(t)
        finally:
            t.save()
            print(f"output in {t.out}\n", flush=True)


if __name__ == "__main__":
    main()
