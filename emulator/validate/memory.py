"""Memory: bandwidth per node, L3, resctrl's caps, and the time dilation they give
(python -m emulator.validate bandwidth, cache, resctrl, burst, calib)."""

import statistics

from common.record import ExperimentTest
from emulator.cluster.config import DILATION, Emulation, Nodes, nodes_config, wan32
from emulator.host.this_host import CCD0
from emulator.lifecycle import emulated
from emulator.validate.common import (
    PI5_CAP,
    PROBE,
    by_cpu,
    late,
    matvec,
    spread_stats,
    start_at,
)


def bandwidth(t: ExperimentTest) -> None:
    """memory bandwidth per node (STREAM triad, streaming read) as the node count grows"""
    d = t.dur(5, 1)
    t.log(f"== memory bandwidth, nodes on {CCD0} (one CCD, 32 MB L3), spread placement, {d} s per run")
    t.log("triad: 3 arrays of 32 MB per node; read: one 256 MB buffer per node")
    rows = []
    for count in (1, 2, 4, 8, 16, 32):
        share = 1 if count <= 16 else 0.5
        name = f"bw-{count}"
        with emulated(t, nodes_config(name, Nodes(count, {"cpu": share, "memory": "512M"}, CCD0, "spread"))) as emu:
            for mode, mb in (("triad", 32), ("read", 256)):
                s = start_at()
                r = emu.run_nodes(
                    t,
                    {
                        n.id: [PROBE / "stream", "--mode", mode, "--mb", mb, "--start", s, "--dur", d]
                        for n in emu.cluster.nodes
                    },
                    f"{name}-{mode}",
                )
                g = [r[i]["gbs"] for i in sorted(r)]
                rows.append(
                    {
                        "nodes": count,
                        "share": share,
                        "mode": mode,
                        "per_node": spread_stats(g),
                        "total": round(sum(g), 2),
                        "late_us": late(r),
                    }
                )
                t.log(
                    f"{count:2} nodes x {share} CPU, {mode:5}: per node mean {statistics.mean(g):6.2f} GB/s "
                    f"(min {min(g):.2f}, max {max(g):.2f}), total {sum(g):6.1f} GB/s"
                )
    t.data["runs"] = rows


def cache(t: ExperimentTest) -> None:
    """Q4 matvec throughput over working set and node count: what L3 adds"""
    d = t.dur(2, 0.5)
    sizes = (0.5, 1, 2, 4, 8, 16, 32, 64)
    t.log(f"== Q4 matvec over working set, nodes on {CCD0} (32 MB L3), spread placement, {d} s per run")
    t.log("GB/s of weights per node per CPU-second (per node / CPU share)")
    rows = []
    t.log("nodes  " + "".join(f"{s:>7} MB" for s in sizes))
    for count in (1, 8, 16, 32):
        share = 1 if count <= 16 else 0.5
        name = f"cache-{count}"
        cells = []
        with emulated(t, nodes_config(name, Nodes(count, {"cpu": share, "memory": "512M"}, CCD0, "spread"))) as emu:
            for mb in sizes:
                g, lt = matvec(t, emu, mb, d, f"{name}-{mb}")
                per_cpu = statistics.mean(g) / share
                rows.append(
                    {
                        "nodes": count,
                        "share": share,
                        "mb": mb,
                        "total_mb": mb * count,
                        "per_node": spread_stats(g),
                        "per_cpu_s": round(per_cpu, 3),
                        "late_us": lt,
                    }
                )
                cells.append(per_cpu)
        t.log(f"{count:5}  " + "".join(f"{c:10.2f}" for c in cells))
    t.data["runs"] = rows


def resctrl(t: ExperimentTest) -> None:
    """Does resctrl make a node's speed independent of how many nodes run at once?"""
    d = t.dur(3, 1)
    cfg = nodes_config("resctrl30", Nodes(30, "pi5"), emulation=Emulation(DILATION, rdt=True))
    t.log(
        f"== 30 pi5 nodes on 15 threads of CCD 0, resctrl caps a running node at {PI5_CAP} "
        f"and gives it 2 MB of L3; {d} s per run"
    )
    rows = []
    with emulated(t, cfg) as emu:
        pairs = by_cpu(emu.cluster)
        sets = {
            "1 node": [0],
            "15 nodes, one per thread": [p[0] for p in pairs],
            "30 nodes, two per thread": [n.id for n in emu.cluster.nodes],
        }
        for what, probe, options in (
            ("read 256 MB", "stream", ["--mode", "read", "--mb", 256]),
            ("matvec 64 MB", "matvec", ["--mb", 64]),
            ("matvec 1 MB", "matvec", ["--mb", 1]),
            ("matvec 4 MB", "matvec", ["--mb", 4]),
        ):
            for label, ids in sets.items():
                if what.endswith(("1 MB", "4 MB")) and len(ids) == 30:
                    continue
                s = start_at()
                r = emu.run_nodes(
                    t,
                    {i: [PROBE / probe, *options, "--start", s, "--dur", d] for i in ids},
                    f"{what.replace(' ', '')}-{len(ids)}",
                )
                g = [r[i].get("gbs", r[i].get("weight_gbs")) for i in sorted(r)]
                rows.append({"test": what, "nodes": len(ids), "per_node": spread_stats(g), "total": round(sum(g), 2)})
                t.log(
                    f"{what:13} {label:26}: per node mean {statistics.mean(g):6.2f} GB/s "
                    f"(min {min(g):.2f}, max {max(g):.2f}), total {sum(g):6.1f}"
                )
    t.data["runs"] = rows


def burst(t: ExperimentTest) -> None:
    """Does resctrl's cap hold for a node that reads in bursts, as one of split layers does between its all-reduces? The
    bandwidth while reading, per pattern (wall-clock on/off)."""
    d = t.dur(8, 2)
    cfg = nodes_config("burst", Nodes(1, "pi5"), emulation=Emulation(DILATION, rdt=True))
    t.log(
        f"== 1 pi5 node, resctrl caps it at {PI5_CAP} with 2 MB of L3; reading 256 MB in bursts, {d} s each; "
        f"GB/s while reading, wall-clock and emulated (x {DILATION})"
    )
    patterns = [
        ("continuous", 0, 0),
        ("pipeline node: 180 ms on, 1300 ms off", 180000, 1300000),
        ("10 ms on, 10 ms off", 10000, 10000),
        ("split, 8 nodes: 2.4 ms on, 3.1 ms off", 2400, 3100),
        ("1 ms on, 1 ms off", 1000, 1000),
        ("0.3 ms on, 0.3 ms off", 300, 300),
    ]
    rows = []
    with emulated(t, cfg) as emu:
        for label, on, off in patterns:
            burst = ["--on-us", on, "--off-us", off] if on else []
            r = emu.run_nodes(
                t, {0: [PROBE / "stream", "--mode", "read", "--mb", 256, *burst, "--dur", d]}, f"burst-{on}-{off}"
            )[0]
            rows.append({"pattern": label, "on_us": on, "off_us": off, "gbs": r["gbs"]})
            t.log(f"{label:40}: {r['gbs']:5.2f} GB/s ({DILATION * r['gbs']:5.2f} emulated)")
    t.data["runs"] = rows


def calib(t: ExperimentTest) -> None:
    """Per-node memory bandwidth at the reference config's density (emulator/cluster/config.py, wan32()) -> the time
    dilation for it."""
    d = t.dur(5, 1)
    with emulated(t, wan32()) as emu:
        cluster = emu.cluster
        ids = [n.id for n in cluster.nodes]
        [p] = cluster.profiles
        t.log(
            f"== {cluster.name}: {len(ids)} nodes of {p.name} ({p.cpu:g} CPU) on {cluster.cpu.cpus}, all at once, {d} s"
        )
        s = start_at()
        r = emu.run_nodes(
            t, {i: [PROBE / "stream", "--mode", "read", "--mb", 256, "--start", s, "--dur", d] for i in ids}, "read"
        )
        bw = [r[i]["gbs"] for i in ids]
        g, _ = matvec(t, emu, 64, d, "matvec")
    target = p.mem_bw
    f = target / statistics.mean(bw)
    t.log(f"streaming read per node: mean {statistics.mean(bw):.2f} GB/s (min {min(bw):.2f}, max {max(bw):.2f})")
    t.log(
        f"Q4 matvec, 64 MB per node: mean {statistics.mean(g):.2f} GB/s of weights (min {min(g):.2f}, max {max(g):.2f})"
    )
    t.log(
        f"profile {p.name} stands for a machine with ~{target} GB/s: dilation = {target} / "
        f"{statistics.mean(bw):.2f} = {f:.2f}"
    )
    t.data = {
        "config": "wan32",
        "read_gbs": spread_stats(bw),
        "matvec_gbs": spread_stats(g),
        "target_gbs": target,
        "dilation": round(f, 2),
    }
