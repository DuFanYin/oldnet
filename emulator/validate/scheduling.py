"""Scheduling: how long a node is kept off its CPU (python -m emulator.validate scheduling)."""

from typing import Any

from common.record import ExperimentTest
from emulator.cluster.config import Cpu, Nodes, nodes_config
from emulator.host.this_host import CORES8
from emulator.lifecycle import emulated
from emulator.validate.common import (
    PROBE,
    by_cpu,
    fmt_stats,
    hist_merge,
    hist_stats,
    late,
    spread_stats,
    start_at,
)


def scheduling(t: ExperimentTest) -> None:
    """pauses of a busy node and wake-up delay of a sleeping one, over nodes per CPU and slice"""
    d = t.dur(5, 1)
    t.log(f"== pauses and wake-ups, nodes on CPUs {CORES8} (8 cores, one thread each), {d} s per run")
    t.log("hiccup: every node spins; a gap over 20 us between clock reads is a pause")
    t.log("wake:   one node per CPU sleeps to 1 ms deadlines, the others on its CPU spin")
    rows = []
    for k in (1, 2, 4):
        for sl in ("default", "1ms", "0.3ms"):
            name = f"sched-{k}-{sl.replace('.', '')}"
            nodes = Nodes(8 * k, {"cpu": 1 / k, "memory": "512M"}, CORES8)
            with emulated(t, nodes_config(name, nodes, Cpu(slice=sl))) as emu:
                ids = [n.id for n in emu.cluster.nodes]
                s = start_at()
                hic = emu.run_nodes(
                    t,
                    {i: [PROBE / "scheduling", "--mode", "hiccup", "--start", s, "--dur", d] for i in ids},
                    f"{name}-hiccup",
                )
                wakers = [g[0] for g in by_cpu(emu.cluster)]
                s = start_at()
                cmds = {
                    i: [PROBE / "scheduling", "--mode", "wake" if i in wakers else "hiccup", "--start", s, "--dur", d]
                    for i in ids
                }
                wk = emu.run_nodes(t, cmds, f"{name}-wake")
            pauses = hist_stats(hist_merge([r["hist"] for r in hic.values()]))
            ran = [r["ran"] for r in hic.values()]
            wake = hist_stats(hist_merge([wk[i]["hist"] for i in wakers]))
            row: dict[str, Any] = {
                "per_cpu": k,
                "slice": sl,
                "pauses": pauses,
                "pauses_per_node_s": round(pauses["count"] / len(ids) / d, 1),
                "ran": spread_stats(ran),
                "wake": wake,
                "late_us": max(late(hic), late(wk)),
            }
            rows.append(row)
            t.log(
                f"{k} per CPU, slice {sl:7}: ran {row['ran']['mean']:.3f} of the time "
                f"(expected {1 / k:.3f}); pauses {row['pauses_per_node_s']}/s per node: {fmt_stats(pauses)}"
            )
            t.log(f"{'':25}wake-up delay: {fmt_stats(wake)}")
    t.data["runs"] = rows
