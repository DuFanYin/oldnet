"""What the emulator's checks share: the probes, a common start time and the probes' histograms."""

import statistics
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from common import BUILD, built
from common.record import ExperimentTest
from emulator.cluster.cluster import Cluster
from emulator.cluster.config import DILATION, PROFILES
from emulator.lifecycle import Emulation
from emulator.measure.link_delay import need_latency_probe

PROBES = Path(__file__).resolve().parent / "probes"  # their sources; CMake builds them into build/probes/
PROBE = BUILD / "probes"
LEAD_IN_S = 2.0  # from a check's start of its probes to their common start
PI5_CAP = f"{PROFILES['pi5']['mem_bw']:g} / {DILATION} = {PROFILES['pi5']['mem_bw'] / DILATION:g} GB/s"


def need_probes() -> None:
    """Ends the process unless the probes are built from their sources as they are."""
    for src in PROBES.glob("*.c"):
        built(PROBE / src.stem, src)
    need_latency_probe()


def start_at(delay: float = LEAD_IN_S) -> int:
    """A common start time on CLOCK_MONOTONIC, which every node shares with us."""
    return time.monotonic_ns() + int(delay * 1e9)


def late(res: Mapping[int, dict[str, Any]]) -> int:
    """the most any node started after the common start (us)"""
    return max(r.get("late_us", 0) for r in res.values())


def by_cpu(cluster: Cluster) -> list[list[int]]:
    """Node ids grouped by the CPU list they are pinned to."""
    groups: dict[str, list[int]] = {}
    for n in cluster.nodes:
        groups.setdefault(n.cpus, []).append(n.id)
    return list(groups.values())


def matvec(
    t: ExperimentTest, emu: Emulation, mb: float, d: float, tag: str, ids: Iterable[int] | None = None
) -> tuple[list[float], int]:
    """the matvec probe on mb MB of weights in every node (or ids) at once for d s: GB/s of weights
    per node, and how late the latest started"""
    s = start_at()
    ids = ids if ids is not None else [n.id for n in emu.cluster.nodes]
    r = emu.run_nodes(t, {i: [PROBE / "matvec", "--mb", mb, "--start", s, "--dur", d] for i in ids}, tag)
    return [r[i]["weight_gbs"] for i in sorted(r)], late(r)


type Histogram = dict[str, Any]  # a probe's, in buckets of 1 us


def hist_merge(hs: Iterable[dict[str, Any]]) -> Histogram:
    """the probes' 1 us histograms summed"""
    m: Histogram = {"b": {}, "over": 0, "max_us": 0.0, "count": 0, "sum_us": 0.0}
    for h in hs:
        for us, c in h["b"]:
            m["b"][us] = m["b"].get(us, 0) + c
        m["over"] += h["over"]
        m["max_us"] = max(m["max_us"], h["max_us"])
        m["count"] += h["count"]
        m["sum_us"] += h["sum_us"]
    return m


def hist_stats(h: Histogram) -> dict[str, float]:
    """Percentiles in us (bucket k holds [k, k+1) us)."""
    n = h["count"]
    if not n:
        return {"count": 0}
    keys = sorted(h["b"])

    def pct(p: float) -> float:
        acc = 0
        for k in keys:
            acc += h["b"][k]
            if acc >= p / 100 * n:
                return k
        return h["max_us"]

    return {
        "count": n,
        "mean": round(h["sum_us"] / n, 1),
        "p50": pct(50),
        "p90": pct(90),
        "p99": pct(99),
        "p999": pct(99.9),
        "max": round(h["max_us"], 1),
    }


def fmt_stats(s: dict[str, float]) -> str:
    if not s["count"]:
        return "none"
    return (
        f"n={s['count']} mean {s['mean']} p50 {s['p50']} p90 {s['p90']} p99 {s['p99']} "
        f"p99.9 {s['p999']} max {s['max']} us"
    )


def spread_stats(xs: list[float]) -> dict[str, float]:
    return {"mean": round(statistics.mean(xs), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}
