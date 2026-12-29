"""CPU: how exactly a node gets its share, and where its threads go (python -m emulator.validate cpu)."""

import statistics
from typing import Any

from common.record import ExperimentTest
from emulator.cluster.config import Cpu, Nodes, nodes_config
from emulator.host.this_host import CCD0, CORES4
from emulator.lifecycle import emulated
from emulator.validate.common import matvec, spread_stats


def cpu(t: ExperimentTest) -> None:
    """CPU share accuracy (Q4 matvec with 1, 2, 4, 8 nodes per CPU, pin and quota mode), then
    placement (one node per core against both SMT threads)"""
    d = t.dur(5, 1)
    sizes = (0.5, 48)
    t.log(
        f"== share accuracy: Q4 matvec, {d} s, CPUs {CORES4} (4 cores, one thread each); per node "
        f"0.5 MB (fits L2: CPU only) and 48 MB (above L3: memory too)"
    )
    t.log("expected per node = (1 node per CPU, pin mode, same size) / nodes per CPU")
    base: dict[float, float] = {}
    rows: list[dict[str, Any]] = []
    for mode in ("pin", "quota"):
        for k in (1, 2, 4, 8):
            name = f"cpu-{mode}-{k}"
            nodes = Nodes(4 * k, {"cpu": 1 / k, "memory": "512M"}, CORES4)
            with emulated(t, nodes_config(name, nodes, Cpu(mode))) as emu:
                runs = {mb: matvec(t, emu, mb, d, f"{name}-{mb}") for mb in sizes}
            for mb, (g, lt) in runs.items():
                base.setdefault(mb, statistics.mean(g))
                exp = base[mb] / k
                errs = [x / exp - 1 for x in g]
                worst = max(errs, key=abs)
                row: dict[str, Any] = {
                    "mode": mode,
                    "per_cpu": k,
                    "mb": mb,
                    "nodes": len(g),
                    "gbs": spread_stats(g),
                    "expected": round(exp, 3),
                    "err_mean": round(statistics.mean(errs), 4),
                    "err_worst": round(worst, 4),
                    "late_us": lt,
                }
                rows.append(row)
                t.log(
                    f"{mode:5} {k} per CPU, {len(g):2} nodes, {mb:4} MB: GB/s per node mean "
                    f"{row['gbs']['mean']:6.3f} min {row['gbs']['min']:6.3f} max {row['gbs']['max']:6.3f}, "
                    f"expected {exp:6.3f}; error mean {row['err_mean']:+.1%} worst {row['err_worst']:+.1%}"
                )
    t.data["share"] = rows

    t.log(f"== placement: one node per logical CPU, 1 CPU each, on {CCD0}")
    rows = []
    for placement, count in (("spread", 8), ("ccd", 8), ("ccd", 16)):
        name = f"cpu-{placement}-{count}"
        with emulated(t, nodes_config(name, Nodes(count, {"cpu": 1, "memory": "512M"}, CCD0, placement))) as emu:
            cores = len({n.cpus for n in emu.cluster.nodes})
            for mb in (0.5, 48):
                g, _ = matvec(t, emu, mb, d, f"{name}-{mb}")
                rows.append(
                    {
                        "placement": placement,
                        "nodes": count,
                        "mb": mb,
                        "gbs": spread_stats(g),
                        "total": round(sum(g), 2),
                    }
                )
                t.log(
                    f"{placement:6} {count:2} nodes ({cores} CPUs), {mb:4} MB: GB/s per node mean "
                    f"{statistics.mean(g):.2f} (min {min(g):.2f}, max {max(g):.2f}), total {sum(g):.1f}"
                )
    t.data["placement"] = rows
