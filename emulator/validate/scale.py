"""Idle nodes at scale: does the emulated network come up and hold its graph with hundreds of nodes? (run as root in
the container, nothing up before)

  docker exec -u root oldnet uv run -m emulator.validate.scale --nodes 128 256 512

For each node count: bring-up and tear-down time, the kernel memory the network takes, the experiment's CPUs busy before
and with the idle network up, and `emulator verify`. Output: runs/emulator/scale-idle-<time>/.
"""

import argparse
import math
import subprocess
import sys
import time
from collections.abc import Collection
from typing import Any

from common import ROOT
from common.ranges import parse_list
from common.record import ExperimentTest
from common.signals import end_on
from emulator import lifecycle
from emulator.cluster.config import Config, Nodes, nodes_config
from emulator.host import facts
from emulator.host.this_host import CCD0


def kernel_bytes() -> int:
    """the container's kernel memory (slab, sockets, page tables, ...): what namespaces and links take"""
    return facts.keyed(facts.CG / "memory.stat")["kernel"]


def busy_for(cpus: Collection[int], seconds: float) -> float:
    """the share of the CPUs busy over the next seconds"""
    before = facts.proc_stat()
    time.sleep(seconds)
    moved = facts.busy_between(before, facts.proc_stat())
    return sum(moved[c][0] for c in cpus) / max(1, sum(moved[c][1] for c in cpus))


def config(n: int, a: argparse.Namespace) -> Config:
    """n idle nodes on the system's network: CPUs shared 1/k so that they fit (a power of two), a.memory each"""
    cpus = parse_list(a.cpus)
    k = 2 ** max(0, math.ceil(math.log2(n / len(cpus))))
    profile = {"cpu": f"1/{k}" if k > 1 else 1, "memory": a.memory}
    return nodes_config(f"idle{n}", Nodes(n, profile, a.cpus, "spread"))


def one(t: ExperimentTest, n: int, a: argparse.Namespace) -> dict[str, Any]:
    cfg = config(n, a)
    cpus = set(parse_list(a.cpus))
    before = busy_for(cpus, a.idle)  # the shared host's own load, nothing up
    k0 = kernel_bytes()
    t0 = time.monotonic()
    with lifecycle.emulated(t, cfg):  # brought down at the end of the block, timed from its last line
        up_s = time.monotonic() - t0
        k1 = kernel_bytes()
        during = busy_for(cpus, a.idle)
        t0 = time.monotonic()
        v = subprocess.run([sys.executable, "-m", "emulator", "verify"], cwd=ROOT, text=True, capture_output=True)
        verify_s = time.monotonic() - t0
        (t.out / f"{cfg['name']}.verify.txt").write_text(v.stdout + v.stderr)
        t0 = time.monotonic()
    down_s = time.monotonic() - t0
    res: dict[str, Any] = {
        "nodes": n,
        "up_s": round(up_s, 2),
        "down_s": round(down_s, 2),
        "kernel_mib": round((k1 - k0) / 2**20, 1),
        "cpu_before": round(before, 4),
        "cpu_up": round(during, 4),
        "verify_s": round(verify_s, 1),
        "verify": "PASS" if v.returncode == 0 else "FAIL",
    }
    t.log(
        f"{n:5} nodes: up {up_s:6.2f} s, down {down_s:6.2f} s, kernel memory "
        f"{res['kernel_mib']:7.1f} MiB ({1024 * res['kernel_mib'] / n:.0f} KiB per node), CPUs busy "
        f"{100 * before:.1f}% before, {100 * during:.1f}% with the idle network up; verify {res['verify']} "
        f"in {verify_s:.0f} s"
    )
    if v.returncode:
        t.log("  " + "\n  ".join(line for line in v.stdout.splitlines() if line.startswith("FAIL"))[:2000])
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nodes", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--cpus", default=CCD0, help=f"the nodes' CPUs (default {CCD0}, CCD 0)")
    ap.add_argument("--memory", default="48M", help="memory.max per node (default 48M: idle, ping, python)")
    ap.add_argument(
        "--idle",
        type=float,
        default=30,
        help="seconds the CPUs are measured, before bring-up and with the network up (default 30)",
    )
    a = ap.parse_args()
    lifecycle.needs_root_and_nothing_up("emulator.validate.scale")
    end_on("emulator.validate.scale")
    t = ExperimentTest("scale-idle", "emulator")
    t.log(f"idle nodes on CPUs {a.cpus}, {a.memory} each")
    t.data["runs"] = []
    try:
        for n in a.nodes:
            t.data["runs"].append(one(t, n, a))
    finally:
        t.save()
    return 0 if all(r["verify"] == "PASS" for r in t.data["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
