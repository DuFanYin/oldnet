"""Checks of the emulator itself (run as root in the container, nothing up before).

  docker exec -u root oldnet uv run -m emulator.validate isolation network      # or: all
  docker exec -u root oldnet uv run -m emulator.validate scheduling --quick     # short runs, to try things out

Each check brings up the configs it needs, runs the probes (built into build/probes/) inside the nodes through
build/launch, and writes every node's raw output, summary.txt and summary.json to runs/emulator/<check>-<time>/. Idle
nodes at scale have their own: uv run -m emulator.validate.scale.
"""

import argparse
import time

from common.record import ExperimentTest
from common.signals import end_on
from emulator.lifecycle import needs_root_and_nothing_up
from emulator.measure.noise import log_noise
from emulator.validate import cpu, cuts, isolation, memory, network, scheduling, stored
from emulator.validate.common import need_probes

CHECKS = {
    "isolation": (
        isolation.isolation,
        "every node in its own cgroup and on its CPUs; a node over memory.max "
        "is OOM-killed and no other; the slice launch sets is the one in use",
    ),
    "storage": (
        stored.storage,
        "every node's storage its own, in memory: kept past a process, full for its node "
        "alone, counted in its node's cgroup; nothing left mounted once down",
    ),
    "cpu": (
        cpu.cpu,
        "CPU share accuracy with 1-8 nodes per CPU, pin and quota mode; one node per core against both SMT threads",
    ),
    "scheduling": (
        scheduling.scheduling,
        "pauses of a busy node and wake-up delay of a sleeping one, over nodes per CPU and slice",
    ),
    "bandwidth": (memory.bandwidth, "memory bandwidth per node (triad, streaming read) as nodes are added"),
    "cache": (memory.cache, "Q4 matvec throughput over working set and node count: what L3 adds"),
    "resctrl": (
        memory.resctrl,
        "a node's bandwidth and matvec speed under resctrl's cap alone, with 15 "
        "nodes at once (one per thread) and with 30 (two per thread)",
    ),
    "burst": (
        memory.burst,
        "resctrl's cap for a node that reads in bursts (as a node of split layers) against reading at once",
    ),
    "calib": (
        memory.calib,
        "bandwidth per node at the reference config's density (wan32, emulator/cluster/config.py) "
        "against the profile's: the time dilation that config should use",
    ),
    "network": (
        network.network,
        "ping between neighbours, one-way delays between all nodes at three loads "
        "with the CPU they cost, iperf3 (the reference config without time dilation)",
    ),
    "cuts": (cuts.cuts, "who hears whom before, while and after paths between nodes are cut, both ways and one way"),
    "dilation": (network.dilation, "the network checks with the reference config's time dilation, in emulated time"),
}


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="emulator.validate",
        description=__doc__.split("\n")[0],
        epilog="checks: " + "; ".join(f"{k}: {v[1]}" for k, v in CHECKS.items()),
    )
    ap.add_argument("checks", nargs="+", choices=[*CHECKS, "all"])
    ap.add_argument("--quick", action="store_true", help="short runs, to try the driver out")
    ap.add_argument(
        "--cpus",
        help="isolation, network, dilation, cuts, storage: the nodes on these CPUs, not the "
        "check's own (the memory checks measure a CCD: theirs stay)",
    )
    a = ap.parse_args()
    needs_root_and_nothing_up("emulator.validate")
    end_on("emulator.validate")
    need_probes()
    for name in list(CHECKS) if "all" in a.checks else a.checks:
        t = ExperimentTest(name, "emulator", a.quick)
        t.cpus = a.cpus
        t.log(f"### {name}{' (quick)' if a.quick else ''}: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        try:
            CHECKS[name][0](t)
            log_noise(t)
        finally:
            t.save()
            print(f"output in {t.out}\n", flush=True)


if __name__ == "__main__":
    main()
