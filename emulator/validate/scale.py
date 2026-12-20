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

from emulator import ROOT, cgroup, host, lifecycle
from emulator import config as configmod
from emulator.record import ExperimentTest
from emulator.signals import end_on


def kernel_bytes():
    """the container's kernel memory (slab, sockets, page tables, ...): what namespaces and links take"""
    return host.keyed(cgroup.CG / "memory.stat")["kernel"]


def busy(cpus):
    """(busy, total) jiffies of the CPUs so far"""
    v = host.cpu_sum(host.proc_stat(), cpus)
    return host.busy(v), sum(v.values())


def busy_for(cpus, seconds):
    """the share of the CPUs busy over the next seconds"""
    b0, t0 = busy(cpus)
    time.sleep(seconds)
    b1, t1 = busy(cpus)
    return (b1 - b0) / max(1, t1 - t0)


def config(n, a):
    """n idle nodes on the network's links: CPUs shared 1/k so that they fit (a power of two), a.memory each"""
    cpus = host.parse_list(a.cpus)
    k = 2 ** max(0, math.ceil(math.log2(n / len(cpus))))
    return {"name": f"idle{n}", "nodes": {"count": n, "profile": "idle", "placement": "spread", "cpus": a.cpus},
            "profiles": {"idle": {"cpu": f"1/{k}" if k > 1 else 1, "memory": a.memory, "device": "pi5"}},
            "cpu": {"mode": "pin"}, "emulation": {"dilation": 1}}


def one(t, n, a):
    cfg = config(n, a)
    cpus = set(host.parse_list(a.cpus))
    before = busy_for(cpus, a.idle)             # the shared host's own load, nothing up
    k0 = kernel_bytes()
    t0 = time.monotonic()
    with lifecycle.emulated(t, cfg):        # brought down at the end of the block, timed from its last line
        up_s = time.monotonic() - t0
        k1 = kernel_bytes()
        during = busy_for(cpus, a.idle)
        t0 = time.monotonic()
        v = subprocess.run([sys.executable, "-m", "emulator", "verify"], cwd=ROOT, text=True, capture_output=True)
        verify_s = time.monotonic() - t0
        (t.out / f"{cfg['name']}.verify.txt").write_text(v.stdout + v.stderr)
        t0 = time.monotonic()
    down_s = time.monotonic() - t0
    res = {"nodes": n, "up_s": round(up_s, 2), "down_s": round(down_s, 2),
           "kernel_mib": round((k1 - k0) / 2**20, 1), "cpu_before": round(before, 4), "cpu_up": round(during, 4),
           "verify_s": round(verify_s, 1), "verify": "PASS" if v.returncode == 0 else "FAIL"}
    t.log(f"{n:5} nodes: up {up_s:6.2f} s, down {down_s:6.2f} s, kernel memory "
          f"{res['kernel_mib']:7.1f} MiB ({1024 * res['kernel_mib'] / n:.0f} KiB per node), CPUs busy "
          f"{100 * before:.1f}% before, {100 * during:.1f}% with the idle network up; verify {res['verify']} "
          f"in {verify_s:.0f} s")
    if v.returncode:
        t.log("  " + "\n  ".join(line for line in v.stdout.splitlines() if line.startswith("FAIL"))[:2000])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nodes", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--cpus", default=configmod.CCD0, help=f"the nodes' CPUs (default {configmod.CCD0}, CCD 0)")
    ap.add_argument("--memory", default="48M", help="memory.max per node (default 48M: idle, ping, python)")
    ap.add_argument("--idle", type=float, default=30,
                    help="seconds the CPUs are measured, before bring-up and with the network up (default 30)")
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
