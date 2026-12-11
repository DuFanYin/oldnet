"""Idle nodes at scale: does the emulated network come up, hold its graph and keep multicast to its
stage with hundreds of nodes? (the design notes, step 1; run as root in the
container, nothing up before)

  docker exec -u root oldnet uv run -m emulator.validate.scale --nodes 128 256 512 \
      --topologies star tree leaf-spine ring

For each node count and topology, nodes that run nothing (a small CPU share and memory each):
bring-up and tear-down time, the kernel memory the network takes (the container's memory.stat
"kernel"), how busy the experiment's CPUs are before bring-up (the shared host) and with the idle
network up, and `emulator verify` (read back
against the graph, pings, every fabric link, multicast isolation, ECMP over the spines).
Output: runs/emulator/scale-idle-<time>/ (summary, every config, every verify's log).
"""
import argparse
import math
import re
import subprocess
import sys
import time
from pathlib import Path

from emulator import ROOT, network
from emulator import cpus as cpumod
from emulator import harness as h

CG = Path("/sys/fs/cgroup")


def kernel_bytes():
    """the container's kernel memory (slab, sockets, page tables, ...): what namespaces and links take"""
    stat = (CG / "memory.stat").read_text()
    return next(int(line.split()[1]) for line in stat.splitlines() if line.startswith("kernel "))


def busy(cpus):
    """(busy, total) jiffies of the CPUs so far"""
    b = t = 0
    for line in Path("/proc/stat").read_text().splitlines():
        m = re.match(r"cpu(\d+) (.*)", line)
        if m and int(m.group(1)) in cpus:
            v = [int(x) for x in m.group(2).split()]
            t += sum(v[:8])
            b += sum(v[:8]) - v[3] - v[4]          # all but idle and iowait
    return b, t


def busy_for(cpus, seconds):
    """the share of the CPUs busy over the next seconds"""
    b0, t0 = busy(cpus)
    time.sleep(seconds)
    b1, t1 = busy(cpus)
    return (b1 - b0) / max(1, t1 - t0)


def config(n, topology, a):
    """n idle nodes: CPUs shared 1/k so that they fit (a power of two), a.memory each"""
    cpus = cpumod.parse_list(a.cpus)
    k = 2 ** max(0, math.ceil(math.log2(n / len(cpus))))
    net = {"topology": topology, "access": dict(h.config_file("tree32.toml")["network"]["access"])}
    if topology != "star":
        net["leaf_size"] = a.leaf_size
        net["fabric"] = dict(h.config_file("tree32.toml")["network"]["fabric"])
    if topology == "leaf-spine":
        net["spines"] = a.spines
    return {"name": f"idle{n}-{topology}", "nodes": {"count": n, "profile": "idle", "placement": "spread",
                                                       "cpus": a.cpus},
            "profiles": {"idle": {"cpu": f"1/{k}" if k > 1 else 1, "memory": a.memory, "device": "pi5"}},
            "network": net, "cpu": {"mode": "pin"}, "emulation": {"dilation": 1}}


def one(t, n, topology, a):
    cfg = config(n, topology, a)
    path = t.out / f"{cfg['name']}.toml"
    path.write_text(h.to_toml(cfg))
    cpus = set(cpumod.parse_list(a.cpus))
    before = busy_for(cpus, a.idle)             # the shared host's own load, nothing up
    k0 = kernel_bytes()
    t0 = time.monotonic()
    h.emulator("up", path)
    up_s = time.monotonic() - t0
    try:
        k1 = kernel_bytes()
        during = busy_for(cpus, a.idle)
        t0 = time.monotonic()
        v = subprocess.run([sys.executable, "-m", "emulator", "verify"], cwd=ROOT, text=True, capture_output=True)
        verify_s = time.monotonic() - t0
        (t.out / f"{cfg['name']}.verify.txt").write_text(v.stdout + v.stderr)
    finally:
        t0 = time.monotonic()
        h.emulator("down")
        down_s = time.monotonic() - t0
    res = {"nodes": n, "topology": topology, "up_s": round(up_s, 2), "down_s": round(down_s, 2),
           "kernel_mib": round((k1 - k0) / 2**20, 1), "cpu_before": round(before, 4), "cpu_up": round(during, 4),
           "verify_s": round(verify_s, 1), "verify": "PASS" if v.returncode == 0 else "FAIL"}
    t.log(f"{n:5} nodes, {topology:10}: up {up_s:6.2f} s, down {down_s:6.2f} s, kernel memory "
          f"{res['kernel_mib']:7.1f} MiB ({1024 * res['kernel_mib'] / n:.0f} KiB per node), CPUs busy "
          f"{100 * before:.1f}% before, {100 * during:.1f}% with the idle network up; verify {res['verify']} "
          f"in {verify_s:.0f} s")
    if v.returncode:
        t.log("  " + "\n  ".join(line for line in v.stdout.splitlines() if line.startswith("FAIL"))[:2000])
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nodes", type=int, nargs="+", default=[128, 256, 512])
    ap.add_argument("--topologies", nargs="+", choices=network.TOPOLOGIES, default=list(network.TOPOLOGIES))
    ap.add_argument("--leaf-size", type=int, default=32, help="nodes per access switch (default 32)")
    ap.add_argument("--spines", type=int, default=4, help="leaf-spine: spine switches (default 4)")
    ap.add_argument("--cpus", default=h.CCD0, help=f"the nodes' CPUs (default {h.CCD0}, CCD 0)")
    ap.add_argument("--memory", default="48M", help="memory.max per node (default 48M: idle, ping, python)")
    ap.add_argument("--idle", type=float, default=30,
                    help="seconds the CPUs are measured, before bring-up and with the network up (default 30)")
    a = ap.parse_args()
    h.needs_root_and_nothing_up("emulator.validate.scale")
    t = h.Test("scale-idle", "emulator")
    t.log(f"idle nodes on CPUs {a.cpus}, {a.memory} each; access switches of {a.leaf_size} nodes, "
          f"{a.spines} spines for leaf-spine")
    t.data["runs"] = []
    try:
        for n in a.nodes:
            for topology in a.topologies:
                if topology != "star" and (n % a.leaf_size or n // a.leaf_size < (3 if topology == "ring" else 2)):
                    t.log(f"{n:5} nodes, {topology:10}: skipped (not whole access switches of {a.leaf_size})")
                    continue
                if topology == "star" and n > network.LEAF_MAX:
                    t.log(f"{n:5} nodes, star      : skipped (a bridge has {network.LEAF_MAX} node ports)")
                    continue
                t.data["runs"].append(one(t, n, topology, a))
    finally:
        t.save()
    return 0 if all(r["verify"] == "PASS" for r in t.data["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
