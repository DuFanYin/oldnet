"""The nodes' isolation: cgroup, CPUs, memory, scheduler slice (python -m emulator.validate isolation)."""

import subprocess
from dataclasses import replace

from common.ranges import parse_list
from common.record import ExperimentTest
from emulator.cluster.config import wan32
from emulator.host.facts import CG, keyed
from emulator.host.this_host import CCD0
from emulator.kernel import cgroup, launch
from emulator.lifecycle import emulated


def isolation(t: ExperimentTest) -> None:
    """every node in its own cgroup and on its CPUs; a node over memory.max is OOM-killed and no
    other node is; the slice launch sets is the one the process runs with; RuntimeError if any is not so"""
    with emulated(t, wan32(cpus=t.cpus or CCD0)) as emu:
        cluster = emu.cluster
        nodes = cluster.nodes
        res = emu.run_nodes(
            t,
            {
                n.id: ["sh", "-c", "cat /proc/self/cgroup; nproc; grep Cpus_allowed_list /proc/self/status"]
                for n in nodes
            },
            "where",
            parse=False,
        )
        bad = []
        for n in nodes:
            lines = res[n.id].split()
            cg, cpus = lines[0], lines[-1]
            want_cg = f"0::/{cgroup.NODES.relative_to(CG)}/{n.ns}"
            if cg != want_cg or parse_list(cpus) != parse_list(n.cpus):
                bad.append(f"{n.ns}: {cg} on {cpus}, want {n.cpus}")
        t.log(f"== placement: {len(nodes)} nodes, {len(bad)} wrong" + "".join("\n  " + b for b in bad))
        t.data["placement_wrong"] = bad

        # memory: one node allocates half a GiB more than its memory.max
        victim, other = 1, 0
        limit = int((cgroup.NODES / nodes[victim].ns / "memory.max").read_text())

        def ooms() -> dict[int, int]:
            return {n.id: keyed(cgroup.NODES / n.ns / "memory.events")["oom_kill"] for n in nodes}

        before = ooms()
        p = emu.spawn(t, victim, ["python3", "-c", f"a = bytearray({limit + (512 << 20)}); print('allocated')"], "oom")
        rc = p.wait()
        after = ooms()
        killed = {i: after[i] - before[i] for i in after if after[i] != before[i]}
        alive = emu.spawn(t, other, ["true"], "alive").wait()
        t.log(
            f"== memory: node {victim} allocates {(limit >> 20) + 512} MiB over a {limit >> 20} MiB "
            f"memory.max: exit {rc} (137 = SIGKILL), oom kills by node {killed}; node {other} runs: exit {alive}"
        )
        t.data["memory"] = {"exit": rc, "oom_kills": killed, "other_exit": alive}

        # slice: what launch -s sets is what the process runs with
        got = {}
        for s in (0, 300, 1000):
            cluster_s = replace(cluster, cpu=replace(cluster.cpu, slice_us=s))
            out = t.out / f"slice-{s}.out"
            with open(out, "w") as f:
                subprocess.run(
                    launch.argv(cluster_s, nodes[0], ["grep", "se.slice", "/proc/self/sched"]), stdout=f, check=True
                )
            got[s] = int(out.read_text().split(":")[1]) // 1000
        t.log(
            "== slice: launch -s -> se.slice: "
            + ", ".join(f"{'default' if s == 0 else f'{s} us'} -> {v} us" for s, v in got.items())
        )
        t.data["slice_us"] = got
    wrong = (
        bad
        + [f"memory: {t.data['memory']}"] * (rc != 137 or killed != {victim: 1} or alive != 0)
        + [f"slice: {got}"] * (got[300] != 300 or got[1000] != 1000)
    )
    t.log("== isolation: " + ("PASS" if not wrong else "FAIL: " + "; ".join(wrong)))
    if wrong:
        raise RuntimeError(f"isolation: {len(wrong)} wrong")
