"""The nodes' isolation: cgroup, CPUs, memory, scheduler slice (python -m emulator.validate isolation)."""
import subprocess

from emulator import cgroup, launch
from emulator import cpus as cpumod
from emulator.harness import run_nodes, spawn, up
from emulator.validate.common import tree32


def isolation(t):
    """every node in its own cgroup and on its CPUs; a node over memory.max is OOM-killed and no
    other node is; the slice launch sets is the one the process runs with"""
    with up(t, tree32()) as st:
        topo = st["topo"]
        nodes = topo["nodes"]
        res = run_nodes(t, st, {n["id"]: ["sh", "-c", "cat /proc/self/cgroup; nproc; "
                                          "grep Cpus_allowed_list /proc/self/status"] for n in nodes},
                        "where", parse=False)
        bad = []
        for n in nodes:
            lines = res[n["id"]].split()
            cg, cpus = lines[0], lines[-1]
            want_cg = f"0::/{cgroup.NODES.relative_to(cgroup.CG)}/{n['ns']}"
            if cg != want_cg or cpumod.parse_list(cpus) != cpumod.parse_list(n["cpus"]):
                bad.append(f"{n['ns']}: {cg} on {cpus}, want {n['cpus']}")
        t.log(f"== placement: {len(nodes)} nodes, {len(bad)} wrong" + "".join("\n  " + b for b in bad))
        t.data["placement_wrong"] = bad

        # memory: one node allocates half a GiB more than its memory.max
        victim, other = 1, 0
        limit = int((cgroup.NODES / nodes[victim]["ns"] / "memory.max").read_text())

        def ooms():
            return {n["id"]: int(dict(line.split() for line in (cgroup.NODES / n["ns"] / "memory.events")
                                      .read_text().splitlines())["oom_kill"]) for n in nodes}
        before = ooms()
        p = spawn(t, st, victim, ["python3", "-c", f"a = bytearray({limit + (512 << 20)}); print('allocated')"],
                  "oom")
        rc = launch.exit_code(p.wait())
        after = ooms()
        killed = {i: after[i] - before[i] for i in after if after[i] != before[i]}
        alive = launch.exit_code(spawn(t, st, other, ["true"], "alive").wait())
        t.log(f"== memory: node {victim} allocates {(limit >> 20) + 512} MiB over a {limit >> 20} MiB "
              f"memory.max: exit {rc} (137 = SIGKILL), oom kills by node {killed}; node {other} runs: exit {alive}")
        t.data["memory"] = {"exit": rc, "oom_kills": killed, "other_exit": alive}

        # slice: what launch -s sets is what the process runs with
        got = {}
        for s in (0, 300, 1000):
            topo_s = dict(topo, cpu=dict(topo["cpu"], slice_us=s))
            out = t.out / f"slice-{s}.out"
            with open(out, "w") as f:
                subprocess.run(launch.argv(topo_s, nodes[0], ["grep", "se.slice", "/proc/self/sched"]),
                               stdout=f, check=True)
            got[s] = int(out.read_text().split(":")[1]) // 1000
        t.log("== slice: launch -s -> se.slice: " +
              ", ".join(f"{'default' if s == 0 else f'{s} us'} -> {v} us" for s, v in got.items()))
        t.data["slice_us"] = got
