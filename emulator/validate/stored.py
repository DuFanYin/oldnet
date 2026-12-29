"""The nodes' storage (python -m emulator.validate storage): a memory file system each, emulator/kernel/storage.py."""

from common.record import ExperimentTest
from emulator.cluster.config import Nodes, nodes_config
from emulator.host.facts import keyed
from emulator.host.this_host import CORES2_BOTH
from emulator.kernel import cgroup
from emulator.kernel import storage as storages
from emulator.lifecycle import emulated

MIB = 1 << 20
MEMORY, EACH = 64, 16  # a node's memory and its storage, MiB


def storage(t: ExperimentTest) -> None:
    """every node's storage is its own, of the size given, and holds what a process that ended wrote; one that is full
    refuses its node's writes and no other's; its pages are its node's cgroup's, whose limit is the node's memory and
    its storage; what the emulator starts is the first killed when the container is out of memory; nothing is left
    mounted once it is down"""
    cfg = nodes_config(
        "stored4",
        Nodes(4, {"cpu": 1, "memory": f"{MEMORY}M"}, t.cpus or CORES2_BOTH),
        storage={"dir": str(t.out / "storage"), "each": f"{EACH}M"},
    )
    bad = []

    def check(ok: bool, what: str) -> None:
        if not ok:
            bad.append(what)

    with emulated(t, cfg) as emu:
        nodes = emu.cluster.nodes
        cg = {n.id: cgroup.NODES / n.ns for n in nodes}

        def shmem(i: int) -> int:
            return keyed(cg[i] / "memory.stat")["shmem"]

        def ooms() -> dict[int, int]:
            return {i: keyed(d / "memory.events")["oom_kill"] for i, d in cg.items()}

        def sh(i: int, script: str, tag: str) -> tuple[int, list[str]]:
            p = emu.spawn(t, i, ["sh", "-c", script], tag)
            rc = p.wait()
            return rc, p.out_path.read_text().split()

        # each node's: mounted where the cluster says, of its size; and the process the first to be killed
        seen = {}
        for n in nodes:
            _, out = sh(
                n.id,
                f"cat /proc/self/oom_score_adj; df --output=size -B1 {n.storage} | tail -1; "
                f"findmnt -n -o SOURCE {n.storage}",
                "where",
            )
            seen[n.id] = out
            check(out == ["1000", str(EACH * MIB), storages.SOURCE], f"node {n.id}: {out}")
        t.log(
            f"== where: {len(nodes)} nodes, each oom_score_adj, its storage's bytes and source: "
            f"{sorted(set(map(tuple, seen.values())))}"
        )

        # what a process wrote is there for the next, and is counted in its node's cgroup alone
        d = {n.id: n.storage for n in nodes}
        rc_w, _ = sh(1, f"dd if=/dev/zero of={d[1]}/a bs=1M count=4 conv=fdatasync 2>/dev/null", "write")
        rc_r, size = sh(1, f"wc -c < {d[1]}/a", "read")
        counted = {i: shmem(i) for i in cg}
        check(rc_w == 0 and rc_r == 0 and size == [str(4 * MIB)], f"node 1 wrote 4 MiB: exits {rc_w}, {rc_r}, {size}")
        check(counted[1] >= 4 * MIB and counted[0] == 0, f"shmem by node {counted}")
        t.log(
            f"== kept: node 1 wrote 4 MiB and ended (exit {rc_w}); another process of it reads {size} bytes (exit "
            f"{rc_r}); shmem by node, MiB: { {i: round(v / MIB, 1) for i, v in counted.items()} }"
        )

        # a full one refuses its own node's writes, and no other's
        before = ooms()
        rc_full, _ = sh(1, f"dd if=/dev/zero of={d[1]}/b bs=1M count=32 2>&1 | grep -c 'No space left'", "full")
        _, used = sh(1, f"du -sb {d[1]} | cut -f1", "used")
        rc_other, _ = sh(2, f"dd if=/dev/zero of={d[2]}/a bs=1M count=4 conv=fdatasync 2>/dev/null", "other")
        check(
            rc_full == 0 and int(used[0]) <= EACH * MIB and rc_other == 0 and ooms() == before,
            f"full: {rc_full}, used {used}, the other's write {rc_other}, oom kills {ooms()}",
        )
        t.log(
            f"== full: node 1 writes 32 MiB more: no space left (exit {rc_full}), its storage holds {used[0]} "
            f"bytes; node 2 writes 4 MiB to its own: exit {rc_other}; oom kills {ooms()}"
        )

        # the cgroup's limit is the memory and the storage: with its storage full, node 3 has its memory still
        limit = int((cg[3] / "memory.max").read_text())
        sh(3, f"dd if=/dev/zero of={d[3]}/a bs=1M count=32 2>/dev/null; true", "fill")
        py = "python3 -c 'a = bytearray({} << 20); print(len(a))'"
        rc_in, _ = sh(3, py.format(MEMORY - 24), "within")
        rc_over, _ = sh(3, py.format(MEMORY + 16), "over")
        after = ooms()
        check(
            limit == (MEMORY + EACH) * MIB
            and rc_in == 0
            and rc_over == 137
            and {i for i in after if after[i] != before[i]} == {3},
            f"limit {limit}, within {rc_in}, over {rc_over}, oom kills {after}",
        )
        t.log(
            f"== limit: memory.max {limit >> 20} MiB ({MEMORY} and {EACH}); node 3, its storage full "
            f"({round(shmem(3) / MIB, 1)} MiB), allocates {MEMORY - 24} MiB: exit {rc_in}; {MEMORY + 16} MiB: exit "
            f"{rc_over} (137 = SIGKILL); oom kills by node {after}"
        )
    left = storages.mounted()
    check(not left and not any((t.out / "storage").iterdir()), f"left mounted {left}")
    t.log(f"== down: {len(left)} storages left mounted, {len(list((t.out / 'storage').iterdir()))} directories left")
    t.data["storage"] = {"failed": bad}
    t.log("== storage: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
    if bad:
        raise RuntimeError(f"storage: {len(bad)} wrong")
