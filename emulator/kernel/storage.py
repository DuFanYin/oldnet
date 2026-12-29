"""The nodes' storage: a memory file system (tmpfs) each, of the size the config gives ([storage] each), mounted at
the node's directory under [storage] dir (Node.storage).

What a node keeps there outlives its process, which is all a run asks of a storage: it kills nodes, stops them and
empties their storage, and never takes the power away. The time a read or a write takes is the device's, which the
node pads for itself; so nothing is gained by a disk under it, and a disk shared with others is spared the sync of
every write of every node. A storage that is full is the one node's own: its writes fail, as a device's would. Its
pages are counted in the node's cgroup, whose limit is the node's memory and its storage (cgroup.py).

The mounts are told from others' by their source's name, as the namespaces are by theirs.
"""

import ctypes
import os
import subprocess
from pathlib import Path

from emulator.cluster.cluster import Cluster
from emulator.host.facts import mounts
from emulator.kernel import side_by_side

SOURCE = "oldnet-storage"
MNT_DETACH = 2


def mounted() -> list[str]:
    """where the emulator's storages are mounted now"""
    return sorted(m.target for m in mounts() if m.source == SOURCE)


def mount(cluster: Cluster) -> None:
    """every node's storage, if the cluster has them: its directory made, a memory file system of its size on it"""
    if not cluster.storage:
        return
    for target in (n.storage for n in cluster.nodes if n.storage):
        Path(target).mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["mount", "-t", "tmpfs", "-o", f"size={cluster.storage.each},mode=0755", SOURCE, target],
            check=True,
            capture_output=True,
            text=True,
            process_group=0,
        )


def unmount() -> tuple[int, list[str]]:
    """Every storage of the emulator's unmounted and its directory removed (the nodes' processes must be gone:
    cgroup.destroy). Goes on past one it cannot unmount; returns how many there were and what could not be removed."""
    targets = mounted()

    def one(t: str) -> str | None:
        r = subprocess.run(["umount", t], capture_output=True, text=True, process_group=0)
        if r.returncode:
            return f"storage {t} ({r.stderr.strip()[:200]})"
        try:
            Path(t).rmdir()
        except OSError:
            pass
        return None

    return len(targets), [x for x in side_by_side(one, targets) if x]


def detach() -> tuple[int, list[str]]:
    """Every storage of the emulator's out of sight at once, its memory free as soon as nobody has a file of it open:
    by the system call alone, no program started. How many, and what could not be"""
    libc, targets, left = ctypes.CDLL(None, use_errno=True), mounted(), []
    for t in targets:
        if libc.umount2(os.fsencode(t), MNT_DETACH):
            left.append(f"storage {t} ({os.strerror(ctypes.get_errno())})")
    return len(targets), left
