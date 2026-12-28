"""The nodes' storage: a memory file system (tmpfs) each, of the size the config gives ([storage] each), mounted at
the node's directory under [storage] dir (emulator/config.py: a node's "storage").

What a node keeps there outlives its process, which is all a run asks of a storage: it kills nodes, stops them and
empties their storage, and never takes the power away. The time a read or a write takes is the device's, which the
node pads for itself; so nothing is gained by a disk under it, and a disk shared with others is spared the sync of
every write of every node. A storage that is full is the one node's own: its writes fail, as a device's would. Its
pages are counted in the node's cgroup, whose limit is the node's memory and its storage (emulator/cgroup.py).

The mounts are told from others' by their source's name, as the namespaces are by theirs.
"""
import subprocess
from pathlib import Path

from emulator.netns import each_netns

SOURCE = "oldnet-storage"


def mounted():
    """where the emulator's storages are mounted now"""
    r = subprocess.run(["findmnt", "-rn", "-S", SOURCE, "-o", "TARGET"], capture_output=True, text=True,
                       process_group=0)
    return sorted(r.stdout.split())


def mount(cluster):
    """every node's storage, if the cluster has them: its directory made, a memory file system of its size on it"""
    st = cluster.get("storage")
    if not st:
        return

    for n in cluster["nodes"]:
        Path(n["storage"]).mkdir(parents=True, exist_ok=True)
        subprocess.run(["mount", "-t", "tmpfs", "-o", f"size={st['each']},mode=0755", SOURCE, n["storage"]],
                       check=True, capture_output=True, text=True, process_group=0)


def unmount():
    """Every storage of the emulator's unmounted and its directory removed (the nodes' processes must be gone:
    cgroup.destroy). Goes on past one it cannot unmount; returns how many there were and what could not be removed."""
    targets = mounted()

    def one(t):
        r = subprocess.run(["umount", t], capture_output=True, text=True, process_group=0)
        if r.returncode:
            return f"storage {t} ({r.stderr.strip()[:200]})"
        try:
            Path(t).rmdir()
        except OSError:
            pass
        return None
    return len(targets), [x for x in each_netns(one, targets) if x]
