"""resctrl groups for the nodes: memory bandwidth and L3 limits (AMD L3 QoS / Intel RDT).

resctrl is one filesystem for the whole host. The emulator only creates its own groups (oldnet-g<k>)
and puts only node processes in them (through launch -r), so the root group, where every other
process on the host lives, keeps its unlimited bandwidth and full L3. Removing a group moves
anything left in it back to the root group. Another OldNet on the same host names its groups the same way, so
`down` removes the groups its state names, and every oldnet-g<k> only when there is no state.
"""
import subprocess
from pathlib import Path

from emulator.config import GROUP_RE

RESCTRL = Path("/sys/fs/resctrl")


def ensure_mounted():
    if not (RESCTRL / "info").is_dir():
        subprocess.run(["mount", "-t", "resctrl", "resctrl", str(RESCTRL)], check=True)


def schemata(group):
    """what is written to a group's schemata, in order: its memory bandwidth on each CCD, then its L3 ways"""
    dom = group["ccds"]
    return ["MB:" + ";".join(f"{c}={v['mb']}" for c, v in sorted(dom.items())) + "\n",
            "L3:" + ";".join(f"{c}={v['l3']}" for c, v in sorted(dom.items())) + "\n"]


def create(cluster, made):
    """the groups of the cluster, each appended to made once it exists (so that a bring-up that fails removes those
    only); FileExistsError if one is there already"""
    ensure_mounted()
    for g in cluster["rdt"]["groups"]:
        d = RESCTRL / g["name"]
        d.mkdir()
        made.append(g["name"])
        for line in schemata(g):
            (d / "schemata").write_text(line)


def group_dir(name):
    return RESCTRL / name


def existing(names=None):
    """the groups there are of names, or of the emulator's name (oldnet-g<k>) when names is None"""
    if not (RESCTRL / "info").is_dir():
        return []
    if names is not None:
        return [n for n in names if (RESCTRL / n).is_dir()]
    return sorted(d.name for d in RESCTRL.iterdir() if d.is_dir() and GROUP_RE.match(d.name))


def destroy(names=None):
    """Remove the groups named that are there; with None, every group of the emulator's name (another OldNet's
    on this host too: only when nothing says which are ours). Returns how many were removed and what could not
    be."""
    gone, left = 0, []
    for name in existing(names):
        try:
            (RESCTRL / name).rmdir()
            gone += 1
        except OSError as e:
            left.append(f"resctrl group {name} ({e.strerror})")
    return gone, left
