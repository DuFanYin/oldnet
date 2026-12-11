"""resctrl groups for the nodes: memory bandwidth and L3 limits (AMD L3 QoS / Intel RDT).

resctrl is one filesystem for the whole host. The emulator only creates its own groups (oldnet-g<k>)
and puts only node processes in them (through launch -r), so the root group, where every other
process on the host lives, keeps its unlimited bandwidth and full L3. Removing a group moves
anything left in it back to the root group.
"""
import re
import subprocess
from pathlib import Path

RESCTRL = Path("/sys/fs/resctrl")
GROUP_RE = re.compile(r"^oldnet-g\d+$")


def ensure_mounted():
    if not (RESCTRL / "info").is_dir():
        subprocess.run(["mount", "-t", "resctrl", "resctrl", str(RESCTRL)], check=True)


def create(topo):
    ensure_mounted()
    for g in topo["rdt"]["groups"]:
        d = RESCTRL / g["name"]
        d.mkdir()
        dom = g["domains"]
        (d / "schemata").write_text("MB:" + ";".join(f"{c}={v['mb']}" for c, v in sorted(dom.items())) + "\n")
        (d / "schemata").write_text("L3:" + ";".join(f"{c}={v['l3']}" for c, v in sorted(dom.items())) + "\n")


def group_dir(name):
    return RESCTRL / name


def destroy():
    if not (RESCTRL / "info").is_dir():
        return 0
    gone = 0
    for d in RESCTRL.iterdir():
        if d.is_dir() and GROUP_RE.match(d.name):
            d.rmdir()
            gone += 1
    return gone
