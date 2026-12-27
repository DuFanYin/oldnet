"""The emulator: nodes as network namespaces and cgroups on one host, their memory bandwidth and L3
capped with resctrl, links shaped with tc netem, a time dilation (docs/emulator.md).

Run `uv run -m emulator <command>` (emulator/__main__.py); experiments bring it up and down in their own process
(emulator/lifecycle.py, emulated()).
"""
import functools
import os
import sys

from common import ROOT
from common.device import device_lines

STATE = ROOT / "runs" / "emulator-up"  # what is up (active.json) and each config's last bring-up
ACTIVE = STATE / "active.json"
CG_OK = STATE / ".cg-ok"        # cginit --test: a new docker exec creates it to show docker exec still works


def need_root(prog):
    if os.geteuid() != 0:
        sys.exit(f"{prog}: needs root: run it with docker exec -u root oldnet ...")


@functools.cache
def system_link():
    """the link a node has unless a config gives its own (emulator/network.py's shape): the network's"""
    v = {k: float(line.split()[1]) for k, line in device_lines("host").items() if k.startswith("link_")}
    return {"up": f"{v['link_up_mbit']:g}mbit", "down": f"{v['link_down_mbit']:g}mbit",
            "delay": f"{v['link_delay_ms']:g}ms", "jitter": f"{v['link_jitter_ms']:g}ms",
            "loss": f"{v['link_loss'] * 100:g}%"}
