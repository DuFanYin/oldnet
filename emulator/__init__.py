"""The emulator: nodes as network namespaces and cgroups on one host, their memory bandwidth and L3
capped with resctrl, links shaped with tc netem, a time dilation.

Run `uv run -m emulator <command>` (emulator/__main__.py); experiments bring it up and down in their own process
(emulator/lifecycle.py, emulated()). Its folders are its steps, each on those before it: host (read, never written),
cluster (worked out, nothing touched), state.py (what is up, as files), kernel (made and removed), then lifecycle.py,
the order of it all. guard stands by every bring-up and ends it when the host is in trouble; measure is what a run is
judged by; validate holds the emulator to what it claims.
"""

import os
import sys


def need_root(prog: str) -> None:
    if os.geteuid() != 0:
        sys.exit(f"{prog}: needs root: run it with docker exec -u root oldnet ...")
