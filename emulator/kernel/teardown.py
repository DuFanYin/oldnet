"""Everything of the emulator's taken out of the kernel, whoever does it: down, a bring-up that failed, the guard."""

import subprocess
from collections.abc import Sequence

from emulator.kernel import cgroup, netns, rdt, storage


def take_down(groups: Sequence[str] | None, burners: list[subprocess.Popen[bytes]]) -> tuple[dict[str, int], list[str]]:
    """Each step whatever the others left: what runs in the nodes and the burners (killed) and their cgroups, the
    nodes' storages, the resctrl groups named (None: all of OldNet's name), the namespaces; the burners this process
    started reaped. {what: how many removed}, and what could not be"""
    gone, left = {}, []
    gone["node cgroups"], more = cgroup.destroy()
    left += more
    try:
        stored, more = storage.unmount()
        if stored:
            gone["storages"] = stored
        left += more
    except OSError as e:
        left.append(f"storages ({e})")
    while burners:  # killed with their cgroups: reaped
        p = burners.pop()
        if p.poll() is None:
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:  # left to init
                pass
    try:
        gone["resctrl groups"], more = rdt.destroy(groups)
        left += more
    except OSError as e:
        left.append(f"resctrl groups ({e})")
    try:
        gone["namespaces (the nodes and the router)"], more = netns.down()
        left += more
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        left.append(f"namespaces ({str(e).strip()[:300]})")
    return gone, left


def describe_removed(gone: dict[str, int], left: Sequence[str] = ()) -> str:
    return (
        "removed "
        + ", ".join(f"{n} {what}" for what, n in gone.items())
        + (f"; left: {'; '.join(left)}" if left else "")
    )
