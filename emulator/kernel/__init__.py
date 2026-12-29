"""The cluster put into the kernel and taken out again, each part by the one unit that owns it: the network (netns), the
cgroups (cgroup), the storages (storage), the resctrl groups (rdt); all of it out at once (teardown); and the way into a
node, by which a program starts there (launch)."""

from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

# How many processes of ours at once set up, enter or leave what a node is. Each takes locks that the whole host has one
# of (the network's, the mounts', the cgroups'): more of them would not get through faster, and the host's other users
# would wait behind them. So few, whatever the number of nodes
AT_ONCE = 4


def side_by_side[T, R](fn: Callable[[T], R], items: Iterable[T]) -> list[R]:
    """fn(item) for every item, AT_ONCE at a time (each waits for a process of its own); their results in order; the
    first error raised once all are done"""
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(AT_ONCE, len(items))) as ex:
        return list(ex.map(fn, items))
