"""The host's facts, read from it: the CPUs and memory the container may use, where each CPU is (its CCD and core, the
other thread of its core); what the kernel counts (the CPU times of /proc/stat, the softirqs, a cgroup's keyed files and
pressure files, a process's /proc/<pid>/status), parsed in one place. What the emulator lays its nodes out by
(emulator/cluster/build.py) and what experiments count by."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

from common.ranges import parse_list

CG = Path("/sys/fs/cgroup")  # the container's own cgroup
SYS = Path("/sys/devices/system/cpu")
CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


@dataclass(frozen=True)
class HostFacts:
    """What a config is laid out on: the container's CPUs and its memory (None: no limit), and where those CPUs are"""

    cpus: list[int]
    memory: int | None
    places: dict[int, tuple[int, int]]  # by CPU: its CCD and its core


def limits() -> tuple[str, int | None]:
    """The container's allowed CPUs and memory (bytes, None when unlimited)."""
    cpus = (CG / "cpuset.cpus.effective").read_text().strip()
    mem = (CG / "memory.max").read_text().strip()
    return cpus, None if mem == "max" else int(mem)


def available_memory() -> int:
    """The host's memory available to who asks next, bytes: /proc/meminfo is the host's in the container too."""
    return parse_keyed(Path("/proc/meminfo").read_text().replace(":", "").replace(" kB", ""))["MemAvailable"] << 10


def held_memory() -> int:
    """What the container holds, bytes: its memory but the files' pages, which the kernel drops as it needs them."""
    pages = keyed(CG / "memory.stat")
    return int((CG / "memory.current").read_text()) - pages.get("active_file", 0) - pages.get("inactive_file", 0)


class Mount(NamedTuple):
    source: str
    target: str
    type: str


def mounts() -> list[Mount]:
    """What is mounted in this process's mount namespace, the last on a target the one seen there."""
    lines = Path("/proc/self/mounts").read_text().splitlines()
    return [Mount(*(re.sub(r"\\(\d{3})", lambda m: chr(int(m[1], 8)), x) for x in line.split()[:3])) for line in lines]


def in_d_state() -> list[tuple[str, str]]:
    """Each process of the container that is in D state now: its name and the kernel function it sleeps in ("0": it
    says none)."""
    found = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                said = (p / "stat").read_text()
                if said[said.rfind(")") + 2] == "D":
                    found.append((said[said.find("(") + 1 : said.rfind(")")], (p / "wchan").read_text()))
            except OSError:  # it is gone
                pass
    return found


def ccd_and_core_of(cpus: Iterable[int]) -> dict[int, tuple[int, int]]:
    """{cpu: (ccd, core)} for the given logical CPUs; ccd is the L3 cache id."""
    info = {}
    for c in cpus:
        d = SYS / f"cpu{c}"
        core = int((d / "topology/core_id").read_text())
        l3 = d / "cache/index3/id"
        ccd = int(l3.read_text()) if l3.exists() else 0
        info[c] = (ccd, core)
    return info


def read_facts() -> HostFacts:
    cpus, memory = limits()
    return HostFacts(parse_list(cpus), memory, ccd_and_core_of(parse_list(cpus)))


def sibling(cpu: int) -> int | None:
    """the other hardware thread of cpu's core, or None"""
    p = SYS / f"cpu{cpu}" / "topology" / "thread_siblings_list"
    others = [c for c in parse_list(p.read_text()) if c != cpu] if p.exists() else []
    return others[0] if others else None


def proc_stat(text: str | None = None) -> dict[int, dict[str, int]]:
    """{cpu: {field: ticks}} for every logical CPU, from /proc/stat (or its text): CPU_FIELDS in USER_HZ ticks"""
    if text is None:
        text = Path("/proc/stat").read_text()
    out = {}
    for line in text.splitlines():
        f = line.split()
        if f and f[0].startswith("cpu") and f[0] != "cpu":
            out[int(f[0][3:])] = dict(zip(CPU_FIELDS, map(int, f[1 : 1 + len(CPU_FIELDS)]), strict=True))
    return out


def busy_between(before: dict[int, dict[str, int]], after: dict[int, dict[str, int]]) -> dict[int, tuple[int, int]]:
    """{cpu: (its ticks busy, its ticks in all)} between two looks at the CPUs (proc_stat()), of those in both"""
    return {
        c: (busy(after[c]) - busy(before[c]), sum(after[c].values()) - sum(before[c].values()))
        for c in after
        if c in before
    }


def busy_shares(before: dict[int, dict[str, int]], after: dict[int, dict[str, int]]) -> dict[int, float]:
    """{cpu: the share of the time between two looks (proc_stat()) that it was busy, whoever ran there}"""
    return {c: busy / total if total > 0 else 0.0 for c, (busy, total) in busy_between(before, after).items()}


def cpu_sum(per_cpu: dict[int, dict[str, int]], cpus: Iterable[int]) -> dict[str, int]:
    """the CPU times of cpus (proc_stat()'s) summed: {field: ticks}"""
    tot = dict.fromkeys(CPU_FIELDS, 0)
    for c in cpus:
        for k in CPU_FIELDS:
            tot[k] += per_cpu[c][k]
    return tot


def busy(times: dict[str, int]) -> int:
    """the ticks of times (one CPU's or a sum) that were busy: all but idle and iowait"""
    return sum(times[k] for k in CPU_FIELDS) - times["idle"] - times["iowait"]


def softirqs(text: str | None = None) -> dict[str, dict[int, int]]:
    """{softirq: {cpu: how many}} since the host is up, from /proc/softirqs (or its text)"""
    if text is None:
        text = Path("/proc/softirqs").read_text()
    head, *rows = text.splitlines()
    cpus = [int(name[3:]) for name in head.split()]
    return {name[:-1]: dict(zip(cpus, map(int, counts), strict=True)) for name, *counts in map(str.split, rows)}


def parse_keyed(text: str) -> dict[str, int]:
    """a flat keyed file's text ("name value" a line) -> {name: int}; lines of another shape are left out"""
    out = {}
    for line in text.splitlines():
        f = line.split()
        if len(f) == 2:
            try:
                out[f[0]] = int(f[1])
            except ValueError:
                pass
    return out


def keyed(path: Path) -> dict[str, int]:
    """a cgroup's flat keyed file (cpu.stat, memory.stat, memory.events) as {name: int}; {} if it cannot be read"""
    try:
        return parse_keyed(Path(path).read_text())
    except OSError:
        return {}


def pressure_full_us(path: Path) -> int | None:
    """the total of a pressure file's full line (memory.pressure: us all of its tasks stalled), None if it cannot
    be read"""
    try:
        text = Path(path).read_text()
    except OSError:
        return None
    m = re.search(r"^full .*\btotal=(\d+)", text, re.M)
    return int(m.group(1)) if m else None


def proc_status(pid: int) -> tuple[int, int] | None:
    """VmHWM and VmRSS of a process, bytes (None if it is gone)"""
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    v = dict(re.findall(r"^(VmHWM|VmRSS):\s+(\d+) kB", text, re.M))
    return int(v.get("VmHWM", 0)) * 1024, int(v.get("VmRSS", 0)) * 1024
