"""The host's facts, read only: the CPUs and memory the container may use, where each CPU is (its CCD and core, the
other thread of its core), the clock its cores are locked at; what the kernel counts (the CPU times of /proc/stat, a
cgroup's keyed files and pressure files, a process's /proc/<pid>/status), parsed in one place; and lists of CPUs or
nodes written as ranges (0-3,7). What the emulator lays its nodes out by (emulator/config.py) and what experiments
count by."""
import os
import re
from pathlib import Path

from emulator.devices import HOST_REF_GHZ

CG = Path("/sys/fs/cgroup")             # the container's own cgroup
SYS = Path("/sys/devices/system/cpu")
CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


def limits():
    """The container's allowed CPUs and memory (bytes, None when unlimited)."""
    cpus = (CG / "cpuset.cpus.effective").read_text().strip()
    mem = (CG / "memory.max").read_text().strip()
    return cpus, None if mem == "max" else int(mem)


def ccd_and_core_of(cpus):
    """{cpu: (ccd, core)} for the given logical CPUs; ccd is the L3 cache id."""
    info = {}
    for c in cpus:
        d = SYS / f"cpu{c}"
        core = int((d / "topology/core_id").read_text())
        l3 = d / "cache/index3/id"
        ccd = int(l3.read_text()) if l3.exists() else 0
        info[c] = (ccd, core)
    return info


def facts():
    """what a config is laid out on (emulator/config.py, build): the container's limits ({"cpus": its allowed CPUs,
    "memory": bytes or None}) and where those CPUs are (ccd_and_core_of)"""
    cpus_s, mem = limits()
    allowed = parse_list(cpus_s)
    return {"cpus": allowed, "memory": mem}, ccd_and_core_of(allowed)


def sibling(cpu):
    """the other hardware thread of cpu's core, or None"""
    p = SYS / f"cpu{cpu}" / "topology" / "thread_siblings_list"
    others = [c for c in parse_list(p.read_text()) if c != cpu] if p.exists() else []
    return others[0] if others else None


def host_clock(cpus=None, sys_dir="/sys"):
    """(GHz, locked): the clock the run's host cores hold: the one every CPU of cpus (default this process's) is
    locked at (scaling_min_freq = scaling_max_freq, emulator/freq_lock.sh), or, if any is not locked or they differ,
    HOST_REF_GHZ and False"""
    freqs = set()
    for c in sorted(cpus if cpus is not None else os.sched_getaffinity(0)):
        d = Path(sys_dir) / f"devices/system/cpu/cpu{c}/cpufreq"
        try:
            lo, hi = (int((d / f).read_text()) for f in ("scaling_min_freq", "scaling_max_freq"))
        except (OSError, ValueError):
            return HOST_REF_GHZ, False
        if lo != hi:
            return HOST_REF_GHZ, False
        freqs.add(hi)
    if len(freqs) != 1:
        return HOST_REF_GHZ, False
    return freqs.pop() / 1e6, True


def parse_list(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]: CPUs or nodes; empty parts are skipped (ValueError if a part is not a number
    or a range of them)"""
    out = []
    for part in text.strip().split(","):
        if not part:
            continue
        lo, dash, hi = part.partition("-")
        out += range(int(lo), int(hi) + 1) if dash else [int(lo)]
    return out


def fmt_list(items):
    """[0, 1, 2, 3, 7] -> '0-3,7'"""
    items = sorted(items)
    out, i = [], 0
    while i < len(items):
        j = i
        while j + 1 < len(items) and items[j + 1] == items[j] + 1:
            j += 1
        out.append(str(items[i]) if i == j else f"{items[i]}-{items[j]}")
        i = j + 1
    return ",".join(out)


def proc_stat(text=None):
    """{cpu: {field: ticks}} for every logical CPU, from /proc/stat (or its text): CPU_FIELDS in USER_HZ ticks"""
    if text is None:
        text = Path("/proc/stat").read_text()
    out = {}
    for line in text.splitlines():
        f = line.split()
        if f and f[0].startswith("cpu") and f[0] != "cpu":
            out[int(f[0][3:])] = dict(zip(CPU_FIELDS, map(int, f[1:1 + len(CPU_FIELDS)]), strict=True))
    return out


def cpu_sum(per_cpu, cpus):
    """the CPU times of cpus (proc_stat()'s) summed: {field: ticks}"""
    tot = dict.fromkeys(CPU_FIELDS, 0)
    for c in cpus:
        for k in CPU_FIELDS:
            tot[k] += per_cpu[c][k]
    return tot


def busy(times):
    """the ticks of times (one CPU's or a sum) that were busy: all but idle and iowait"""
    return sum(times[k] for k in CPU_FIELDS) - times["idle"] - times["iowait"]


def parse_keyed(text):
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


def keyed(path):
    """a cgroup's flat keyed file (cpu.stat, memory.stat, memory.events) as {name: int}; {} if it cannot be read"""
    try:
        return parse_keyed(Path(path).read_text())
    except OSError:
        return {}


def pressure_full_us(path):
    """the total of a pressure file's full line (memory.pressure: us all of its tasks stalled), None if it cannot
    be read"""
    try:
        text = Path(path).read_text()
    except OSError:
        return None
    m = re.search(r"^full .*\btotal=(\d+)", text, re.M)
    return int(m.group(1)) if m else None


def proc_status(pid):
    """VmHWM and VmRSS of a process, bytes (None if it is gone)"""
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    v = dict(re.findall(r"^(VmHWM|VmRSS):\s+(\d+) kB", text, re.M))
    return int(v.get("VmHWM", 0)) * 1024, int(v.get("VmRSS", 0)) * 1024
