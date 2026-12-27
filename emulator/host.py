"""The host's facts. Read from it (nothing here writes): the CPUs and memory the container may use, where each CPU is
(its CCD and core, the other thread of its core); what the kernel counts (the CPU times of /proc/stat, the softirqs, a
cgroup's keyed files and pressure files, a process's /proc/<pid>/status), parsed in one place. Of this host, what cannot
be read from it. And lists of CPUs or nodes written as ranges (0-3,7). What the emulator lays its nodes out by
(emulator/config.py) and what experiments count by."""
import re
from pathlib import Path

CG = Path("/sys/fs/cgroup")             # the container's own cgroup
SYS = Path("/sys/devices/system/cpu")
CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")

# This host, by its CPU and as measured on it: what cannot be read from it. Cores of two threads in CCDs of 8, each CCD
# with an L3 of its own. resctrl (AMD L3 QoS): 16 classes of service, one kept by the root group; a bandwidth limit
# applies to all the threads of a class on one CCD together; L3 has 16 ways of 2 MB per CCD, a group gets one
CCD0 = "0-7,32-39"      # both threads of CCD 0's 8 cores: where experiments run unless told otherwise
RDT_GROUPS = 15
RDT_SUPPLY_GBS = 50     # what all of a CCD's groups may draw at once, under its ~55 GB/s
STREAM32_GBS = 1.75     # what each of 32 nodes on a CCD, two a thread, reads of memory with all of them streaming at
                        # once (uv run -m emulator.validate calib)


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


def busy_between(before, after):
    """{cpu: (its ticks busy, its ticks in all)} between two looks at the CPUs (proc_stat()), of those in both"""
    return {c: (busy(after[c]) - busy(before[c]), sum(after[c].values()) - sum(before[c].values()))
            for c in after if c in before}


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


def softirqs(text=None):
    """{softirq: {cpu: how many}} since the host is up, from /proc/softirqs (or its text)"""
    if text is None:
        text = Path("/proc/softirqs").read_text()
    head, *rows = text.splitlines()
    cpus = [int(name[3:]) for name in head.split()]
    return {name[:-1]: dict(zip(cpus, map(int, counts), strict=True)) for name, *counts in map(str.split, rows)}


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
