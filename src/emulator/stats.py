"""What the kernel counts, read and parsed in one place: the CPU times of /proc/stat, a cgroup's keyed files
(cpu.stat, memory.stat, memory.events) and pressure files, a process's /proc/<pid>/status; and lists of CPUs or
nodes written as ranges (0-3,7)."""
import re
from pathlib import Path

CPU_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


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
