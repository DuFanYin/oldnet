"""The host tests/emulator_outputs.py runs the emulator on: a kernel that is a recorder at the boundary of processes and
files (Kernel), a clock that goes on only as something sleeps or is waited for (Clock), and programs in the nodes that
answer as they would on a quiet host (Nodes). It needs no root and touches nothing of the system."""

import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]

# 64 threads, cpu c and c + 32 on core c % 32, 8 cores a CCD: the CPUs and the memory the container may use
HOSTS = {"ccd0": ("0-7,32-39", 128 << 30), "all": ("0-63", None)}
CG, RESCTRL, CPU_SYS = Path("/sys/fs/cgroup"), Path("/sys/fs/resctrl"), Path("/sys/devices/system/cpu")
KERNEL = (CG, RESCTRL)
STORAGES = Path("/run/oldnet-storages")  # where the made-up runs' nodes' storages are mounted
REAL_RUN, REAL_POPEN = subprocess.run, subprocess.Popen  # device-info --device (the device's and the network's
# numbers) runs as it is
PROGRAMS = ("launch", "burn", *(f"probes/{p}" for p in ("matvec", "stream", "latency", "scheduling")))
MIB = 1 << 20


class Clock:
    """the time, which only sleeping and waiting for a program move on; the date stands still"""

    DATE = time.strptime("2026-12-27", "%Y-%m-%d")

    def __init__(self):
        self.now = 1000.0  # s, monotonic

    def sleep(self, s):
        self.now += max(0.0, s)

    @contextlib.contextmanager
    def patched(self):
        strftime = time.strftime
        with (
            mock.patch.object(time, "sleep", self.sleep),
            mock.patch.object(time, "monotonic", lambda: self.now),
            mock.patch.object(time, "monotonic_ns", lambda: round(self.now * 1e9)),
            mock.patch.object(time, "strftime", lambda form: strftime(form, self.DATE)),
        ):
            yield


class Program:
    """a program started in a node: it writes what it has to say, and ends, as it is waited for"""

    def __init__(self, kernel, pid, ns, cmd, out):
        self.k, self.pid, self.ns, self.cmd, self.out, self.returncode = kernel, pid, ns, cmd, out, None
        self.start, self.end = kernel.nodes.when(cmd)

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            self.k.clock.now = max(self.k.clock.now, self.end)
            text, self.returncode = self.k.nodes.answer(self.ns, self.cmd, self.start, self.end)
            with open(self.out, "a") as f:
                f.write(text)
            self.k.leave(self.ns, self.pid)
        return self.returncode


class Nodes:
    """what the programs the emulator's own checks run in the nodes say, by what they are asked and by what the kernel
    gave the node: its CPUs, its memory, its storage, whom the router lets it hear"""

    def __init__(self, kernel):
        self.k = kernel
        self.stored = {}  # path -> bytes
        self.tables = {}  # the router's routing tables: number -> [addresses with a black hole there]
        self.rules = set()  # (namespace, the table what comes in from it is looked up in first)
        self.cuts = [(0.0, frozenset())]  # from when, the (namespace, address) the router drops

    # files of a node's cgroup
    def cg(self, ns, name, text=None):
        p = self.k.roots[CG] / "nodes" / ns / name
        if text is not None:
            p.write_text(text)
        return p.read_text() if p.exists() else ""

    def router(self, line):
        """a line of the router's batch: the cuts' (emulator/cluster/network.py, cut_lines)"""
        f = line.split()
        if f[:3] == ["route", "add", "blackhole"]:
            self.tables.setdefault(f[5], []).append(f[3].removesuffix("/32"))
        elif f[:3] == ["route", "flush", "table"]:
            self.tables.pop(f[3])
        elif f[:2] == ["rule", "add"]:
            self.rules.add((f[5], f[7]))
        elif f[:2] == ["rule", "del"]:
            self.rules.remove((f[5], f[7]))
        else:
            return
        self.cuts.append(
            (self.k.clock.now, frozenset((ns, ip) for ns, t in self.rules for ip in self.tables.get(t, ())))
        )

    def when(self, cmd):
        """when a program started now begins and ends, s"""
        at = {o: float(v) for o, v in zip(cmd, cmd[1:], strict=False) if o in ("--start", "--dur", "-t")}
        now = self.k.clock.now
        if cmd[0] == sys.executable:  # -m emulator.validate.cuts <me> <addresses> <start ns> <seconds>
            return int(cmd[5]) / 1e9, int(cmd[5]) / 1e9 + float(cmd[6])
        start = at["--start"] / 1e9 if "--start" in at else now
        return start, start + (at.get("--dur") or at.get("-t") or 0.1)

    def answer(self, ns, cmd, start, end):
        """(what it writes, its exit status)"""
        name, i, opt = Path(cmd[0]).name, int(ns[1:]), dict(zip(cmd, cmd[1:], strict=False))
        if cmd[0] == sys.executable:
            return self.heard(ns, cmd, start, end)
        if name == "matvec":
            return self.say(weight_gbs=2 + i / 100, late_us=i)
        if name == "stream":
            return self.say(gbs=3 + i / 100, late_us=i)
        if name == "scheduling":
            wakes = opt["--mode"] == "wake"
            return self.say(
                late_us=i,
                hist=self.hist([40 + i, 90] if wakes else [1000 + i, 3000]),
                **({} if wakes else {"ran": 0.5 + i / 1000}),
            )
        if name == "latency":
            return self.say(
                sent=100,
                recv=100,
                send_err=0,
                late_us=i,
                kernel=self.hist([23900, 24600 + i]),
                app=self.hist([24000, 24900 + i]),
            )
        if name == "ping":
            return (
                "50 packets transmitted, 50 received, 0% packet loss, time 2450ms\n"
                f"rtt min/avg/max/mdev = 40.1/44.{i:02}/47.9/1.6 ms\n"
            ), 0
        if name == "iperf3":
            return self.say(end={"sum_received": {"bits_per_second": 19e6 + 1e4 * i}})
        if name in ("sh", "python3"):
            return self.script(ns, cmd[2])
        if name == "grep":  # se.slice of /proc/self/sched
            return f"se.slice   :   {self.k.slice_us * 1000 or 3000000}\n", 0
        if name == "true":
            return "", 0
        raise AssertionError(f"a program the made-up nodes do not know: {cmd}")

    @staticmethod
    def say(**values):
        return json.dumps(values) + "\n", 0

    @staticmethod
    def hist(us):
        """a probe's histogram of these times (emulator/measure/probes/common.h)"""
        return {
            "count": len(us),
            "sum_us": float(sum(us)),
            "max_us": max(us) + 0.5,
            "over": 0,
            "b": [[x, 1] for x in us],
        }

    def heard(self, ns, cmd, start, end):
        """whom a node of the cuts' check hears, ten times a second"""
        me, ips = int(cmd[3]), cmd[4].split(",")
        out = {x: [] for x in range(len(ips)) if x != me}
        for n in range(round(10 * (end - start))):
            cut = [who for t, who in self.cuts if t <= start + n / 10][-1]
            for x, at in out.items():
                if (f"n{x}", ips[me]) not in cut:
                    at.append(n / 10)
        return json.dumps(out) + "\n", 0

    def script(self, ns, text):
        """a line of the shell or of Python as the isolation's and the storage's checks write them"""
        shmem = sum(b for p, b in self.stored.items() if f"/{ns}/" in p)
        if "/proc/self/cgroup" in text:
            return f"0::/nodes/{ns}\n1\nCpus_allowed_list:\t{self.cg(ns, 'cpuset.cpus').strip()}\n", 0
        if "oom_score_adj" in text:
            return f"1000\n{self.k.storage_size}\noldnet-storage\n", 0
        if m := re.search(r"bytearray\((\d+)(?: << (\d+))?\)", text):  # within the cgroup's memory, or killed
            if int(m[1]) << int(m[2] or 0) <= int(self.cg(ns, "memory.max")) - shmem:
                return "allocated\n", 0
            self.cg(ns, "memory.events", "oom_kill 1\n")
            return "", 137
        if m := re.search(r"dd if=/dev/zero of=(\S+) bs=1M count=(\d+)", text):
            room = self.k.storage_size - shmem
            self.stored[m[1]] = min(int(m[2]) * MIB, room)
            self.cg(ns, "memory.stat", f"shmem {shmem + self.stored[m[1]]}\n")
            return ("1\n" if "No space" in text else ""), 0
        if m := re.fullmatch(r"wc -c < (\S+)", text):
            return f"{self.stored[m[1]]}\n", 0
        if text.startswith("du -sb"):
            return f"{shmem}\n", 0
        raise AssertionError(f"a script the made-up nodes do not know: {text}")


class Kernel:
    """the kernel and the host as the emulator sees them: files under a directory of its own, the commands answered
    and recorded"""

    def __init__(self, tmp, host):
        self.tmp = Path(tmp)
        self.roots = {
            CG: self.tmp / "cg",
            RESCTRL: self.tmp / "resctrl",
            CPU_SYS: self.tmp / "cpu",
            ROOT / "runs" / "emulator-up": self.tmp / "state",
            ROOT / "build": self.tmp / "build",
            STORAGES: self.tmp / "storages",
            Path("/run/netns"): self.tmp / "netns",
        }
        cpus, mem = HOSTS[host]
        for c in range(64):
            d = self.roots[CPU_SYS] / f"cpu{c}"
            (d / "topology").mkdir(parents=True)
            (d / "cache" / "index3").mkdir(parents=True)
            (d / "topology" / "core_id").write_text(f"{c % 32}\n")
            (d / "topology" / "thread_siblings_list").write_text(f"{c % 32},{c % 32 + 32}\n")
            (d / "cache" / "index3" / "id").write_text(f"{c % 32 // 8}\n")
        cg = self.roots[CG]
        (cg / "nodes").mkdir(parents=True)
        (cg / "cpuset.cpus.effective").write_text(cpus + "\n")
        (cg / "memory.max").write_text(f"{mem if mem else 'max'}\n")
        (cg / "memory.stat").write_text(f"kernel {512 * MIB}\n")
        (cg / "nodes" / "cgroup.subtree_control").write_text("cpu cpuset memory pids\n")
        self.roots[RESCTRL].mkdir()
        for exe in PROGRAMS:
            p = self.roots[ROOT / "build"] / exe
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("")
        (self.roots[ROOT / "build"] / "device-info").symlink_to(ROOT / "build" / "device-info")
        (self.roots[ROOT / "runs" / "emulator-up"]).mkdir()
        self.lock = threading.Lock()
        self.sys, self.calls, self.batches = [], [], {}
        self.ns, self.devs, self.mounts = set(), {}, {}  # the mounts: by target, their source
        self.fail_netns, self.pid = None, 1000
        self.clock, self.nodes = Clock(), Nodes(self)
        self.proc = {
            "/proc/stat": self.proc_stat,
            "/proc/meminfo": lambda: f"MemAvailable: {400 << 20} kB\n",
            "/proc/self/mounts": lambda: "".join(
                f"{source} {target} tmpfs rw 0 0\n" for target, source in self.mounts.items()
            ),
        }
        self.storage_size = self.slice_us = 0  # what the last mount and the last launch were given

    # paths
    def remap(self, p):
        s = str(p)
        for k, v in self.roots.items():
            if s == str(k) or s.startswith(str(k) + "/"):
                return Path(str(v) + s[len(str(k)) :]), k
        return None, None

    def unmap(self, p):
        s = str(p)
        for k, v in self.roots.items():
            if s == str(v) or s.startswith(str(v) + "/"):
                return Path(str(k) + s[len(str(v)) :])
        return Path(p)

    def note(self, what, p, text=None):
        if any(str(p).startswith(str(k)) for k in KERNEL):
            with self.lock:
                self.sys.append(f"{what} {p}" + (f" {text!r}" if text is not None else ""))

    def proc_stat(self):
        """/proc/stat: every CPU busy a share of the time, by its number"""
        out = []
        for c in range(64):
            ticks = round(self.clock.now * 100)
            busy = ticks * (c % 10) // 50
            out.append(f"cpu{c} {busy} 0 0 {ticks - busy} 0 0 0 0 0 0\n")
        return "".join(out)

    # commands
    def run(self, cmd, input=None, stdout=None, **kw):
        cmd, inside = [str(x) for x in cmd], None
        if cmd[0] == "nsenter":
            inside, cmd = cmd[1].removeprefix("--net=/run/netns/"), cmd[2:]
        if Path(cmd[0]).name == "device-info":
            with mock.patch.object(subprocess, "Popen", REAL_POPEN):
                return REAL_RUN(cmd, input=input, stdout=stdout, **kw)
        if Path(cmd[0]).name == "launch":
            return subprocess.CompletedProcess(cmd, self.popen(cmd, stdout=stdout).wait())
        out = ""
        with self.lock:
            if cmd[:3] == ["ip", "-j", "netns"]:
                out = json.dumps([{"name": n} for n in sorted(self.ns)])
            elif "-batch" in cmd:
                tool, ns = cmd[0], inside
                self.batches.setdefault((tool, ns or "(host)"), []).append(
                    (" ".join(cmd) + "\n" if "-force" in cmd else "") + input
                )
                if ns is None or "-force" in cmd:
                    self.host_batch(input, ns)
                elif ns == "wan" and tool == "ip":
                    for line in input.splitlines():
                        self.nodes.router(line)
                if self.fail_netns and ns == self.fail_netns and tool == "ip":
                    return subprocess.CompletedProcess(cmd, 1, "", f"RTNETLINK answers: made to fail in {ns}")
            elif cmd[:2] == ["ip", "-j"] and "link" in cmd and inside:
                out = json.dumps([{"ifname": d, "operstate": "UP"} for d in sorted(self.devs.get(inside, ()))])
            elif cmd[:3] == ["ip", "netns", "exec"] and cmd[4] == "cat":
                self.calls.append(" ".join(cmd))
                out = "0\n" if cmd[5].endswith("/rp_filter") else "1\n"  # as netns.ROUTER_SYSCTL sets them
            elif cmd[0] == "umount":
                self.calls.append(" ".join(cmd))
                self.mounts.pop(cmd[-1], None)
            elif cmd[:3] == ["ip", "netns", "exec"] or cmd[0] == "mount":
                self.calls.append(" ".join(cmd))
                if cmd[0] == "mount" and "resctrl" in cmd:
                    (self.roots[RESCTRL] / "info").mkdir(exist_ok=True)
                if cmd[0] == "mount" and "tmpfs" in cmd:
                    self.mounts[cmd[-1]] = cmd[-2]
                    if size := re.search(r"size=(\d+)", cmd[4]):
                        self.storage_size = int(size[1])
            elif cmd[0] == "git":
                out = "abcdef0\n"
            elif cmd == [sys.executable, "-m", "emulator", "verify"]:
                self.calls.append(" ".join(cmd))
                out = "PASS\n"
            else:
                raise AssertionError(f"a command the recorder does not know: {cmd}")
        return subprocess.CompletedProcess(cmd, 0, out, "")

    def host_batch(self, text, ns):
        for line in text.splitlines():
            f = line.split()
            if f[:2] == ["netns", "add"]:
                self.ns.add(f[2])
                self.devs.setdefault(f[2], {"lo"})
            elif f[:2] == ["netns", "del"]:
                self.ns.discard(f[2])
                self.devs.pop(f[2], None)
            elif f[:2] == ["link", "add"]:
                self.devs.setdefault(f[5], {"lo"}).add(f[3])
                self.devs.setdefault(f[14], {"lo"}).add(f[12])
            elif f[:2] == ["link", "del"] and ns:
                self.devs[ns].discard(f[3])

    def popen(self, cmd, stdout=None, **kw):
        cmd = [str(x) for x in cmd]
        with self.lock:
            self.pid += 1
            self.calls.append("popen " + " ".join(cmd))
            if "emulator.guard.watchdog" in cmd:  # the guard: ready at once, and gone when its stdin is closed
                stdin, ended = mock.Mock(closed=False), threading.Event()
                stdin.close = lambda: (setattr(stdin, "closed", True), ended.set())
                return mock.Mock(
                    pid=self.pid,
                    stdout=io.BytesIO(b"ready\n"),
                    stdin=stdin,
                    wait=lambda timeout=None: ended.wait(timeout) and 0,
                )
            if "-c" in cmd:
                procs = self.roots[CG] / Path(cmd[cmd.index("-c") + 1]).relative_to(CG) / "cgroup.procs"
                procs.write_text(procs.read_text() + f"{self.pid}\n")
            if cmd[1] == "-n":  # a program in a node; else a burner, which runs until it is killed
                options, program = cmd[: cmd.index("--")], cmd[cmd.index("--") + 1 :]
                self.slice_us = int(options[options.index("-s") + 1]) if "-s" in options else 0
                return Program(self, self.pid, cmd[2], program, stdout.name)
        return mock.Mock(pid=self.pid, poll=lambda: None, wait=lambda timeout=None: -9)

    def leave(self, ns, pid):
        """process pid of node ns has ended"""
        procs = self.roots[CG] / "nodes" / ns / "cgroup.procs"
        if procs.exists():
            procs.write_text("".join(x + "\n" for x in procs.read_text().split() if x != str(pid)))

    @contextlib.contextmanager
    def patched(self):
        k = self
        orig = {
            n: getattr(pathlib.Path, n)
            for n in (
                "read_text",
                "write_text",
                "mkdir",
                "rmdir",
                "iterdir",
                "exists",
                "is_dir",
                "stat",
                "unlink",
                "open",
                "resolve",
            )
        }

        def wrap(name):
            def f(self, *a, **kw):
                if name == "read_text" and str(self) in k.proc:
                    return k.proc[str(self)]()
                to, _ = k.remap(self)
                if to is None:
                    return orig[name](self, *a, **kw)
                if name == "write_text":
                    k.note("write", self, a[0])
                    if self.name == "cgroup.kill":
                        (to.parent / "cgroup.procs").write_text("")
                        return len(a[0])
                elif name == "mkdir":
                    k.note("mkdir", self)
                    r = orig[name](to, *a, **kw)
                    if str(self).startswith(str(CG) + "/"):
                        (to / "cgroup.procs").write_text("")
                        (to / "memory.events").write_text("oom_kill 0\n")
                        (to / "memory.stat").write_text("shmem 0\n")
                    return r
                elif name == "rmdir":
                    k.note("rmdir", self)
                    if any(str(self).startswith(str(r) + "/") for r in KERNEL):
                        return shutil.rmtree(to)
                elif name == "iterdir":
                    return (k.unmap(c) for c in orig[name](to))
                elif name == "resolve":
                    return self
                return orig[name](to, *a, **kw)

            return f

        with contextlib.ExitStack() as st:
            for n in orig:
                st.enter_context(mock.patch.object(pathlib.Path, n, wrap(n)))
            st.enter_context(mock.patch.object(subprocess, "run", self.run))
            st.enter_context(mock.patch.object(subprocess, "Popen", self.popen))
            st.enter_context(mock.patch.object(os, "geteuid", lambda: 0))
            st.enter_context(mock.patch.object(os, "chown", lambda *a, **kw: None))
            yield

    def text(self, s):
        """s with the made-up directories named as the paths they stand for, and the times taken out"""
        for k, v in self.roots.items():
            s = s.replace(str(v), str(k))
        s = s.replace(sys.executable, "<python>").replace(str(self.tmp), "<tmp>").replace(str(ROOT), "<root>")
        s = re.sub(r"\b\d{12,}\b", "<ns>", s)
        return re.sub(r"\d+\.\d\d s", "T s", s)
