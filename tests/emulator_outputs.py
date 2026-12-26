"""tests/emulator_outputs.py <out dir>: the emulator's standard outputs, which a change that keeps its behaviour must
leave as they are, byte for byte (tests/check.sh's emu step compares them with a base): what it lays out for the
configs the code makes, on two made-up hosts; what it does to the kernel bringing some of them up and down (every ip
and tc batch, every write under /sys, the other commands, the burners' command lines, the state files) and taking a
bring-up that fails back down; each node's launch command line; the configs' TOML; a cut's lines; what its command
line prints; experiments.run's placement and plan files; the noise lines.

Needs no root and touches nothing of the system: the kernel is a recorder at the boundary of processes and files
(subprocess, and pathlib's paths under /sys/fs/cgroup, /sys/fs/resctrl, /sys/devices/system/cpu, runs/emulator-up,
build/ and the nodes' storages' directory, which go to a directory of its own). Nothing in the emulator's code is
there for it. The emulator's names it calls are in one place below (EMULATOR), so that the same program runs on the
code before a rewrite and after it.
"""
import contextlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


# ---- the emulator's names this program calls

def EMULATOR():
    from emulator import __main__ as cli_main
    from emulator import config, launch, lifecycle, network, noise, record, signals
    from emulator.host import parse_list
    from emulator.validate import scale
    return {
        "wan32": config.wan32,
        "nodes_config": config.nodes_config,
        "dilation": config.DILATION,
        "pi5": lambda memory: {**config.PROFILES["pi5"], "cpu": 1, "memory": memory},
        "scale_config": scale.config,
        "to_toml": config.to_toml,
        "layout": lambda cfg: lifecycle.layout(cfg, cfg.get("name")),     # config -> cluster, on this host's facts
        "refused": lifecycle.RefusedError,
        "up": lambda out, cfg, say: lifecycle.emulated(record.ExperimentRecord(out), cfg, log=say),
        "argv": launch.argv,
        "cut_lines": network.cut_lines,
        "main": cli_main.main,
        "select": cli_main.select,
        "noise_lines": noise.noise_lines,
        "held": signals.held,
        "parse_list": parse_list,
    }


# ---- the made-up hosts: 64 threads, cpu c and c + 32 on core c % 32, 8 cores a CCD

HOSTS = {"ccd0": ("0-7,32-39", 128 << 30), "all": ("0-63", None)}
CG, RESCTRL, CPU_SYS = Path("/sys/fs/cgroup"), Path("/sys/fs/resctrl"), Path("/sys/devices/system/cpu")
KERNEL = (CG, RESCTRL)
STORAGES = Path("/run/oldnet-storages")      # where the made-up runs' nodes' storages are mounted
REAL_RUN, REAL_POPEN = subprocess.run, subprocess.Popen     # model-info --device (the device's and the network's
                                                            # numbers) runs as it is


class Kernel:
    """the kernel and the host as the emulator sees them: files under a directory of its own, the commands answered
    and recorded"""

    def __init__(self, tmp, host):
        self.tmp = Path(tmp)
        self.roots = {CG: self.tmp / "cg", RESCTRL: self.tmp / "resctrl", CPU_SYS: self.tmp / "cpu",
                      ROOT / "runs" / "emulator-up": self.tmp / "state", ROOT / "build": self.tmp / "build",
                      STORAGES: self.tmp / "storages"}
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
        (cg / "nodes" / "cgroup.subtree_control").write_text("cpu cpuset memory pids\n")
        self.roots[RESCTRL].mkdir()
        for exe in ("launch", "burn"):
            (self.roots[ROOT / "build"]).mkdir(exist_ok=True)
            (self.roots[ROOT / "build"] / exe).write_text("")
        (self.roots[ROOT / "build"] / "model-info").symlink_to(ROOT / "build" / "model-info")
        (self.roots[ROOT / "runs" / "emulator-up"]).mkdir()
        self.lock = threading.Lock()
        self.sys, self.calls, self.batches = [], [], {}
        self.ns, self.devs, self.mounts = set(), {}, set()
        self.fail_ns, self.pid = None, 1000

    # paths
    def remap(self, p):
        s = str(p)
        for k, v in self.roots.items():
            if s == str(k) or s.startswith(str(k) + "/"):
                return Path(str(v) + s[len(str(k)):]), k
        return None, None

    def unmap(self, p):
        s = str(p)
        for k, v in self.roots.items():
            if s == str(v) or s.startswith(str(v) + "/"):
                return Path(str(k) + s[len(str(v)):])
        return Path(p)

    def note(self, what, p, text=None):
        if any(str(p).startswith(str(k)) for k in KERNEL):
            with self.lock:
                self.sys.append(f"{what} {p}" + (f" {text!r}" if text is not None else ""))

    # commands
    def run(self, cmd, input=None, **kw):
        cmd = [str(x) for x in cmd]
        if Path(cmd[0]).name == "model-info":
            with mock.patch.object(subprocess, "Popen", REAL_POPEN):
                return REAL_RUN(cmd, input=input, **kw)
        out = ""
        with self.lock:
            if cmd[:3] == ["ip", "-j", "netns"]:
                out = json.dumps([{"name": n} for n in sorted(self.ns)])
            elif "-batch" in cmd:
                tool, ns = cmd[0], cmd[2] if cmd[1] == "-n" else None
                self.batches.setdefault((tool, ns or "(host)"), []).append(
                    (" ".join(cmd) + "\n" if "-force" in cmd else "") + input)
                if ns is None or "-force" in cmd:
                    self.host_batch(input, ns)
                if self.fail_ns and ns == self.fail_ns and tool == "ip":
                    return subprocess.CompletedProcess(cmd, 1, "", f"RTNETLINK answers: made to fail in {ns}")
            elif cmd[0] == "ip" and cmd[1] == "-n" and "-j" in cmd and "link" in cmd:
                out = json.dumps([{"ifname": d, "operstate": "UP"} for d in sorted(self.devs.get(cmd[2], ()))])
            elif cmd[:3] == ["ip", "netns", "exec"] and cmd[4] == "cat":
                self.calls.append(" ".join(cmd))
                out = "0\n" if cmd[5].endswith("/rp_filter") else "1\n"     # as netns.ROUTER_SYSCTL sets them
            elif cmd[0] == "findmnt":
                out = "".join(t + "\n" for t in sorted(self.mounts))
            elif cmd[0] == "umount":
                self.calls.append(" ".join(cmd))
                self.mounts.discard(cmd[-1])
            elif cmd[:3] == ["ip", "netns", "exec"] or cmd[0] == "mount":
                self.calls.append(" ".join(cmd))
                if cmd[0] == "mount" and "resctrl" in cmd:
                    (self.roots[RESCTRL] / "info").mkdir(exist_ok=True)
                if cmd[0] == "mount" and "tmpfs" in cmd:
                    self.mounts.add(cmd[-1])
            elif cmd[0] == "git":
                out = "abcdef0\n"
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

    def popen(self, cmd, **kw):
        cmd = [str(x) for x in cmd]
        with self.lock:
            self.pid += 1
            self.calls.append("popen " + " ".join(cmd))
            if "emulator.watch" in cmd:     # the watchdog: ready at once, and gone when its stdin is closed
                return mock.Mock(pid=self.pid, stdout=io.BytesIO(b"ready\n"), stdin=mock.Mock(),
                                 wait=lambda timeout=None: 0)
            if "-c" in cmd:
                procs = self.roots[CG] / Path(cmd[cmd.index("-c") + 1]).relative_to(CG) / "cgroup.procs"
                procs.write_text(procs.read_text() + f"{self.pid}\n")
        return mock.Mock(pid=self.pid, poll=lambda: None, wait=lambda timeout=None: -9)

    @contextlib.contextmanager
    def patched(self):
        k = self
        orig = {n: getattr(pathlib.Path, n) for n in ("read_text", "write_text", "mkdir", "rmdir", "iterdir",
                                                         "exists", "is_dir", "stat", "unlink", "open", "resolve")}

        def wrap(name):
            def f(self, *a, **kw):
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
        return re.sub(r"\d+\.\d\d s", "T s", s)


# ---- the configs the code makes

def configs(E):
    nc = E["nodes_config"]
    out = {"wan32": E["wan32"](), "wan32-d1": E["wan32"](1), "wan32-d2": E["wan32"](2)}
    for mode in ("pin", "quota"):
        for k in (1, 2, 4, 8):
            out[f"cpu-{mode}-{k}"] = nc(f"cpu-{mode}-{k}", 4 * k, {"cpu": 1 / k, "memory": "512M"}, "0-3", mode=mode)
    for placement, count in (("spread", 8), ("ccd", 8), ("ccd", 16)):
        out[f"place-{'pack' if placement == 'ccd' else placement}-{count}"] = nc(
            f"place-{placement}-{count}", count, {"cpu": 1, "memory": "512M"}, "0-7,32-39", placement)
    for k in (1, 2, 4):
        for sl in ("0.3ms", "default", "4ms"):
            out[f"sched-{k}-{sl}"] = nc(f"sched-{k}-{sl.replace('.', 'p')}", 8 * k, {"cpu": 1 / k, "memory": "512M"},
                                        "0-7", slice=sl)
    for count, share in ((1, 1), (8, 1), (16, 1), (32, 0.5)):
        out[f"mem-{count}"] = nc(f"mem-{count}", count, {"cpu": share, "memory": "512M"}, "0-7,32-39", "spread")
    out["resctrl30"] = nc("resctrl30", 30, "pi5", dilation=E["dilation"], rdt=True)
    out["burst"] = nc("burst", 1, "pi5", dilation=E["dilation"], rdt=True)
    for n in (128, 256, 512):
        out[f"idle{n}"] = E["scale_config"](n, mock.Mock(cpus="0-7,32-39", memory="64M"))
    rpc = {"dilation": E["dilation"], "rdt": True}
    out["rpc8"] = nc("rpc8", 8, E["pi5"]("12800M"), **rpc)
    out["rpc8-nodelay"] = nc("rpc8-nodelay", 8, E["pi5"]("12800M"), network={"delay": "0ms", "jitter": "0ms"}, **rpc)
    out["rpc15"] = nc("rpc15", 15, E["pi5"]("7168M"), **rpc)
    out["rpc-single-pi"] = nc("rpc-single-pi", 1, E["pi5"]("40G"), **rpc)
    out["rpc-single"] = nc("rpc-single", 1, {"cpu": 16, "memory": "48G", "mem_bw": 55}, "0-7,32-39")
    out["quota-burnless"] = nc("quota", 16, {"cpu": "1/2", "memory": "200M"}, mode="quota", dilation=4)
    out["quota-burnless"]["cpu"]["period"] = "20ms"
    out["burn14"] = nc("burn14", 14, {"cpu": 1, "memory": "200M"}, "1-7,33-39", "spread", burn=True)
    out["lossy"] = nc("lossy", 4, {"cpu": 1, "memory": "200M"}, dilation=2,
                      network={"loss": "1%", "burst": 4, "up": "10mbit"})
    out["stored"] = nc("stored", 6, {"cpu": 1, "memory": "200M"}, "1-3,33-35", "spread", burn=True,
                       storage={"dir": str(STORAGES / "run"), "each": "8M"})
    return out


BAD = {
    "no-name": {"nodes": {"count": 1}},
    "bad-name": {"name": "Bad_Name", "nodes": {"count": 1}},
    "section": {"name": "x", "nodes": {"count": 1}, "racks": {}},
    "count": {"name": "x", "nodes": {"count": 0}},
    "profile": {"name": "x", "nodes": {"count": 1, "profile": "nope"}},
    "share": {"name": "x", "nodes": {"count": 1, "profile": "p"}, "profiles": {"p": {"cpu": 0.4, "memory": "1G"}}},
    "outside": {"name": "x", "nodes": {"count": 1, "cpus": "60-63"}},
    "too-many": {"name": "x", "nodes": {"count": 40, "profile": "q", "cpus": "0-7"},
                 "profiles": {"q": {"cpu": 0.25, "memory": "200M"}}},
    "memory": {"name": "x", "nodes": {"count": 2, "profile": "p"}, "profiles": {"p": {"cpu": 1, "memory": "100G"}}},
    "placement": {"name": "x", "nodes": {"count": 1, "placement": "row"}},
    "mode": {"name": "x", "nodes": {"count": 1}, "cpu": {"mode": "share"}},
    "slice": {"name": "x", "nodes": {"count": 1}, "cpu": {"slice": "1s"}},
    "impl": {"name": "x", "nodes": {"count": 1}, "network": {"impl": "tbf"}},
    "net-key": {"name": "x", "nodes": {"count": 1}, "network": {"latency": "1ms"}},
    "net-rate": {"name": "x", "nodes": {"count": 1}, "network": {"up": "fast"}},
    "net-loss": {"name": "x", "nodes": {"count": 1}, "network": {"loss": "100%"}},
    "net-burst": {"name": "x", "nodes": {"count": 1}, "network": {"burst": 0}},
    "emu-key": {"name": "x", "nodes": {"count": 1}, "emulation": {"warp": 1}},
    "dilation": {"name": "x", "nodes": {"count": 1}, "emulation": {"dilation": 0.5}},
    "rdt-quota": {"name": "x", "nodes": {"count": 1}, "cpu": {"mode": "quota"}, "emulation": {"rdt": True}},
    "burn-quota": {"name": "x", "nodes": {"count": 1}, "cpu": {"mode": "quota"}, "emulation": {"burn": True}},
    "l3": {"name": "x", "nodes": {"count": 1}, "emulation": {"l3_ways": 17}},
    "rdt-slots": {"name": "x", "nodes": {"count": 32, "profile": "q", "cpus": "0-7,32-39", "placement": "spread"},
                  "profiles": {"q": {"cpu": 0.25, "memory": "200M", "mem_bw": 0.5}}, "emulation": {"rdt": True}},
    "device": {"name": "x", "nodes": {"count": 1, "profile": "p"}, "profiles": {"p": {"cpu": 1, "device": "vax"}}},
}


def dump(x):
    return json.dumps(x, indent=1, sort_keys=True, default=str) + "\n"


def layouts(E, out):
    """every config on each host: its cluster (or why it is refused), each node's launch command line, its TOML"""
    cfgs = configs(E)
    for name, cfg in cfgs.items():
        (out / "toml").mkdir(parents=True, exist_ok=True)
        (out / "toml" / f"{name}.toml").write_text(E["to_toml"](cfg))
    for host in HOSTS:
        d = out / "layouts" / host
        d.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            k = Kernel(tmp, host)
            with k.patched():
                for name, cfg in {**cfgs, **{f"bad-{n}": c for n, c in BAD.items()}}.items():
                    try:
                        cluster = E["layout"](cfg)
                    except E["refused"] as e:
                        (d / f"{name}.refused").write_text(k.text(str(e)) + "\n")
                        continue
                    (d / f"{name}.json").write_text(dump(cluster))
                    (d / f"{name}.argv").write_text("".join(
                        k.text(" ".join(E["argv"](cluster, n, ["prog", "-x", 1]))) + "\n" for n in cluster["nodes"]))


def in_order(lines):
    """the lines of a bring-up in their order, and its teardown's sorted: it walks the cgroups in the order the
    kernel lists them, which is no order"""
    i = lines.index("== down") if "== down" in lines else len(lines)
    return "".join(x + "\n" for x in lines[:i + 1] + sorted(lines[i + 1:]))


def updown(E, out):
    """bring a few configs up and down on the ccd0 host: what was done to the kernel, in order where it is in order
    (each namespace's batches are run side by side: each apart), the state files; and a bring-up whose ip batch in
    n3 fails, taken down again"""
    cfgs = configs(E)
    for name, fail in (("wan32", None), ("resctrl30", None), ("cpu-quota-2", None), ("burn14", None),
                       ("lossy", None), ("stored", None), ("wan32", "n3")):
        d = out / "updown" / (name + (f"-fails-in-{fail}" if fail else ""))
        d.mkdir(parents=True)
        with tempfile.TemporaryDirectory() as tmp:
            k = Kernel(tmp, "ccd0")
            k.fail_ns = fail
            said = []
            rec = Path(tmp) / "record"
            rec.mkdir()
            states = {}
            with k.patched():
                try:
                    with E["up"](rec, cfgs[name], said.append):
                        for f in ("state.json", "hosts.tsv"):
                            states[f] = next(k.roots[ROOT / "runs" / "emulator-up"].rglob(f)).read_text()
                        states["active.json"] = (k.roots[ROOT / "runs" / "emulator-up"] / "active.json").read_text()
                        states["record"] = "".join(f"{p.name}\n{p.read_text()}" for p in sorted(rec.iterdir()))
                        k.sys.append("== down")
                        k.calls.append("== down")
                except RuntimeError as e:
                    said.append(f"raised {type(e).__name__}: {e}")
            for (tool, ns), texts in sorted(k.batches.items()):
                if fail and ns != "(host)":     # which namespaces' batches ran before the failing one is the pool's
                    continue
                (d / f"{ns}.{tool}").write_text(k.text("".join(t + "--\n" for t in texts)))
            (d / "sys.txt").write_text(k.text(in_order(k.sys)))
            (d / "calls.txt").write_text(k.text(in_order(k.calls)))
            (d / "said.txt").write_text(k.text("".join(x + "\n" for x in said)))
            left = sorted(str(k.unmap(p)) for r in KERNEL for p in k.roots[r].rglob("*") if p.is_dir())
            state = sorted(p.name for p in k.roots[ROOT / "runs" / "emulator-up"].rglob("*"))
            (d / "left.txt").write_text(k.text("".join(x + "\n" for x in left)) +
                                       f"namespaces {sorted(k.ns)}\nstate {state}\n")
            for f, text in states.items():
                if f.endswith(".json"):
                    st = json.loads(text)
                    for key in ("started", "timing_s"):
                        st.pop(key, None)
                    text = dump(st)
                (d / f).write_text(k.text(text))


def cuts(E, out):
    """the lines that begin and end a cut, in the router's namespace: two sides, one way, and two cuts at once"""
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "ccd0")
        with k.patched():
            cluster = E["layout"](configs(E)["wan32"])
    text = []
    for no, a, b, oneway in ((0, [0, 1], [2, 3], False), (1, [5], [6, 7, 8], True),
                             (2, [0], list(range(1, 32)), False)):
        begin, end = E["cut_lines"](cluster, no, a, b, oneway)
        text += [f"== cut {no}: {a} {'to' if oneway else 'from'} {b}", *begin, "-- ends", *end]
    (out / "cuts.txt").write_text("\n".join(text) + "\n")


def command_line(E, out):
    """what `check` prints for configs, `status` for a cluster up and for none, and the nodes `exec` picks"""
    d = out / "cli"
    d.mkdir()
    cfgs = configs(E)
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "ccd0")
        files = {}
        for name in ("resctrl30", "burn14", "lossy"):
            files[name] = Path(tmp) / f"{name}.toml"
            files[name].write_text(E["to_toml"](cfgs[name]))
        runs = [("check", []), ("check-graph", ["--graph"])] + [(f"check-{n}", [str(p)]) for n, p in files.items()]
        with k.patched():
            for tag, args in runs + [("status-none", None)]:
                buf = io.StringIO()
                argv = ["emulator", "status"] if args is None else ["emulator", "check", *args]
                with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                    try:
                        E["main"]()
                    except SystemExit as e:
                        buf.write(f"exit {e.code}\n")
                (d / f"{tag}.txt").write_text(k.text(buf.getvalue()))
            cluster = E["layout"](cfgs["burn14"])
            state = {"config": "x.toml", "run_dir": "runs/emulator-up/burn14", "started": "2026-12-21 00:00:00",
                     "cluster": cluster}
            (k.roots[ROOT / "runs" / "emulator-up"] / "active.json").write_text(json.dumps(state))
            k.ns = {n["ns"] for n in cluster["nodes"][:-2]} | {"wan"}
            for c in cluster["burn"][:-1]:
                (k.roots[CG] / "nodes" / f"burn{c}").mkdir()
                (k.roots[CG] / "nodes" / f"burn{c}" / "cgroup.procs").write_text("" if c == 1 else "77\n")
            buf = io.StringIO()
            with mock.patch.object(sys, "argv", ["emulator", "status"]), contextlib.redirect_stdout(buf):
                E["main"]()
            (d / "status-up.txt").write_text(k.text(buf.getvalue()))
            lines = []
            for target in ("all", "3", "n3", "0-7", "12-13", "x", "99"):
                try:
                    lines.append(f"{target}: {[n['ns'] for n in E['select'](cluster['nodes'], target)]}")
                except SystemExit as e:
                    lines.append(f"{target}: exit {e.code}")
            (d / "select.txt").write_text("\n".join(lines) + "\n")


def experiments_run(E, out):
    """experiments.run's emulated nodes, where its processes go and the plan it writes, for a few runs"""
    from emulator.host import ccd_and_core_of
    from experiments.run import cli
    from experiments.run.procs import emulation_config
    d = out / "run"
    d.mkdir()
    runs = {
        "spread": ["--emulate", "duo256m", "--stages", "2", "--P", "2", "--replication", "2", "--cpus", "1-7"],
        "interleave241": ["--emulate", "duo256m", "--stages", "14", "--P", "16", "--nodes", "240", "--cpus", "1-7"],
        "interleave1124": ["--emulate", "duo256m", "--stages", "20", "--P", "16", "--nodes", "1120", "--cpus",
                           "1-7,9-23,33-39"],
        "lossy": ["--emulate", "duo256m", "--stages", "4", "--P", "2", "--replication", "2", "--loss", "1%",
                  "--burst", "4", "--dilation", "2", "--cpus", "1-7"],
        "no-core": ["--emulate", "duo256m", "--stages", "14", "--P", "16", "--nodes", "240", "--no-core"],
        "node-mem": ["--emulate", "duo256m", "--stages", "14", "--P", "16", "--nodes", "240", "--node-mem", "180"],
        "host": ["--emulate", "host", "--stages", "4", "--P", "2", "--replication", "2"],
        "local": ["--stages", "2", "--P", "2", "--replication", "2"],
    }
    with tempfile.TemporaryDirectory() as tmp:
        k = Kernel(tmp, "all")
        with k.patched():
            for name, args in runs.items():
                a = cli.options(args, checking=False)
                if a.emulate and a.cpus:
                    cfg, most, ends = emulation_config(a, ccd_and_core_of(E["parse_list"](a.cpus)))
                    (d / f"{name}.toml").write_text(E["to_toml"](cfg))
                    cluster = E["layout"](cfg)
                    (d / f"{name}.json").write_text(dump(cluster))
                    text = [f"most on a thread {most}"]
                    text += [f"process {p} node {p} thread {x['cpus']}" for p, x in enumerate(cluster["nodes"][:a.N])]
                    text += [f"probe end {k} node {p} thread {cluster['nodes'][p]['cpus']}" for k, p in enumerate(ends)]
                    (d / f"{name}.placed").write_text("\n".join(text) + "\n")
                place_ = mock.Mock(pad=cli.cpu_lines(a.device) if a.emulate else [],
                                   ip=lambda i: f"10.1.{i // 128}.{2 * (i % 128) + 1}")
                pd = Path(tmp) / name
                pd.mkdir()
                plan = cli.write_plan(a, pd, place_, 0)
                (d / f"{name}.plan").write_text(k.text((pd / plan.name).read_text()))


def noise(E, out):
    rec = [{"tag": "a", "other_cpu": 0.02, "threads": [
               {"cpu": 1, "busy": 0.9, "nodes": 0.8, "burn": 0.05, "others": 0.05, "sibling": 33,
                "sibling_nodes": False, "sibling_busy": 0.3},
               {"cpu": 2, "busy": 0.5, "nodes": 0.45, "burn": 0.0, "others": 0.05, "sibling": 34,
                "sibling_nodes": True, "sibling_busy": 0.9}]},
           {"tag": "b", "other_cpu": 0.2, "threads": []}]
    (out / "noise.txt").write_text("\n".join(E["noise_lines"](rec)) + "\n")


def main():
    if len(sys.argv) != 2:
        sys.exit("usage: tests/emulator_outputs.py <out dir>")
    out = Path(sys.argv[1])
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    E = EMULATOR()
    for step in (layouts, updown, cuts, command_line, experiments_run, noise):
        step(E, out)
    print(f"{sum(1 for p in out.rglob('*') if p.is_file())} files in {out}")


if __name__ == "__main__":
    main()
