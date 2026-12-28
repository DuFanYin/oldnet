"""A run's processes: where they run (LocalLauncher, EmulatedLauncher, launcher_of() bringing the emulator up),
starting, signalling and stopping them (Run), the run itself (run()), and the run's own CPUs (pin_runner()). What the
run does to its processes it says as events, in the form the processes write theirs (common.line)."""
import fcntl
import json
import math
import os
import selectors
import signal
import socket
import struct
import subprocess
import threading
import time
from contextlib import contextmanager, nullcontext

from common import line
from common.record import new_run_dir
from common.signals import deferred_signals
from emulator.host import CG, fmt_list, keyed, parse_list, proc_stat, sibling
from emulator.noise import SIBLING_BUSY, HostNoise, busy_shares
from experiments import no_core
from experiments.run import BASE_PORT, MIB, REQUESTER_PORT_OFFSET, RUNS, faults
from experiments.run.measure import MemoryWatch, counts_of, counts_time, release_timeout_s
from experiments.run.placement import calibration_core, place, runner_cpus

_affinity = None        # the CPUs this process had before pin_runner(): what its children get back


def child_setup():
    """in a process the run starts, before it execs: no core files (a crash must not leave a 20 GB one), and the
    CPUs the run had before pin_runner(), so that a node's own cgroup alone decides where it runs"""
    no_core()
    if _affinity:
        os.sched_setaffinity(0, _affinity)


def pin_runner(node_cpus):
    """This process (its threads to come; its children get their CPUs back, child_setup()) on the container's
    CPUs off the nodes' cores (placement.runner_cpus()), so that its polling, MemoryWatch and the waits do not
    run on the nodes' threads or beside them, nor count as other users there. The line that says where."""
    global _affinity
    from emulator.host import ccd_and_core_of
    allowed = sorted(os.sched_getaffinity(0))
    try:
        core_of = ccd_and_core_of(sorted(set(allowed) | set(node_cpus)))
    except OSError as e:
        return f"  the run itself: not pinned (the CPUs' topology: {e})"
    mine = runner_cpus(allowed, node_cpus, core_of)
    if not mine:
        return (f"  the run itself: not pinned (every CPU of its {fmt_list(allowed)} is on a core of the nodes' "
                f"threads)")
    _affinity = set(allowed)
    os.sched_setaffinity(0, mine)
    return f"  the run itself (polling, MemoryWatch) on CPUs {fmt_list(mine)}: the container's, off the nodes' cores"


def calibrate(a, d, rec, plan, tries=30):
    """The products' costs (MatmulCosts) and the other ops' (OpCosts) for the plan (its lines
    but the nodes' places and the device's CPU at the run's clock, cli.plan_lines: what calibrate takes of it is the
    same): measured once for the run, for every node alike, before any starts and before the emulator's burners do
    (calibrate: every kind of weights the layout's shards hold; the other ops on the steps of a shard of each stage),
    on one of the nodes' cores whose two threads were idle the second before (calibration_core(): neither over
    noise.SIBLING_BUSY) and stayed so meanwhile; else it waits a second and looks again, and after tries it
    refuses the run. The frequency its core ran at meanwhile, GHz (measured with them: calibrate), and the plan's lines:
    products, product, ops, op, and calibrated, which says where and at what frequency they were made."""
    cmd = [str(a.bin / "calibrate"), "--plan", str(d / "calibrate-plan.txt")]
    (d / "calibrate-plan.txt").write_text("\n".join(plan) + "\n")
    try:
        cpus = parse_list(a.cpus)
        sib = {c: sibling(c) for c in cpus}
        seen = ""
        for _ in range(tries):
            t0 = proc_stat()
            time.sleep(1)
            t1 = proc_stat()
            before = busy_shares(t0, t1)
            c = calibration_core(cpus, before, sib, SIBLING_BUSY)
            if c is None:
                quietest = sorted(cpus, key=lambda x: max(before.get(x, 0), before.get(sib[x], 0)))[:3]
                seen = (f"no core of the nodes' {fmt_list(cpus)} with both threads under {SIBLING_BUSY:.0%} busy (the "
                        f"quietest: " + ", ".join(f"{x} {before.get(x, 0):.0%} and {sib[x]} {before.get(sib[x], 0):.0%}"
                                                 for x in quietest) + ")")
                continue

            def on_c(c=c):
                no_core()
                os.sched_setaffinity(0, {c})

            t0 = proc_stat()
            p = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=on_c)
            t1 = proc_stat()
            if p.returncode != 0:
                raise SystemExit(f"experiments.run: the device's costs: {' '.join(cmd)}: exit {p.returncode}\n"
                                 f"{p.stderr}")
            during = busy_shares(t0, t1).get(sib[c], 0) if sib[c] is not None else 0
            if during > SIBLING_BUSY:
                seen = f"CPU {c}'s other thread CPU {sib[c]} {during:.0%} busy while they were measured"
                continue
            ghz, table = core_ghz_of(p.stdout)
            made = (f"calibrated on CPU {c} (its core's other thread CPU {sib[c]}: {before.get(sib[c], 0):.0%} busy "
                    f"the second before, {during:.0%} meanwhile), at {ghz:.2f} GHz")
            for line in p.stderr.splitlines():
                if line.startswith(("products of", "ops of")):      # what calibrate measured, of each table
                    rec.log(f"  the device's costs, for every node: {made}; {line[:200]}...")
            return ghz, [*table, made]
        raise SystemExit(f"experiments.run: the device's costs not measured in {tries} tries: {seen}")
    finally:
        (d / "calibrate-plan.txt").unlink()


def core_ghz_of(said):
    """(the frequency, GHz; the plan's lines) of what calibrate said on stdout: the frequency is its last line"""
    *table, last = [line for line in said.splitlines() if line.strip()]
    key, ghz = last.split()
    if key != "clock":
        raise ValueError(f"calibrate's last line is not its clock: {last}")
    return float(ghz), table


class LogWriter:
    """The processes' logs, as a device's system logger takes them: a process's stdout and stderr are a pipe, and
    this thread (in the run's process: off the nodes' cgroups and cores) appends what comes of it to its log file.
    A process writing to the file itself waits for that file system, and a commit there (a log's
    fdatasync starts one) holds every write to it while it lasts, seconds on a slow or full disk: a node's loop
    held by a line it logs. A line is one write, whole in the pipe; a process killed still has its lines
    written, from the pipe."""

    def __init__(self):
        self.sel = selectors.DefaultSelector()
        self.wake_r, self.wake_w = os.pipe()
        self.sel.register(self.wake_r, selectors.EVENT_READ)
        self.lock = threading.Lock()
        self.adds = []          # (the pipe's read end, the log file's) to take
        self.open = 0           # pipes not yet at their end
        self.ended = threading.Condition(self.lock)
        self.thread = threading.Thread(target=self.loop, name="logs", daemon=True)
        self.thread.start()

    def popen(self, argv, path, mode, **kw):
        """argv started, its stdout and stderr a pipe to the log at path (mode "a" or "w")"""
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | (os.O_APPEND if mode == "a" else os.O_TRUNC), 0o644)
        try:
            p = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
        except BaseException:
            os.close(fd)
            raise
        r = p.stdout.fileno()
        os.set_blocking(r, False)
        with self.lock:
            self.adds.append((os.dup(r), fd))
            self.open += 1
        p.stdout.close()
        os.write(self.wake_w, b"x")
        return p

    def loop(self):
        while True:
            for key, _ in self.sel.select():
                if key.fd == self.wake_r:
                    os.read(self.wake_r, 4096)
                    with self.lock:
                        adds, self.adds = self.adds, []
                    for r, fd in adds:
                        self.sel.register(r, selectors.EVENT_READ, fd)
                    continue
                try:
                    data = os.read(key.fd, 1 << 16)
                except BlockingIOError:
                    continue
                if data:
                    while data:
                        data = data[os.write(key.data, data):]
                    continue
                self.sel.unregister(key.fd)
                os.close(key.fd)
                os.close(key.data)
                with self.lock:
                    self.open -= 1
                    self.ended.notify_all()

    def drain(self, timeout=30):
        """once the processes have ended: until every pipe is at its end (what they logged written)"""
        with self.lock:
            self.ended.wait_for(lambda: self.open == 0 and not self.adds, timeout)


def host_ip(ifname="eth0"):
    """this host's address on ifname: a network's MTU (the loopback's is 64 KiB: no datagram would go in fragments)"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname.encode()))[20:24])


class LocalLauncher:
    """this host: every process at its address, one port each"""
    pad = []
    device = {}

    def __init__(self):
        self.host = host_ip()

    def ip(self, i):
        return self.host

    def popen(self, logs, i, cmd, path, mode):
        return logs.popen([str(c) for c in cmd], path, mode, preexec_fn=child_setup)

    def cgroup(self, i):
        return None


class EmulatedLauncher:
    """the emulator: process i (the requesters after the nodes) in the namespace and cgroup of the emulator's node i"""

    def __init__(self, emu, device, pad, probes):
        from emulator import cgroup
        self.emu, self.cluster = emu, emu.cluster
        self.device = device    # the nominal device's lines at the frequency its costs were measured at (cli.device_of)
        self.pad = pad          # ... its CPU's of them, and the costs (calibrate())
        self.probes = probes    # the emulator's nodes that are the readings' probe ends (emulation_config())
        self.cg = cgroup.NODES

    def at(self, i):
        return self.cluster["nodes"][i]

    def ip(self, i):
        return self.at(i)["ip"]

    def popen(self, logs, i, cmd, path, mode):
        from emulator import launch
        return logs.popen(launch.argv(self.cluster, self.at(i), cmd), path, mode, preexec_fn=child_setup)

    def cgroup(self, i):
        return self.cg / self.at(i)["ns"]

    def cut(self, no, cut, begins):
        """cut number no (faults.Cut: an endpoint is the emulator's node of its number) begins, or ends"""
        from emulator import netns
        (netns.cut if begins else netns.heal)(self.cluster, no, cut.a, cut.b, cut.oneway)


def emulation_config(a, core_of):
    """The emulator's config for the run's processes (the nodes, then the requesters), each an emulator node on the
    thread place() gives it, of a.cpus (core_of: their {cpu: (ccd, core)}), its memory the node's (a requester's and a
    probe end's a node's of the nominal device), the run's network,
    the time dilated, a burner on each thread, no resctrl group (the padding charges the device's memory); after them
    one more emulator node on each thread that has nodes, a probe end of the run's network readings
    (experiments/run/readings.py), on a link like theirs. Returns it, the most nodes of one stage on a thread, and
    the probe ends (the emulator's nodes' numbers). Their storage is launcher_of()'s to add: it is the run's
    directory's."""
    from emulator import config as configmod
    from experiments.run.cli import node_memory
    thread, max_per_thread = place(configmod.order(parse_list(a.cpus), core_of, "spread"), a.N, a.stages * a.P, a.P,
                                   len(a.prompt))
    ends = list(dict.fromkeys(thread[:a.N]))
    count = len(thread) + len(ends)
    named = {i: k.name for k in a.kinds for i in k.nodes}
    profiles = {name: {"memory": f"{math.ceil(node_memory(a, i))}M"}
                for name, i in {"nominal": None, **{k.name: k.nodes[0] for k in a.kinds}}.items()}
    cfg = configmod.nodes_config(f"run{a.N}", count,
                                 [named.get(i, "nominal") for i in range(count)] if named else profiles["nominal"],
                                 a.cpus, dilation=a.dilation, burn=True, network=network_of(a),
                                 cpus_each=map(str, [*thread, *ends]), profiles=profiles if named else None)
    return cfg, max_per_thread, list(range(len(thread), len(thread) + len(ends)))


@contextmanager
def launcher_of(a, d, rec, plan):
    """LocalLauncher(), or the emulator brought up for the run's nodes and requesters (always brought down; the
    placement's lines and the emulator's go to rec); plan: the plan's lines but the places (calibrate())"""
    if not a.emulate:
        yield LocalLauncher()
        return
    from emulator import host, lifecycle
    from emulator.validate.common import need_probes
    from experiments.run.cli import cpu_lines, device_of
    cfg, max_per_thread, probes = emulation_config(a, host.ccd_and_core_of(parse_list(a.cpus)))
    # a node's storage, <the plan's dir>/n<i> (DiskStorage), is a memory file system of the emulator's there
    cfg["storage"] = {"dir": str(d), "each": f"{math.ceil(a.node_storage * 1024)}K"}
    try:        # laid out before the calibration, which takes a while
        lifecycle.layout(cfg, f"experiments.run: the emulator: {cfg['name']}")
    except lifecycle.RefusedError as e:
        raise SystemExit(str(e)) from e
    need_probes()       # the readings' probe
    threads = len(set(cfg["nodes"]["cpus_each"]))
    lines = [f"  placement: a stage's nodes spread over the threads, at most {max_per_thread} on one; a burner on each "
             f"of {threads} threads"]
    ghz, costs = calibrate(a, d, rec, plan)     # before the emulator's burners are up
    device = device_of(a, ghz)
    pad = cpu_lines(device)
    if pad:
        lines.append(f"  device: {a.emulate} (device/spec.h), its time reckoned at the clock its costs were measured "
                     f"at, {ghz:.2f} GHz; " + describe_message_work(a))
    lines += [f"  another kind of device than {a.emulate}: {k}" for k in a.kinds]
    with lifecycle.emulated(rec, cfg, log=lambda s: rec.log(f"  emulator: {s}")) as emu:
        cluster = emu.cluster
        for line in lines:
            rec.log(line)
        (d / "network.json").write_text(json.dumps(
            {"link": cluster["link"],
             "nodes": [{k: x[k] for k in ("id", "ns", "ip", "cpus")} for x in cluster["nodes"]]},
            indent=1))
        yield EmulatedLauncher(emu, device, pad + costs, probes)


def describe_message_work(a):
    """what the plan reckons a message's work at, in the protocol's instructions (cli.device_of)"""
    core = a.device.get("core")
    n = int(core.split()[-1]) if core else 0
    return (f"a message's work reckoned at {n} instructions (the layout's profile)" if n else
            "a message's work not reckoned (no profile of the layout)" if core else "its core not charged")


def network_of(a):
    """the run's network as the emulator's config gives it (emulator/network.py)"""
    return {"up": f"{a.up_mbit:g}mbit", "down": f"{a.down_mbit:g}mbit", "delay": f"{a.delay_ms:g}ms",
            "jitter": f"{a.jitter_ms:g}ms", "loss": a.loss, "burst": a.burst}


class Run:
    def __init__(self, a):
        self.a = a
        self.dir = new_run_dir(RUNS, "%m%d-%H%M%S" + (f"-{a.name}".replace("%", "%%") if a.name else ""))
        self.nodes = {}
        self.requesters = {}    # request (from 0) -> its requester's process
        self.started = {}       # node -> how many times its process was started
        self.killed = set()     # processes ended by the run, not by themselves
        self.log_t0 = 0         # the plan's log_t0
        self.launcher = None       # Local or Emulated, and the plan file: set once the place is up (main)
        self.plan = None
        self.logs = LogWriter()  # every process's log, through a pipe

    def log_time(self):
        """now, as the processes' logs count it: the device's seconds (the host's / the dilation)"""
        return (time.monotonic_ns() - self.log_t0) / 1e9 / self.a.dilation

    def start_node(self, i):
        self.nodes[i] = self.launcher.popen(self.logs, i, [self.a.bin / "compute-node", "--plan", self.plan, "--id", i],
                                            self.dir / f"node{i}.log", "a")
        self.started[i] = self.started.get(i, 0) + 1

    def wipe_node(self, i):
        """node i's storage to be wiped (its process is gone): the mark its storage wipes itself by when the
        process next starts (DiskStorage: emptied), so that what a storage holds, and so what wiping one takes
        away (weights, tables, logs, marks, incarnation), is known in that one place"""
        n = self.dir / f"n{i}"
        n.mkdir(exist_ok=True)
        (n / "emptied").write_text("")

    def signal(self, i, sig):
        p = self.nodes[i]
        if p.poll() is None:
            if sig == signal.SIGKILL:
                self.killed.add(p.pid)
            p.send_signal(sig)

    def happen(self, what, which, write_event):
        """One event of a fault (faults.Event), of node which or of the cut of that number: done, then said
        (write_event(kind, **values)) as the simulation's cluster says the same (simulator/cluster/simulated_cluster.h):
        off, a node's process is killed (said as it is, not once it is gone: many killed at once are not waited for one
        after the other); on, it restarts (wiped: its storage wiped), after off when it still ran; stop and
        cont (frozen 0: its kernel goes on taking datagrams in); cut, with its two sides, and heal."""
        if what in ("cut", "oneway"):
            c = self.a.cuts[which]
            self.launcher.cut(which, c, True)
            write_event("cut", id=which, a=c.a, b=c.b, oneway=c.oneway,
                        for_good=not any(w == "heal" and k == which for _, w, k in self.a.faults))
        elif what == "heal":
            self.launcher.cut(which, self.a.cuts[which], False)
            write_event("heal", id=which)
        elif what == "kill":
            self.signal(which, signal.SIGKILL)
            write_event("off", node=which)
        elif what in ("restart", "wipe"):
            old = self.nodes[which]
            if old.poll() is None:              # it still runs: it goes first, and is gone before the next starts
                self.signal(which, signal.SIGKILL)
                write_event("off", node=which)
                old.wait()
            if what == "wipe":
                self.wipe_node(which)
            self.start_node(which)
            write_event("on", node=which, wiped=what == "wipe")
        elif what == "stop":
            self.signal(which, signal.SIGSTOP)
            write_event("stop", node=which, frozen=False)
        else:
            self.signal(which, signal.SIGCONT)
            write_event("cont", node=which)

    def ended_by_themselves(self):
        """the nodes whose process ended without the run killing it"""
        return sorted(i for i, p in self.nodes.items() if p.poll() is not None and p.pid not in self.killed)

    def last_lines(self, i, size=1 << 14):
        """the Lines (common.line) at the end of node i's log: of its last size bytes, the whole lines"""
        try:
            with open(self.dir / f"node{i}.log", "rb") as f:
                start = max(0, f.seek(0, os.SEEK_END) - size)
                f.seek(start)
                text = f.read().decode(errors="replace")
        except OSError:
            return []
        return line.read_all(text if start == 0 else text.partition("\n")[2])

    def wait_ready(self, timeout=900):
        """the device's seconds until every node is ready: has said so (its event `ready`), which each is looked for
        at its log's end until it has (timeout too)"""
        f = self.a.dilation
        timeout *= f
        t0 = time.time()
        ready = set()
        while True:
            ready |= {i for i in range(self.a.N)
                      if i not in ready and any(x.kind == "ready" for x in self.last_lines(i))}
            dead = [i for i, p in self.nodes.items() if p.poll() is not None]
            if dead:
                raise SystemExit(f"experiments.run: node(s) {dead} ended before being ready (see {self.dir})\n" +
                                 "\n".join(self.how_ended(i) for i in dead))
            if len(ready) == self.a.N:
                return (time.time() - t0) / f
            if time.time() - t0 > timeout:
                raise SystemExit(f"experiments.run: {self.a.N - len(ready)} node(s) not ready after {timeout / f:g} s "
                                 f"(see {self.dir})")
            time.sleep(0.5)

    def ask_counts(self, wait=5.0):
        """every node still running asked for its counts now (SIGUSR1: its loop writes them within a tick); waits
        until each has written its counts lines since, at most wait s. Returns the nodes that did not (their counts
        in the summary are older ones). wait: the device's seconds."""
        wait *= self.a.dilation
        t_ask = self.log_time()
        asked = []
        for i, p in self.nodes.items():
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGUSR1)
                    asked.append(i)
                except ProcessLookupError:
                    pass
        end = time.monotonic() + wait
        waiting = set(asked)
        while waiting:
            waiting = {i for i in waiting if (counts_time(self.last_lines(i)) or -1.0) < t_ask}
            if not waiting or time.monotonic() > end:
                break
            time.sleep(0.05)
        return sorted(waiting)

    def find_unreleased_on(self, i):
        """what node i holds of requests, by its last counts: [node, requests it is told of and not done, KV caches];
        None: its counts do not say"""
        c = counts_of(self.last_lines(i))
        if "held_requests" not in c:
            return None
        return [i, c["held_requests"], c["held_kv_caches"]]

    def wait_for_release(self, wait, but=()):
        """Once the requests are done: asks the nodes still running (none of but) for their counts until none holds
        anything of a request, at most wait of the device's seconds. Returns what is held then: {"after": s waited,
        "nodes": how many were asked, "held": find_unreleased_on() of those that hold something still}, and the nodes
        that did not write their counts when asked last"""
        t0 = self.log_time()
        while True:
            unanswered = self.ask_counts()
            after = self.log_time() - t0
            looked = [h for h in (self.find_unreleased_on(i) for i, p in self.nodes.items()
                                  if p.poll() is None and i not in but) if h]
            unreleased = [h for h in looked if any(h[1:])]
            if not unreleased or after >= wait:
                return {"after": after, "nodes": len(looked), "held": unreleased}, unanswered
            time.sleep(0.5)

    def stop_all(self):
        """every node and requester still running, killed (a stopped one continued first), and what they logged
        written; not cut short by a signal"""
        with deferred_signals():
            ps = list(self.nodes.values()) + list(self.requesters.values())
            for p in ps:
                if p.poll() is None:
                    try:
                        p.send_signal(signal.SIGCONT)
                        self.killed.add(p.pid)
                        p.kill()
                    except ProcessLookupError:
                        pass
            for p in ps:
                p.wait()
            self.logs.drain()

    def how_ended(self, i):
        """a node whose process ended: how, and, emulated, its cgroup's oom kills and most memory"""
        rc = self.nodes[i].returncode
        how = f"killed by signal {-rc}" if rc is not None and rc < 0 else f"exit status {rc}"
        cg = self.launcher.cgroup(i)
        try:
            peak = int((cg / "memory.peak").read_text()) if cg else None
        except (OSError, ValueError):
            peak = None
        if peak is None:
            return f"  node {i}: {how}"
        return (f"  node {i}: {how}; its cgroup: oom_kill {keyed(cg / 'memory.events').get('oom_kill', 0)}, at most "
                f"{peak / MIB:.1f} MiB")

    def oom_killed(self):
        """emulated: the nodes whose cgroup killed a process for memory"""
        cgs = {i: self.launcher.cgroup(i) for i in range(self.a.N)}
        return [i for i, cg in cgs.items() if cg and keyed(cg / "memory.events").get("oom_kill")]


def max_tasks(r):
    """the most processes and threads a node's cgroup had at once since it was made (pids.peak), over the nodes"""
    max_count = 0
    for i in r.nodes:
        try:
            max_count = max(max_count, int((r.launcher.cgroup(i) / "pids.peak").read_text()))
        except (OSError, ValueError):
            pass
    return max_count


def container_out_of_memory():
    """how often the container, at its own limit, was about to fail an allocation (its cgroup's memory.events.local:
    not a node's cgroup at the node's limit). The kernel then kills what the emulator started before anything else in
    the container (launch.c)"""
    return keyed(CG / "memory.events.local").get("oom", 0)


def run(a, r, prompts, rec, command):
    """The run: the nodes started, the requesters once every node is ready (those of --start at their time), the
    faults when due; every process killed at the end however it ends. What it saw, for report() (as seen.json
    keeps it); its lines go to rec. What it is and what it does to its processes are its events (common.line,
    said by "run" at the logs' time: run, the layout, the requests and the arguments, command; then Run.happen's;
    end, with the requests' time): they go to rec's file among its sentences, and to what it saw as `events`."""
    events = []

    def write_event(kind, **values):
        said = line.write(r.log_time(), "run", kind, **values)
        rec.keep(said)
        events.append(line.event(line.read(said)))

    where = f"emulated {a.emulate}" if a.emulate else "on this host"
    rec.log(f"experiments.run: {a.stages} x {a.P} shards, {a.N} nodes {where}, {len(prompts)} request(s): {r.dir}")
    write_event("run", version=line.VERSION, source="processes", stages=a.stages, shards_per_stage=a.P, nodes=a.N,
                shards_per_node=a.shards_per_node, requests=len(prompts), tokens=a.n_gen, prompt=len(prompts[0]),
                chunk=a.chunk_len, command=command)
    out_of_memory = container_out_of_memory() if a.emulate else 0
    for i in range(a.N):
        r.start_node(i)
    try:
        took = r.wait_ready()
        rec.log(f"  every node ready after {took:.1f} s")
        if a.emulate:
            from experiments.run.readings import NetworkReadings
            noise = HostNoise(rec.noise, r.launcher.emu.cluster, "requests")
            readings = NetworkReadings(r)
        else:
            noise, readings = nullcontext(), nullcontext()
        with MemoryWatch(r) as mem, noise, readings:
            def start_requester(k):
                """request k's requester: process N + k (the emulator's node it runs in), its protocol's endpoint N + k
                (protocol/base/layout.h)"""
                (r.dir / f"prompt{k}.txt").write_text(" ".join(map(str, prompts[k])) + "\n")
                proc = a.N + k
                cmd = [a.bin / "requester", "--plan", r.plan, "--id", a.N + k, "--ip", r.launcher.ip(proc),
                       "--port", BASE_PORT + REQUESTER_PORT_OFFSET + k, "--prompt",
                       r.dir / f"prompt{k}.txt", "--n-gen", a.n_gen, "--out", r.dir / f"requester{k}.out",
                       "--timeout", a.timeout]
                r.requesters[k] = r.launcher.popen(r.logs, proc, cmd, r.dir / f"requester{k}.log", "w")

            for k in range(len(prompts)):
                if k not in a.start:
                    start_requester(k)
            t0 = time.time()
            rec.log(f"  the requesters start at {r.log_time():.3f} s in the logs (the times below are since then)")
            pending = list(a.faults)
            while len(r.requesters) < len(prompts) or any(c.poll() is None for c in r.requesters.values()):
                now = (time.time() - t0) / a.dilation     # the device's seconds, as the faults' and starts' times

                for k, t in a.start.items():
                    if k not in r.requesters and now >= t:
                        rec.log(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): request {k + 1} starts")
                        start_requester(k)
                due = []
                while pending and pending[0][0] <= now:
                    due.append(pending.pop(0))
                for what in dict.fromkeys(w for _, w, _ in due):
                    rec.log(faults.describe_events(what, [i for _, w, i in due if w == what], a.cuts, now,
                                                   r.log_time()))
                for _, what, which in due:
                    r.happen(what, which, write_event)
                time.sleep(0.05)
            took = (time.time() - t0) / a.dilation
            write_event("end", took=took)
        # the nodes' last counts, once they let go of the requests (those that cannot end hold on: --stops)
        budget = r.dir / "budget.txt"
        wait = release_timeout_s(budget.read_text()) if budget.exists() and not a.stops else None
        healed = {k for _, what, k in a.faults if what == "heal"}
        for_good = {i for k, c in enumerate(a.cuts) if k not in healed for i in c.a}
        left, unanswered = r.wait_for_release(wait or 0, but=for_good)
        crashed = r.ended_by_themselves()
        oom = r.oom_killed() if a.emulate else []
        out_of_memory = container_out_of_memory() - out_of_memory if a.emulate else 0
        tasks = max_tasks(r) if a.emulate else 0
    finally:
        r.stop_all()
    return {"events": events, "took": took, "pending": [list(f) for f in pending], "crashed": crashed, "oom": oom,
            "container_oom": out_of_memory, "tasks": tasks, "unanswered": unanswered, "left": left,
            "started": [[i, k] for i, k in sorted(r.started.items())], "memory": mem.state(),
            "network": readings.summary() if a.emulate else None}

