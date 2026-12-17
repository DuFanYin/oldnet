"""A run's processes: where they run (LocalLauncher, EmulatedLauncher, place_of() bringing the emulator up),
starting, signalling and stopping them (Run), the run itself (run()), and the run's own CPUs (pin_runner())."""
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
from pathlib import Path

from emulator.signals import held
from emulator.stats import fmt_list, keyed, parse_list
from experiments import no_core
from experiments.run import BASE_PORT, MIB, REQUESTER_PORT_OFFSET, RUNS
from experiments.run.measure import MemoryWatch, counts_time
from experiments.run.placement import NoRoomError, calibration_core, domains_of, emulated_nodes, place, runner_cpus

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
    from emulator.cpus import topology
    allowed = sorted(os.sched_getaffinity(0))
    try:
        core_of = topology(sorted(set(allowed) | set(node_cpus)))
    except OSError as e:
        return f"  the run itself: not pinned (the CPUs' topology: {e})"
    mine = runner_cpus(allowed, node_cpus, core_of)
    if not mine:
        return (f"  the run itself: not pinned (every CPU of its {fmt_list(allowed)} is on a core of the nodes' "
                f"threads)")
    _affinity = set(allowed)
    os.sched_setaffinity(0, mine)
    return f"  the run itself (polling, MemoryWatch) on CPUs {fmt_list(mine)}: the container's, off the nodes' cores"


def calibrate(a, rec, tries=30):
    """The products' costs (model/run/pad.h, MatmulCosts) and the other ops' (OpCosts) for the plan: measured once for
    the run, for every node alike, before any starts and before the emulator's burners do (pad-bench --calibrate:
    every kind of weights the layout's shards hold; the other ops on the steps of a shard of each stage), on one of
    the nodes' cores whose two threads were idle the second before (calibration_core(): neither over
    harness.SIBLING_BUSY) and stayed so meanwhile; else it waits a second and looks again, and after tries it
    refuses the run. The plan's lines: products, product, ops, op, and calibrated, which says where and at what clock
    they were made."""
    from emulator.cpus import sibling
    from emulator.harness import SIBLING_BUSY
    from emulator.stats import CPU_FIELDS, proc_stat
    from emulator.stats import busy as busy_of

    def busy(t0, t1):
        out = {}
        for c in t1:
            total = sum(t1[c][k] - t0[c][k] for k in CPU_FIELDS)
            out[c] = (busy_of(t1[c]) - busy_of(t0[c])) / total if total > 0 else 0.0
        return out

    def freq(c, name):
        try:
            return int((Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq") / name).read_text())
        except (OSError, ValueError):
            return None

    cpus = parse_list(a.cpus)
    sib = {c: sibling(c) for c in cpus}
    cmd = [str(a.bin / "pad-bench"), "--model", str(a.model), "--layout", str(a.stages), str(a.P), "--calibrate",
           "--cols", str(a.chunk_len)]
    seen = ""
    for _ in range(tries):
        t0 = proc_stat()
        time.sleep(1)
        t1 = proc_stat()
        before = busy(t0, t1)
        c = calibration_core(cpus, before, sib, SIBLING_BUSY)
        if c is None:
            seen = (f"no core of the nodes' {fmt_list(cpus)} with both threads under {SIBLING_BUSY:.0%} busy (the "
                    f"quietest: " + ", ".join(f"{x} {before.get(x, 0):.0%} and {sib[x]} {before.get(sib[x], 0):.0%}"
                                             for x in sorted(cpus, key=lambda x: max(before.get(x, 0),
                                                                                     before.get(sib[x], 0)))[:3]) + ")")
            continue

        def on_c(c=c):
            no_core()
            os.sched_setaffinity(0, {c})

        t0 = proc_stat()
        p = subprocess.run(cmd, capture_output=True, text=True, preexec_fn=on_c)
        t1 = proc_stat()
        avg = freq(c, "cpuinfo_avg_freq") or freq(c, "scaling_cur_freq")
        if p.returncode != 0:
            raise SystemExit(f"experiments.run: the device's costs: {' '.join(cmd)}: exit {p.returncode}\n{p.stderr}")
        during = busy(t0, t1).get(sib[c], 0) if sib[c] is not None else 0
        if during > SIBLING_BUSY:
            seen = f"CPU {c}'s other thread CPU {sib[c]} {during:.0%} busy while they were measured"
            continue
        lo, hi = freq(c, "scaling_min_freq"), freq(c, "scaling_max_freq")
        clock = (f"{avg / 1000:.0f} MHz on average" if avg else "the clock not known") + (
            ", locked" if lo is not None and lo == hi else ", not locked")
        made = (f"calibrated on CPU {c} (its core's other thread CPU {sib[c]}: {before.get(sib[c], 0):.0%} busy the "
                f"second before, {during:.0%} meanwhile), {clock}")
        for line in p.stderr.splitlines():
            if line.startswith(("products of", "ops of")):      # what pad-bench measured, of each table
                rec.log(f"  the device's costs, for every node: {made}; {line[:200]}...")
        return [line for line in p.stdout.splitlines() if line.strip()] + [made]
    raise SystemExit(f"experiments.run: the device's costs not measured in {tries} tries: {seen}")


class LogWriter:
    """The processes' logs, as a device's system logger takes them: a process's stdout and stderr are a pipe, and
    this thread (in the run's process: off the nodes' cgroups and cores) appends what comes of it to its log file.
    A process writing to the file itself waits for that file system, and a commit there (a checkpoint's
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
    """this host's address on ifname: multicast looped back on it reaches the other processes"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    return socket.inet_ntoa(fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname.encode()))[20:24])


class LocalLauncher:
    """this host: every process at its address, one port each; multicast looped back to the others"""
    multicast = "0 1"
    pad = []

    def __init__(self):
        self.host = host_ip()

    def ip(self, i):
        return self.host

    def domain(self, i):
        return None

    def popen(self, logs, i, cmd, path, mode):
        return logs.popen([str(c) for c in cmd], path, mode, preexec_fn=child_setup)

    def cgroup(self, i):
        return None


class EmulatedLauncher:
    """the emulator: process i in the namespace and cgroup of the emulator's node slot[i] (the requesters
    after the nodes) and the resctrl group of that node's thread; multicast within an access switch"""
    multicast = "1 0"

    def __init__(self, st, pad, slot):
        from emulator import cgroup
        self.st, self.topo, self.pad = st, st["topo"], pad
        self.slot = slot        # the emulator's node a process runs in (placement)
        self.cg = cgroup.NODES

    def at(self, i):
        return self.topo["nodes"][self.slot[i] if i < len(self.slot) else i]

    def ip(self, i):
        return self.at(i)["ip"]

    def domain(self, i):
        """process i's domain: the access switch it is under"""
        return self.at(i)["leaf"]

    def popen(self, logs, i, cmd, path, mode):
        from emulator import launch
        return logs.popen(launch.argv(self.topo, self.at(i), cmd), path, mode, preexec_fn=child_setup)

    def cgroup(self, i):
        return self.cg / self.at(i)["ns"]


@contextmanager
def place_of(a, d, rec):
    """LocalLauncher(), or the emulator brought up for the run's nodes and requesters and the processes placed on its
    nodes (always brought down; the placement's lines and the emulator's go to rec)"""
    if not a.emulate:
        yield LocalLauncher()
        return
    from emulator import harness as h
    from emulator import lifecycle
    from emulator.devices import DEVICES, host_clock, padding_lines
    dev = DEVICES[a.emulate]
    n = a.N + len(a.prompt)
    S = a.stages * a.P
    count, share = emulated_nodes(n, len(parse_list(a.cpus)))

    def config(**network):
        cfg = h.pi_nodes(f"run{a.N}", count, f"{math.ceil(a.node_mem) if a.node_mem else dev.memory_mib}M",
                         a.dilation, placement="interleave" if share < 1 else "spread", cpus=a.cpus, device=a.emulate,
                         loss=a.loss, rate=dev.link, rdt=False, share=share, **network)
        cfg["emulation"]["burn"] = True
        return cfg

    def switched(slot):
        """the config with the run's switches, node process n in the emulator's node slot[n]"""
        if a.topology == "star":
            return config()
        return config(topology=a.topology, spines=a.spines, fabric=a.fabric,
                      leaves=domains_of(slot, count, a.N, a.domain_size, len(a.prompt)))

    # the processes placed on the emulator's nodes by their threads, before it is up: the network does not
    # change where its nodes run, so this asks for the run's switches with process n in node n (a star's one
    # switch would refuse more nodes than a bridge takes); a topology of several switches puts each stage's
    # under one (domains_of())
    try:
        pre = lifecycle.topo_of(switched(list(range(a.N))))
    except lifecycle.RefusedError as e:
        raise SystemExit(f"experiments.run: the emulator: {e}") from e
    burners = len(pre.get("burn", []))
    most = 1
    if share < 1:
        cpu = [parse_list(x["cpus"])[0] for x in pre["nodes"]]
        try:
            slot, most = place(cpu, a.N, S, a.P, len(a.prompt))
        except NoRoomError as e:
            raise SystemExit(f"experiments.run: placement: {e}") from e
    else:
        slot = list(range(a.N))
    lines = [f"  placement: a stage's nodes spread over the threads, at most {most} on one; a burner on each of "
             f"{burners} threads"]
    ghz, locked = host_clock(parse_list(a.cpus))
    if dev.ghz:
        lines.append(f"  device: {a.emulate}, a core of {dev.ghz[1]:g} GHz, {dev.mem_bw:g} GB/s; the host's cores "
                     + (f"locked at {ghz:g} GHz: the device's time is absolute" if locked else
                        f"not locked, taken at {ghz:g} GHz: the device's time is relative (tools/freq_lock.sh)"))
    cfg = switched(slot)
    costs = calibrate(a, rec)      # before the emulator's burners are up
    with h.up(rec, cfg, log=lambda s: rec.log(f"  emulator: {s}")) as st:
        topo = st["topo"]
        if [x["cpus"] for x in topo["nodes"]] != [x["cpus"] for x in pre["nodes"]]:
            raise SystemExit("experiments.run: the emulator's nodes are not on the threads the placement took")
        for line in lines:
            rec.log(line)
        if a.topology != "star":
            rec.log(network_line(a, topo))
        where = {s: i for i, s in enumerate(slot)} | {c: c for c in range(a.N, n)}     # the requesters'
        (d / "network.json").write_text(json.dumps(
            {"topology": topo["topology"], "nodes": [{"process": where.get(s),
                                                      **{k: x[k] for k in ("id", "ns", "ip", "leaf", "cpus")}}
                                                     for s, x in enumerate(topo["nodes"])]}, indent=1))
        yield EmulatedLauncher(st, padding_lines(a.emulate, 1, core=not a.no_core, host_ghz=ghz) + costs, slot)


def network_line(a, topo):
    """what the run's switches are"""
    fab = topo["fabric"]
    spines = f", {len(topo['switches']) - topo['leaves']} spines" if a.topology == "leaf-spine" else ""
    return (f"  network: {a.topology}, {topo['leaves']} access switches{spines}: the nodes in domains of "
            f"{a.domain_size} in order, a switch each, the requesters under one of their own; links between switches "
            f"{fab['rate']} {fab['delay']}: a partial sum reaches by multicast the nodes of its stage in its "
            f"sender's domain, the others in datagrams of their own")


class Run:
    def __init__(self, a):
        from emulator import new_run_dir
        self.a = a
        self.dir = new_run_dir(RUNS, "%m%d-%H%M%S" + (f"-{a.name}".replace("%", "%%") if a.name else ""))
        self.nodes = {}
        self.requesters = {}    # request (from 0) -> its requester's process
        self.started = {}       # node -> how many times its process was started
        self.killed = set()     # processes ended by the run, not by themselves
        self.log_t0 = 0         # the plan's log_t0
        self.place = None       # Local or Emulated, and the plan file: set once the place is up (main)
        self.plan = None
        self.logs = LogWriter()  # every process's log, through a pipe

    def log_time(self):
        """now, as the processes' logs count it: the device's seconds (the host's / the dilation)"""
        return (time.monotonic_ns() - self.log_t0) / 1e9 / self.a.dilation

    def start_node(self, i):
        old = self.nodes.get(i)
        if old is not None and old.poll() is None:      # a restart of a node still running: it goes first
            self.signal(i, signal.SIGKILL)
            old.wait()
        self.nodes[i] = self.place.popen(self.logs, i, [self.a.bin / "compute-node", "--plan", self.plan, "--id", i],
                                         self.dir / f"node{i}.log", "a")
        self.started[i] = self.started.get(i, 0) + 1

    def signal(self, i, sig):
        p = self.nodes[i]
        if p.poll() is None:
            if sig == signal.SIGKILL:
                self.killed.add(p.pid)
            p.send_signal(sig)

    def ended_by_themselves(self):
        """the nodes whose process ended without the run killing it"""
        return sorted(i for i, p in self.nodes.items() if p.poll() is not None and p.pid not in self.killed)

    def node_log(self, i):
        p = self.dir / f"node{i}.log"
        return p.read_text(errors="replace") if p.exists() else ""

    def log_tail(self, i, size=1 << 14):
        """the end of node i's log (its last size bytes)"""
        try:
            with open(self.dir / f"node{i}.log", "rb") as f:
                f.seek(max(0, f.seek(0, os.SEEK_END) - size))
                return f.read().decode(errors="replace")
        except OSError:
            return ""

    def wait_ready(self, timeout=900):
        """the device's seconds until every node is ready (timeout too)"""
        f = self.a.dilation
        timeout *= f
        t0 = time.time()
        while True:
            ready = [i for i in range(self.a.N) if "ready on shard" in self.node_log(i)]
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
            waiting = {i for i in waiting if (counts_time(self.log_tail(i)) or -1.0) < t_ask}
            if not waiting or time.monotonic() > end:
                break
            time.sleep(0.05)
        return sorted(waiting)

    def stop_all(self):
        """every node and requester still running, killed (a stopped one continued first), and what they logged
        written; not cut short by a signal"""
        with held():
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
        cg = self.place.cgroup(i)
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
        cgs = {i: self.place.cgroup(i) for i in range(self.a.N)}
        return [i for i, cg in cgs.items() if cg and keyed(cg / "memory.events").get("oom_kill")]


def run(a, r, prompts, rec):
    """The run: the nodes started, the requesters once every node is ready (those of --start at their time), the
    faults when due; every process killed at the end however it ends. What it saw, for report() (as seen.json
    keeps it); its lines go to rec."""
    where = f"emulated {a.emulate}" if a.emulate else "on this host"
    rec.log(f"experiments.run: {a.stages} x {a.P} shards, {a.N} nodes {where}, {len(prompts)} request(s): {r.dir}")
    for i in range(a.N):
        r.start_node(i)
    try:
        took = r.wait_ready()
        rec.log(f"  every node ready after {took:.1f} s")
        if a.emulate:
            from emulator import harness as h
            noise = h.HostNoise(rec, r.place.st, "requests")
        else:
            noise = nullcontext()
        with MemoryWatch(r) as mem, noise:
            def start_requester(k):
                """request k's requester: process N + k (the emulator's node it runs in), its protocol's endpoint 2N + k
                (protocol/layout.h)"""
                (r.dir / f"prompt{k}.txt").write_text(" ".join(map(str, prompts[k])) + "\n")
                proc = a.N + k
                cmd = [a.bin / "requester", "--plan", r.plan, "--id", 2 * a.N + k, "--ip", r.place.ip(proc),
                       "--port", BASE_PORT + REQUESTER_PORT_OFFSET + k, "--req-id", k + 1, "--prompt",
                       r.dir / f"prompt{k}.txt", "--n-gen", a.n_gen, "--out", r.dir / f"requester{k}.out",
                       "--timeout", a.timeout]
                r.requesters[k] = r.place.popen(r.logs, proc, cmd, r.dir / f"requester{k}.log", "w")

            for k in range(len(prompts)):
                if k not in a.start:
                    start_requester(k)
            t0 = time.time()
            rec.log(f"  the requesters start at {r.log_time():.1f} s in the logs (the times below are since then)")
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
                    ids = [i for _, w, i in due if w == what]
                    rec.log(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): {what} node{'s' * (len(ids) > 1)} "
                            f"{fmt_list(ids)}")
                for _, what, i in due:
                    if what == "restart":
                        r.start_node(i)
                    else:
                        r.signal(i, {"kill": signal.SIGKILL, "stop": signal.SIGSTOP, "cont": signal.SIGCONT}[what])
                time.sleep(0.05)
            took = (time.time() - t0) / a.dilation
        unanswered = r.ask_counts()
        crashed = r.ended_by_themselves()
        oom = r.oom_killed() if a.emulate else []
    finally:
        r.stop_all()
    return {"took": took, "pending": [list(f) for f in pending], "crashed": crashed, "oom": oom,
            "unanswered": unanswered, "started": [[i, k] for i, k in sorted(r.started.items())],
            "memory": mem.state()}

