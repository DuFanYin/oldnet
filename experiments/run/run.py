"""A run: its processes started, signalled and stopped (Run), and its course (run()). What the run does to its processes
it says as events, in the form the processes write theirs (common.line)."""

import signal
import subprocess
import time
from collections.abc import Collection, Iterable, Iterator
from contextlib import nullcontext
from itertools import batched
from pathlib import Path
from typing import Any

from common import line
from common.record import ExperimentRecord
from common.signals import deferred_signals
from emulator.host.facts import CG, keyed
from emulator.kernel import AT_ONCE
from emulator.measure.noise import HostNoise
from experiments.run import BASE_PORT, MIB, REQUESTER_PORT_OFFSET, faults
from experiments.run.launchers import EmulatedLauncher, Launcher
from experiments.run.logs import LogWriter, counts_of, counts_time, last_lines
from experiments.run.memory import MemoryWatch
from experiments.run.options import Options, refusal
from experiments.run.readings import NetworkReadings
from experiments.run.seen import Seen


class Run:
    """The processes of a run, in its directory: a node's is started once at first, and again by a fault; a request's
    requester is process N + its number, whose protocol's endpoint has the same number (protocol/base/layout.h). plan:
    the plan file they read; log_t0: what their logs' times are since."""

    def __init__(
        self, options: Options, directory: Path, launcher: Launcher, plan: Path, log_t0: int, rec: ExperimentRecord
    ) -> None:
        self.options, self.dir, self.launcher, self.plan = options, directory, launcher, plan
        self.log_t0, self.rec = log_t0, rec
        self.nodes: dict[int, subprocess.Popen[bytes]] = {}
        self.requesters: dict[int, subprocess.Popen[bytes]] = {}  # by request, from 0
        self.started: dict[int, int] = {}  # by node: how many times its process was started
        self.killed: set[int] = set()  # processes ended by the run, not by themselves
        self.events: list[dict[str, Any]] = []
        self.logs = LogWriter()  # every process's log, through a pipe

    def log_time(self) -> float:
        """now, as the processes' logs count it: the device's seconds (the host's / the dilation)"""
        return (time.monotonic_ns() - self.log_t0) / 1e9 / self.options.dilation

    def write_event(self, kind: str, /, at: float | None = None, **values: line.Value | Iterable[int]) -> None:
        """an event of the run's own, among its sentences in the record's file and among what it saw. at: its time,
        of one that is written later than it was (None: now)"""
        said = line.write(self.log_time() if at is None else at, "run", kind, **values)
        self.rec.keep(said)
        self.events += map(line.event, line.read_all(said))

    def start_node(self, i: int) -> None:
        self.nodes[i] = self.launcher.popen(
            self.logs, i, [self.options.bin / "compute-node", "--plan", self.plan, "--id", i], self.log_of(i), "a"
        )
        self.started[i] = self.started.get(i, 0) + 1

    def start_requester(self, k: int, prompt: list[int]) -> None:
        o, i = self.options, self.options.N + k
        given = self.dir / f"prompt{k}.txt"
        given.write_text(" ".join(map(str, prompt)) + "\n")
        cmd = [
            o.bin / "requester",
            "--plan",
            self.plan,
            "--id",
            i,
            "--ip",
            self.launcher.ip(i),
            "--port",
            BASE_PORT + REQUESTER_PORT_OFFSET + k,
            "--prompt",
            given,
            "--n-gen",
            o.n_gen,
            "--timeout",
            o.timeout,
        ]
        self.requesters[k] = self.launcher.popen(self.logs, i, cmd, self.dir / f"requester{k}.log", "w")

    def log_of(self, i: int) -> Path:
        return self.dir / f"node{i}.log"

    def wipe_node(self, i: int) -> None:
        """node i's storage to be wiped (its process is gone): leaves the mark by which its storage wipes itself when
        the process next starts (DiskStorage: emptied), as that alone knows what a storage holds"""
        storage = self.dir / f"n{i}"
        storage.mkdir(exist_ok=True)
        (storage / "emptied").write_text("")

    def signal(self, i: int, sig: signal.Signals) -> None:
        p = self.nodes[i]
        if p.poll() is None:
            if sig == signal.SIGKILL:
                self.killed.add(p.pid)
            p.send_signal(sig)

    def happen(self, what: str, which: int) -> None:
        """One event of a fault (faults.Event), of node `which` or of the cut of that number: done, then written as the
        simulation's cluster writes the same (simulator/cluster/simulated_cluster.h). off: a node's process is killed,
        and not waited for. on: it restarts, once the old one is gone. stop and cont: its kernel goes on taking
        datagrams in (frozen False)."""
        if what in ("cut", "oneway"):
            cut = self.options.cuts[which]
            self.launcher.cut(which, cut, True)
            self.write_event(
                "cut", id=which, a=cut.a, b=cut.b, oneway=cut.oneway, for_good=which in self.cuts_for_good()
            )
        elif what == "heal":
            self.launcher.cut(which, self.options.cuts[which], False)
            self.write_event("heal", id=which)
        elif what == "kill":
            self.signal(which, signal.SIGKILL)
            self.write_event("off", node=which)
        elif what in ("restart", "wipe"):
            old = self.nodes[which]
            if old.poll() is None:  # it still runs: it goes first, and is gone before the next starts
                self.signal(which, signal.SIGKILL)
                self.write_event("off", node=which)
                old.wait()
            if what == "wipe":
                self.wipe_node(which)
            self.start_node(which)
            self.write_event("on", node=which, wiped=what == "wipe")
        elif what == "stop":
            self.signal(which, signal.SIGSTOP)
            self.write_event("stop", node=which, frozen=False)
        else:
            self.signal(which, signal.SIGCONT)
            self.write_event("cont", node=which)

    def cuts_for_good(self) -> set[int]:
        """the cuts that no fault heals, by number"""
        return set(range(len(self.options.cuts))) - {f.which for f in self.options.faults if f.what == "heal"}

    def ended_by_themselves(self) -> list[int]:
        """the nodes whose process ended without the run killing it"""
        return sorted(i for i, p in self.nodes.items() if p.poll() is not None and p.pid not in self.killed)

    def wait_ready(self, timeout: float = 900) -> float:
        """the device's seconds until every node is ready: has said so (its event `ready`), which each is looked for
        at its log's end until it has (timeout too)"""
        N, f = self.options.N, self.options.dilation
        t0, ready = time.time(), set()
        while True:
            ready |= {
                i for i in range(N) if i not in ready and any(x.kind == "ready" for x in last_lines(self.log_of(i)))
            }
            dead = [i for i, p in self.nodes.items() if p.poll() is not None]
            if dead:
                raise refusal(
                    f"node(s) {dead} ended before being ready (see {self.dir})\n"
                    + "\n".join(self.how_ended(i) for i in dead)
                )
            if len(ready) == N:
                return (time.time() - t0) / f
            if time.time() - t0 > timeout * f:
                raise refusal(f"{N - len(ready)} node(s) not ready after {timeout:g} s (see {self.dir})")
            time.sleep(0.5)

    def ask_counts(self, wait: float = 5.0) -> list[int]:
        """every node still running asked for its counts now (SIGUSR1: its loop writes them within a tick); waits
        until each has written its counts lines since, at most wait of the device's seconds. Returns the nodes that did
        not (their counts in the summary are older ones)."""
        t_ask = round(self.log_time(), 3)  # as the logs' times are: an answer within the ms is one
        waiting = set()
        for i, p in self.nodes.items():
            if p.poll() is None:
                try:
                    p.send_signal(signal.SIGUSR1)
                    waiting.add(i)
                except ProcessLookupError:
                    pass
        end = time.monotonic() + wait * self.options.dilation
        while waiting:
            waiting = {i for i in waiting if (counts_time(last_lines(self.log_of(i))) or -1.0) < t_ask}
            if not waiting or time.monotonic() > end:
                break
            time.sleep(0.05)
        return sorted(waiting)

    def find_unreleased_on(self, i: int) -> list[int] | None:
        """what node i holds of requests, by its last counts: [node, requests it is told of and not done, KV caches];
        None: its counts do not say"""
        c = counts_of(last_lines(self.log_of(i)))
        if "held_requests" not in c:
            return None
        return [i, c["held_requests"], c["held_kv_caches"]]

    def wait_for_release(self, wait: float, but: Collection[int] = ()) -> tuple[dict[str, Any], list[int]]:
        """Once the requests are done: asks the nodes still running (none of but) for their counts until none holds
        anything of a request, at most wait of the device's seconds. Returns what is held then: {"after": s waited,
        "nodes": how many were asked, "held": find_unreleased_on() of those that hold something still}, and the nodes
        that did not write their counts when asked last"""
        t0 = self.log_time()
        while True:
            unanswered = self.ask_counts()
            after = self.log_time() - t0
            looked = [
                h
                for h in (
                    self.find_unreleased_on(i) for i, p in self.nodes.items() if p.poll() is None and i not in but
                )
                if h
            ]
            unreleased = [h for h in looked if any(h[1:])]
            if not unreleased or after >= wait:
                return {"after": after, "nodes": len(looked), "held": unreleased}, unanswered
            time.sleep(0.5)

    def stop_all(self) -> None:
        """every node and requester still running, stopped, so that none acts on the others' end; then killed, AT_ONCE
        at a time; and what they logged written. Not cut short by a signal"""
        with deferred_signals():
            running = [p for p in [*self.nodes.values(), *self.requesters.values()] if p.poll() is None]
            for p in running:
                p.send_signal(signal.SIGSTOP)
                self.killed.add(p.pid)
            for some in batched(running, AT_ONCE, strict=False):
                for p in some:
                    p.kill()
                for p in some:
                    p.wait()
            self.logs.drain()

    def how_ended(self, i: int) -> str:
        """a node whose process ended: how, and, emulated, its cgroup's oom kills and most memory"""
        rc = self.nodes[i].returncode
        how = f"killed by signal {-rc}" if rc is not None and rc < 0 else f"exit status {rc}"
        cg = self.launcher.cgroup(i)
        if cg is None or (peak := read_count(cg / "memory.peak")) is None:
            return f"  node {i}: {how}"
        return (
            f"  node {i}: {how}; its cgroup: oom_kill {keyed(cg / 'memory.events').get('oom_kill', 0)}, at most "
            f"{peak / MIB:.1f} MiB"
        )

    def oom_killed(self) -> list[int]:
        """emulated: the nodes whose cgroup killed a process for memory"""
        cgs = {i: self.launcher.cgroup(i) for i in range(self.options.N)}
        return [i for i, cg in cgs.items() if cg and keyed(cg / "memory.events").get("oom_kill")]

    def max_tasks(self) -> int:
        """emulated: the most processes and threads a node's cgroup had at once since it was made, over the nodes"""
        cgs = [self.launcher.cgroup(i) for i in self.nodes]
        return max((read_count(cg / "pids.peak") or 0 for cg in cgs if cg), default=0)


def read_count(path: Path) -> int | None:
    """the one number of a cgroup's file; None when it cannot be read"""
    try:
        return int(path.read_text())
    except OSError, ValueError:
        return None


def container_out_of_memory() -> int:
    """how often the container, at its own limit, was about to fail an allocation (its cgroup's memory.events.local:
    not a node's cgroup at the node's limit). The kernel then kills what the emulator started before anything else in
    the container (launch.c)"""
    return keyed(CG / "memory.events.local").get("oom", 0)


def problems_of(crashed: list[int], container_oom: int, pending: list[faults.Event]) -> Iterator[tuple[str, str]]:
    """What went wrong with the run itself, each its kind and a sentence. A run with one of these did not pass,
    whatever its requests did."""
    if crashed:
        yield "crashed", "ended by themselves: node " + ", ".join(map(str, crashed))
    if container_oom:
        yield "container-oom", f"the container was out of memory {container_oom} time(s)"
    if pending:
        yield "pending", f"{len(pending)} fault(s) never happened: the requests ended first"


def serve(r: Run, prompts: list[list[int]]) -> tuple[float, list[faults.Event]]:
    """The requests: a requester each at its time, the faults as they are due, until every requester has ended. The
    device's seconds it took, and the faults whose time had not come"""
    o = r.options
    for k in range(len(prompts)):
        if k not in o.start:
            r.start_requester(k, prompts[k])
    t0 = time.time()
    r.rec.log(f"  the requesters start at {r.log_time():.3f} s in the logs (the times below are since then)")
    pending = list(o.faults)
    while len(r.requesters) < len(prompts) or any(p.poll() is None for p in r.requesters.values()):
        now = (time.time() - t0) / o.dilation  # the device's seconds, as the faults' and starts' times
        for k, t in o.start.items():
            if k not in r.requesters and now >= t:
                r.rec.log(f"  at {now:.1f} s ({r.log_time():.1f} s in the logs): request {k + 1} starts")
                r.start_requester(k, prompts[k])
        due = [f for f in pending if f.t <= now]
        pending = pending[len(due) :]
        for what in dict.fromkeys(f.what for f in due):
            r.rec.log(faults.describe_events(what, [f.which for f in due if f.what == what], o.cuts, now, r.log_time()))
        for f in due:
            r.happen(f.what, f.which)
        time.sleep(0.05)
    return (time.time() - t0) / o.dilation, pending


def run(
    r: Run, prompts: list[list[int]], release_s: float, bound: dict[str, float], arguments: str, command: str
) -> Seen:
    """The run: the nodes started, the requesters once every node is ready, the faults when due; every process killed at
    the end however it ends. release_s: how long after the requests' end every node is to have let go of them, the
    device's seconds. bound: how long a recovery may take by the plan's budget. Its first events are what it is, with
    its arguments, what each request is to give, and the bound; its last, of the time the requests were over, what went
    wrong with the run itself and how long the requests took: they are written once the nodes had their time to let go
    of the requests. Returns what it saw; its lines go to its record."""
    o, rec = r.options, r.rec
    emulated = r.launcher if isinstance(r.launcher, EmulatedLauncher) else None
    where = f"emulated {o.emulate}" if emulated else "on this host"
    rec.log(f"experiments.run: {o.stages} x {o.P} shards, {o.N} nodes {where}, {len(prompts)} request(s): {r.dir}")
    r.write_event(
        "run",
        version=line.VERSION,
        source="processes",
        stages=o.stages,
        shards_per_stage=o.P,
        nodes=o.N,
        shards_per_node=o.shards_per_node,
        requests=len(prompts),
        tokens=o.n_gen,
        prompt=len(prompts[0]),
        chunk=o.chunk_len,
        stops=o.stops,
        command=arguments,
    )
    for k in range(len(prompts)):  # what the report checks each request against (cli.py wrote it)
        if (want := r.dir / f"reference{k}.txt").exists():
            r.write_event("expected", requester=o.N + k, ask=1, tokens=[int(x) for x in want.read_text().split()])
    r.write_event("bound", **bound)
    out_of_memory = container_out_of_memory() if emulated else 0
    for i in range(o.N):
        r.start_node(i)
    try:
        rec.log(f"  every node ready after {r.wait_ready():.1f} s")
        readings = NetworkReadings(r, emulated) if emulated else None
        with (
            MemoryWatch(r) as mem,
            HostNoise(rec.noise, emulated.cluster, "requests") if emulated else nullcontext(),
            readings or nullcontext(),
        ):
            took, pending = serve(r, prompts)
            ended = r.log_time()
        # the nodes' last counts, once they let go of the requests (those that cannot end hold on: --stops)
        cut_off = {i for k in r.cuts_for_good() for i in o.cuts[k].a}
        left, unanswered = r.wait_for_release(0 if o.stops else release_s, but=cut_off)
        crashed, oom = r.ended_by_themselves(), r.oom_killed()
        out_of_memory = container_out_of_memory() - out_of_memory if emulated else 0
        tasks = r.max_tasks()
        for kind, text in problems_of(crashed, out_of_memory, pending):
            r.write_event("problem", at=ended, kind=kind, text=text)
        r.write_event("end", at=ended, took=took)
    finally:
        r.stop_all()
    return Seen(
        command=command,
        stages=o.stages,
        shards_per_stage=o.P,
        nodes=o.N,
        prompts=list(o.prompts),
        emulate=o.emulate,
        stops=o.stops,
        cuts=[c.given for c in o.cuts],
        events=r.events,
        took=took,
        pending=[(f.t, f.what, f.which) for f in pending],
        crashed=crashed,
        oom=oom,
        unanswered=unanswered,
        container_oom=out_of_memory,
        tasks=tasks,
        left=left,
        started=sorted(r.started.items()),
        memory=mem.state(),
        network=readings.summary() if readings else None,
        noise=rec.noise,
        lines=list(rec.lines),
    )
