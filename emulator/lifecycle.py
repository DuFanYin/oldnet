"""Bringing the emulator up and down in the calling process: the work of `uv run -m emulator up` and `down`, and of
the experiments, which bring a config up for a block and run programs in its nodes (emulated(); run as root).

up() takes a cluster built of its config (cluster_of()), makes it on the host, each part by its unit of
emulator/kernel/, and returns the bring-up (Emulation), which runs programs in its nodes. It starts the guard first
(guard/watchdog.py), and refuses to begin unless the guard says that it is ready, or with nodes that would not leave the
host's other users their memory. A bring-up that fails is taken down again before the error goes on. down() removes all
it can and says what is left (NotDownError); active.json stays until everything is gone, so that a later `down` finds
the rest. Neither is cut short by Ctrl-C, SIGTERM or SIGHUP, which act once it is over (common/signals.py).
"""

import json
import os
import subprocess
import sys
import time
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common.record import ExperimentRecord, give_back, runs_dir
from common.signals import deferred_signals
from emulator import need_root
from emulator.cluster.build import ConfigError, build
from emulator.cluster.cluster import Cluster, Node
from emulator.cluster.config import Config, to_toml
from emulator.cluster.network import system_link
from emulator.guard.trouble import find_shortfall
from emulator.guard.watchdog import NotReadyError, Watch
from emulator.host.facts import available_memory, read_facts
from emulator.kernel import cgroup, launch, netns, rdt, storage
from emulator.kernel.teardown import describe_removed, take_down
from emulator.measure.noise import HostNoise
from emulator.state import ACTIVE, STATE, State, read_state


class RefusedError(RuntimeError):
    """the emulator cannot come up: not root, no delegated cgroups, a bad config, or something is up already"""


class NotDownError(RuntimeError):
    """down removed all it could, and this is left"""


@dataclass(frozen=True)
class NodeProcess:
    """A program running in a node, and the file its output goes to."""

    process: subprocess.Popen[bytes]
    out_path: Path

    def wait(self) -> int:
        """its exit code, as a shell says it"""
        return launch.exit_code(self.process.wait())


class Emulation:
    """A bring-up: its cluster (emulator/cluster/), its directory under runs/emulator-up/, the burners this
    process started (reaped once down has killed them) and its guard. Runs programs in its nodes."""

    def __init__(self, cluster: Cluster, run_dir: Path, burners: list[subprocess.Popen[bytes]], watch: Watch) -> None:
        self.cluster, self.run_dir, self.burners, self.watch = cluster, run_dir, burners, watch
        self.entries = launch.Entries()

    def argv(self, n: Node, cmd: Iterable[object]) -> list[str]:
        """argv that runs cmd in node n (one of the cluster's nodes)"""
        return launch.argv(self.cluster, n, cmd)

    def spawn(self, t: ExperimentRecord, node_id: int, cmd: Iterable[object], tag: str) -> NodeProcess:
        """Start cmd in a node (its namespace, cgroup and CPUs); output to <tag>.n<id>.out in t's directory."""
        out = t.out / f"{tag}.n{node_id}.out"
        with open(out, "w") as f:
            process = self.entries.start(
                lambda: subprocess.Popen(
                    self.argv(self.cluster.nodes[node_id], cmd), stdout=f, stderr=subprocess.STDOUT
                )
            )
        return NodeProcess(process, out)

    def run_nodes(
        self, t: ExperimentRecord, cmds: Mapping[int, Iterable[object]], tag: str, parse: bool = True
    ) -> dict[int, Any]:
        """Run cmds {id: argv} in their nodes at once, recording the host noise meanwhile (in t.noise)."""
        with HostNoise(t.noise, self.cluster, tag):
            return collect({i: self.spawn(t, i, c, tag) for i, c in cmds.items()}, parse)


def collect(procs: Mapping[int, NodeProcess], parse: bool = True) -> dict[int, Any]:
    """{id: NodeProcess} -> {id: last output line as JSON (or the whole output)}; every node must exit 0."""
    res = {}
    for i, p in procs.items():
        rc = p.wait()
        text = p.out_path.read_text()
        if rc != 0:
            raise RuntimeError(f"node {i} exited {rc}:\n{text[-2000:]}")
        res[i] = json.loads(text.strip().splitlines()[-1]) if parse else text
    return res


def cluster_of(cfg: Config, where: object) -> Cluster:
    """cfg's cluster on this host (emulator/cluster/build.py; RefusedError, saying where it is from, if it does not
    fit)"""
    try:
        return build(cfg, read_facts(), system_link())
    except (ConfigError, OSError) as e:
        raise RefusedError(f"{where}: {e}") from e


def read_config(path: str | Path) -> Config:
    """the config in the TOML file at path (RefusedError if it cannot be read)"""
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise RefusedError(f"{path}: {e}") from e


def refuse(cluster: Cluster, holds: int | None = None) -> None:
    """RefusedError, with why, if cluster cannot come up now, or must not: by what its nodes hold at the most (holds,
    bytes; None: all that they are let), against what the host has available"""
    if os.geteuid() != 0:
        raise RefusedError("needs root: run it with docker exec -u root oldnet ...")
    if not cgroup.is_ready():
        raise RefusedError("cgroup controllers are not delegated: run cginit --test 30 first")
    names, stored = netns.existing(), storage.mounted()
    if names or stored or ACTIVE.exists():
        raise RefusedError(
            f"already up ({len(names)} namespaces{f', {len(stored)} storages' if stored else ''}"
            f"{', ' + str(ACTIVE) if ACTIVE.exists() else ''}): run down first"
        )
    taken = rdt.existing([g.name for g in cluster.rdt])
    if taken:
        raise RefusedError(
            f"resctrl groups {', '.join(taken)} exist (left over, or another OldNet's on this host): "
            f"run down first if they are ours"
        )
    if holds is None:
        holds = sum(n.memory + (cluster.storage.each if cluster.storage else 0) for n in cluster.nodes)
    if short := find_shortfall(holds, available_memory()):
        raise RefusedError(short)


def tell_why(watch: Watch, log: Callable[[str], object]) -> None:
    """if the guard ended the bring-up, why, to log and on stderr"""
    if why := watch.why():
        log(f"ended by its guard: {why}")
        print(f"emulator: ended by its guard: {why}", file=sys.stderr, flush=True)


def up(
    cluster: Cluster,
    config: str | Path,
    log: Callable[[str], object] = print,
    holds: int | None = None,
    record: Path | None = None,
) -> Emulation:
    """Bring up cluster, laid out from the config recorded at path config: its guard, then namespaces, links, shaping,
    cgroups, burners with [emulation] burn, resctrl groups with rdt. Returns the bring-up (its state also in
    runs/emulator-up/active.json and runs/emulator-up/<name>/state.json). Refused before anything is made if it
    cannot (refuse()) or its guard is not ready; a failure while bringing up takes down what was made, then goes on.
    log: where its lines go. record: the file that gets the guard's log if it fails"""
    refuse(cluster, holds)
    launch.need()
    run_dir = runs_dir(STATE / cluster.name)
    made: list[str] = []  # the resctrl groups made, the only ones a failed bring-up removes
    burners = []
    try:
        watch = Watch([g.name for g in cluster.rdt])
    except NotReadyError as e:
        raise RefusedError(str(e)) from e
    with deferred_signals():
        t0 = time.monotonic()
        try:
            netns.up(cluster)
            t1 = time.monotonic()
            netns.shape(cluster)
            t2 = time.monotonic()
            cgroup.create(cluster)
            storage.mount(cluster)
            if cluster.burn:
                burners += launch.burners_on(cluster.burn)
            if cluster.rdt:
                rdt.create(cluster.rdt, made)
            t3 = time.monotonic()
            state = State(
                config=str(Path(config).resolve()),
                run_dir=str(run_dir),
                started=time.strftime("%Y-%m-%d %H:%M:%S"),
                timing_s={"netns": round(t1 - t0, 3), "shape": round(t2 - t1, 3), "cgroup": round(t3 - t2, 3)},
                cluster=cluster,
            )
            state.write(run_dir / "state.json")
            (run_dir / "hosts.tsv").write_text("".join(f"{n.id}\t{n.ns}\t{n.ip}\t{n.cpus}\n" for n in cluster.nodes))
            state.write(ACTIVE)
        except BaseException as e:
            log(f"bring-up failed ({type(e).__name__}: {str(e).strip()[:500]}), taking down what was made")
            gone, left = take_down(made, burners)
            log(describe_removed(gone, left))
            if not left:
                ACTIVE.unlink(missing_ok=True)
            tell_why(watch, log)
            watch.end(record)
            raise
    give_back(run_dir, ACTIVE)
    besides = f", a burner on each of {len(cluster.burn)} CPUs" if cluster.burn else ""
    if cluster.storage:
        besides += (
            f", a storage each in memory ({cluster.storage.each / 2**20:g} MiB at most, counted in the "
            f"node's cgroup beside its memory)"
        )
    log(
        f"{cluster.name}: {len(cluster.nodes)} nodes up in {t3 - t0:.2f} s "
        f"(namespaces {t1 - t0:.2f} s, shaping {t2 - t1:.2f} s, cgroups {t3 - t2:.2f} s){besides}; "
        f"addresses in {run_dir}/hosts.tsv"
    )
    return Emulation(cluster, run_dir, burners, watch)


def down(log: Callable[[str], object] = print, burners: Iterable[subprocess.Popen[bytes]] = ()) -> dict[str, int]:
    """Kill what runs in the nodes and the burners, and remove the node cgroups, the nodes' storages, the resctrl groups
    the state names (every one of OldNet's name when there is no state) and the namespaces; active.json once nothing is
    left. burners: those that this process started, reaped. Returns {what: how many removed}; NotDownError, after all of
    that, if something is left."""
    with deferred_signals():
        try:
            state = read_state() if ACTIVE.exists() else None
        except OSError, ValueError, TypeError, KeyError:
            state = None
        if state is not None:
            groups = [g.name for g in state.cluster.rdt]
        else:
            groups = None
            leftovers = rdt.existing()
            if leftovers:
                log(f"no state ({ACTIVE}): removing every resctrl group of OldNet's name: {', '.join(leftovers)}")
        gone, left = take_down(groups, list(burners))
        if not left:
            ACTIVE.unlink(missing_ok=True)
    log(describe_removed(gone))
    if left:
        raise NotDownError("not removed: " + "; ".join(left) + f" ({ACTIVE} kept: run down again)")
    return gone


@contextmanager
def emulated(
    t: ExperimentRecord, cfg: Config | str | Path, log: Callable[[str], object] | None = None, holds: int | None = None
) -> Iterator[Emulation]:
    """Bring up cfg (a dict, recorded next to the results as TOML, or a config path) in this process for the block, and
    bring it down however the block ends; neither is cut short by a signal. Yields the bring-up (Emulation). log: where
    the emulator's lines go (none by default). holds: what the nodes hold at the most, bytes, if less than they are let
    (refuse()). Something the teardown could not remove is printed, and raised (NotDownError) unless the block is
    already ending on an error; a block that the guard ended (it sends SIGTERM, having freed the host) says why, there
    and on stderr. The guard's log is kept as guard.log beside the results."""
    if isinstance(cfg, dict):
        path = t.out / f"{cfg['name']}.toml"
        path.write_text(to_toml(cfg))
    else:
        path = Path(cfg)
        cfg = read_config(path)
    say = log or (lambda s: None)
    cluster, record, emu = cluster_of(cfg, path), t.out / "guard.log", None
    try:
        with deferred_signals():
            emu = up(cluster, path, say, holds, record)
        yield emu
    except BaseException:
        if emu is not None:
            tell_why(emu.watch, say)
            _down(say, emu, raising=False)
        raise
    else:
        _down(say, emu, raising=True)
    finally:
        if emu is not None:
            emu.watch.end(record)


def _down(log: Callable[[str], object], emu: Emulation, raising: bool) -> None:
    try:
        down(log, emu.burners)
    except NotDownError as e:
        print(f"emulator: {e}", file=sys.stderr, flush=True)
        if raising:
            raise


def needs_root_and_nothing_up(prog: str) -> None:
    need_root(prog)
    if ACTIVE.exists():
        sys.exit(f"{prog}: something is up: run `uv run -m emulator down` first")
