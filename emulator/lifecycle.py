"""Bringing the emulator up and down in the calling process: the work of `uv run -m emulator up` and `down`, and of
the experiments, which bring a config up for a block and run programs in its nodes (emulated(); run as root).

up() takes a cluster laid out from its config (emulator/config.py, build) and makes it on the host: the namespaces
and links (emulator/netns.py), their shaping, the nodes' cgroups (emulator/cgroup.py) and storage
(emulator/storage.py), the burners (emulator/launch.py), the resctrl groups (emulator/rdt.py), and the state files;
it returns the bring-up (Emulation), which runs programs in its nodes. Neither up nor down is cut short by Ctrl-C,
SIGTERM or SIGHUP: they are deferred until it is over (common/signals.py), and then act. A bring-up that fails,
whatever the error, is taken down again before the error goes on. `down` goes on past what it cannot remove (a node
cgroup whose processes do not die), removes everything else, and says what is left (NotDownError); active.json stays
until everything is gone, so that a later `down` finds the rest.
"""
import json
import os
import subprocess
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

from common import ROOT
from common.record import give_back, runs_dir
from common.signals import deferred_signals
from emulator import ACTIVE, STATE, cgroup, host, launch, need_root, netns, rdt, storage, system_link
from emulator import config as configmod
from emulator.noise import HostNoise
from emulator.watch import why_of


class RefusedError(RuntimeError):
    """the emulator cannot come up: not root, no delegated cgroups, a bad config, or something is up already"""


class NotDownError(RuntimeError):
    """down removed all it could, and this is left"""


class Emulation:
    """A bring-up: its cluster (the layout, emulator/config.py's build()), its state (state.json: the config it came
    from, its directory, when it came up, the cluster), its directory under runs/emulator-up/, and the burners this
    process started (reaped once down has killed them). Runs programs in its nodes."""

    def __init__(self, state, burners):
        self.state, self.cluster, self.run_dir, self.burners = state, state["cluster"], Path(state["run_dir"]), burners

    def argv(self, n, cmd):
        """argv that runs cmd in node n (one of the cluster's nodes)"""
        return launch.argv(self.cluster, n, cmd)

    def spawn(self, t, node_id, cmd, tag):
        """Start cmd in a node (its namespace, cgroup and CPUs); output to <tag>.n<id>.out in t's directory."""
        out = t.out / f"{tag}.n{node_id}.out"
        with open(out, "w") as f:
            p = subprocess.Popen(self.argv(self.cluster["nodes"][node_id], cmd), stdout=f, stderr=subprocess.STDOUT)
        p.out_path = out
        return p

    def run_nodes(self, t, cmds, tag, parse=True):
        """Run cmds {id: argv} in their nodes at once, recording the host noise meanwhile (in t.noise)."""
        with HostNoise(t.noise, self.cluster, tag):
            return collect({i: self.spawn(t, i, c, tag) for i, c in cmds.items()}, parse)


def collect(procs, parse=True):
    """{id: Popen} -> {id: last output line as JSON (or the whole output)}; every node must exit 0."""
    res = {}
    for i, p in procs.items():
        rc = p.wait()
        text = p.out_path.read_text()
        if rc != 0:
            raise RuntimeError(f"node {i} exited {launch.exit_code(rc)}:\n{text[-2000:]}")
        res[i] = json.loads(text.strip().splitlines()[-1]) if parse else text
    return res


def layout(cfg, where):
    """cfg's cluster on this host (emulator/config.py, build; RefusedError, saying where it is from, if it does not
    fit)"""
    try:
        return configmod.build(cfg, *host.facts(), system_link())
    except (configmod.ConfigError, OSError) as e:
        raise RefusedError(f"{where}: {e}") from e


def read_config(path):
    """the config in the TOML file at path (RefusedError if it cannot be read)"""
    try:
        with open(path, "rb") as f:
            return tomllib.load(f)
    except OSError as e:
        raise RefusedError(f"{path}: {e}") from e


def up(cluster, config, log=print):
    """Bring up cluster, laid out from the config recorded at path config: namespaces, links, shaping, cgroups,
    burners with [emulation] burn, resctrl groups with rdt. Returns the bring-up (its state also in
    runs/emulator-up/active.json and runs/emulator-up/<name>/state.json). Refused before anything is made if it
    cannot; a failure while bringing up takes down what was made, then goes on. log: where its lines go."""
    if os.geteuid() != 0:
        raise RefusedError("needs root: run it with docker exec -u root oldnet ...")
    if not cgroup.is_ready():
        raise RefusedError("cgroup controllers are not delegated: run cginit --test 30 first")
    names, stored = netns.existing(), storage.mounted()
    if names or stored or ACTIVE.exists():
        raise RefusedError(f"already up ({len(names)} namespaces{f', {len(stored)} storages' if stored else ''}"
                           f"{', ' + str(ACTIVE) if ACTIVE.exists() else ''}): run down first")
    taken = rdt.existing([g["name"] for g in cluster["rdt"]["groups"]]) if cluster.get("rdt") else []
    if taken:
        raise RefusedError(f"resctrl groups {', '.join(taken)} exist (left over, or another OldNet's on this host): "
                           f"run down first if they are ours")
    launch.need()
    run_dir = runs_dir(STATE / cluster["name"])
    made = []           # the resctrl groups made, the only ones a failed bring-up removes
    burners = []
    with deferred_signals():
        t0 = time.monotonic()
        try:
            netns.up(cluster)
            t1 = time.monotonic()
            netns.shape(cluster)
            t2 = time.monotonic()
            cgroup.create(cluster)
            storage.mount(cluster)
            if cluster.get("burn"):
                burners += launch.burners_on(cluster["burn"])
            if cluster.get("rdt"):
                rdt.create(cluster, made)
            t3 = time.monotonic()
            state = {"config": str(Path(config).resolve()), "run_dir": str(run_dir),
                     "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "timing_s": {"netns": round(t1 - t0, 3), "shape": round(t2 - t1, 3), "cgroup": round(t3 - t2, 3)},
                     "cluster": cluster}
            (run_dir / "state.json").write_text(json.dumps(state, indent=1))
            (run_dir / "hosts.tsv").write_text(
                "".join(f"{n['id']}\t{n['ns']}\t{n['ip']}\t{n['cpus']}\n" for n in cluster["nodes"]))
            ACTIVE.write_text(json.dumps(state, indent=1))
        except BaseException as e:
            log(f"bring-up failed ({type(e).__name__}: {str(e).strip()[:500]}), taking down what was made")
            gone, left = _take_down(made, burners)
            log(_removed(gone) + (f"; left: {'; '.join(left)}" if left else ""))
            if ACTIVE.exists() and not left:
                ACTIVE.unlink()
            raise
    give_back(run_dir, ACTIVE)
    burn = f", a burner on each of {len(cluster['burn'])} CPUs" if cluster.get("burn") else ""
    if cluster.get("storage"):
        burn += (f", a storage each in memory ({cluster['storage']['each'] / 2**20:g} MiB at most, counted in the "
                 f"node's cgroup beside its memory)")
    log(f"{cluster['name']}: {len(cluster['nodes'])} nodes up in {t3 - t0:.2f} s "
        f"(namespaces {t1 - t0:.2f} s, shaping {t2 - t1:.2f} s, cgroups {t3 - t2:.2f} s){burn}; "
        f"addresses in {run_dir}/hosts.tsv")
    return Emulation(state, burners)


def down(log=print, burners=()):
    """Kill what runs in the nodes and the burners, remove the node cgroups, the nodes' storages, the resctrl groups
    the state names
    (every oldnet-g<k> when there is no state, and it says so) and the namespaces, by name; active.json once
    nothing is left. burners: the burners this process started, reaped. Returns {what: how many removed};
    NotDownError, after all of that, if something is left."""
    with deferred_signals():
        try:
            state = json.loads(ACTIVE.read_text()) if ACTIVE.exists() else None
        except (OSError, ValueError):
            state = None
        if state is not None:
            groups = [g["name"] for g in (state["cluster"].get("rdt") or {}).get("groups", [])]
        else:
            groups = None
            leftovers = rdt.existing()
            if leftovers:
                log(f"no state ({ACTIVE}): removing every resctrl group of OldNet's name: {', '.join(leftovers)}")
        gone, left = _take_down(groups, list(burners))
        if not left and ACTIVE.exists():
            ACTIVE.unlink()
    log(_removed(gone))
    if left:
        raise NotDownError("not removed: " + "; ".join(left) + f" ({ACTIVE} kept: run down again)")
    return gone


def _take_down(groups, burners):
    """everything of the emulator's, each step whatever the others left: what runs in the nodes and the burners
    (killed) and their cgroups, the nodes' storages, the resctrl groups named (None: all of OldNet's name), the
    namespaces; the burners this process started reaped"""
    gone, left = {}, []
    gone["node cgroups"], more = cgroup.destroy()
    left += more
    try:
        stored, more = storage.unmount()
        if stored:
            gone["storages"] = stored
        left += more
    except OSError as e:
        left.append(f"storages ({e})")
    while burners:                  # killed with their cgroups: reaped
        p = burners.pop()
        if p.poll() is None:
            try:
                p.wait(timeout=1)
            except subprocess.TimeoutExpired:       # left to init
                pass
    try:
        gone["resctrl groups"], more = rdt.destroy(groups)
        left += more
    except OSError as e:
        left.append(f"resctrl groups ({e})")
    try:
        gone["namespaces (the nodes and the router)"], more = netns.down()
        left += more
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        left.append(f"namespaces ({str(e).strip()[:300]})")
    return gone, left


def _removed(gone):
    return "removed " + ", ".join(f"{n} {what}" for what, n in gone.items())


class Watch:
    """The watchdog of a bring-up (emulator/watch.py): a process of its own, started before anything is made, that
    takes down what the emulator made when the host is in trouble, and when this process is gone however it went.
    RefusedError unless it says it is ready."""

    def __init__(self):
        self.p = subprocess.Popen([sys.executable, "-m", "emulator.watch"], cwd=ROOT, stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, process_group=0)
        said = self.p.stdout.readline().decode().strip()
        if said != "ready":
            self.end()
            raise RefusedError(f"the emulator's watchdog is not ready: {said or 'it ended'}")

    def why(self):
        """why it ended this process's run, if it did"""
        try:
            return why_of(os.getpid()).read_text().strip() or None
        except OSError:
            return None

    def end(self):
        """its end, waited for: it first removes what is left of the emulator's, which must not meet the next
        bring-up's"""
        self.p.stdin.close()
        try:
            self.p.wait(timeout=300)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()


@contextmanager
def emulated(t, cfg, log=None):
    """Bring up cfg (a dict, recorded next to the results as TOML, or a config path) in this process for the block,
    its watchdog first (Watch), and bring it down however the block ends; neither is cut short by a signal. Yields
    the bring-up (Emulation). log: where the emulator's lines go (none by default). Something the teardown could not
    remove is printed, and raised (NotDownError) unless the block is already ending on an error; a block the watchdog
    ended (it sends SIGTERM, having taken the emulator down) says why, there and on stderr."""
    if isinstance(cfg, dict):
        path = t.out / f"{cfg['name']}.toml"
        path.write_text(configmod.to_toml(cfg))
    else:
        path = Path(cfg)
        cfg = read_config(path)
    say = log or (lambda s: None)
    cluster = layout(cfg, path)
    watch, emu = Watch(), None
    try:
        try:
            with deferred_signals():
                emu = up(cluster, path, say)
            yield emu
        except BaseException:
            why = watch.why()
            if why:
                say(f"ended by the watchdog: {why}")
                print(f"emulator: ended by its watchdog: {why}", file=sys.stderr, flush=True)
            if emu is not None:
                _down(say, emu, raising=False)
            raise
        if emu is not None:
            _down(say, emu, raising=True)
    finally:
        watch.end()


def _down(log, emu, raising):
    try:
        down(log, emu.burners)
    except NotDownError as e:
        print(f"emulator: {e}", file=sys.stderr, flush=True)
        if raising:
            raise


def needs_root_and_nothing_up(prog):
    need_root(prog)
    if ACTIVE.exists():
        sys.exit(f"{prog}: something is up: run `uv run -m emulator down` first")
