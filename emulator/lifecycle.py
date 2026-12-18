"""Bringing the emulator up and down in the calling process: the work of `uv run -m emulator up` and `down`, and
of emulator.harness.up for the experiments (run as root).

Neither is cut short by Ctrl-C, SIGTERM or SIGHUP: they are held back until it is over (emulator.signals.held),
and then act. A bring-up that fails, whatever the error, is taken down again before the error goes on. `down`
goes on past what it cannot remove (a node cgroup whose processes do not die), removes everything else, and
says what is left (NotDownError); active.json stays until everything is gone, so that a later `down` finds the rest.
"""
import json
import os
import subprocess
import time
from pathlib import Path

from emulator import ACTIVE, STATE, cgroup, give_back, launch, netem, netns, rdt, runs_dir
from emulator import config as configmod
from emulator import cpus as cpumod
from emulator.signals import held
from emulator.stats import parse_list

_burners = []           # the burners this process started: reaped once down has killed them


class RefusedError(RuntimeError):
    """the emulator cannot come up: not root, no delegated cgroups, a bad config, or something is up already"""


class NotDownError(RuntimeError):
    """down removed all it could, and this is left"""


def load_cluster(path):
    """a config's nodes, network and CPUs against the container's CPUs and memory (RefusedError if it does not fit)"""
    cpus_s, mem = cgroup.limits()
    allowed = parse_list(cpus_s)
    try:
        return configmod.load(path, {"cpus": allowed, "memory": mem}, cpumod.ccd_and_core_of(allowed))
    except (configmod.ConfigError, OSError) as e:
        raise RefusedError(f"{path}: {e}") from e


def cluster_of(cfg):
    """load_cluster() of a config given as a dict, nothing brought up: where its nodes would go"""
    cpus_s, mem = cgroup.limits()
    allowed = parse_list(cpus_s)
    try:
        return configmod.build(cfg, {"cpus": allowed, "memory": mem}, cpumod.ccd_and_core_of(allowed))
    except (configmod.ConfigError, OSError) as e:
        raise RefusedError(f"{cfg.get('name')}: {e}") from e


def up(config, log=print):
    """Bring up the config at path config: namespaces, links, bridges, routes, shaping, cgroups, burners with
    [emulation] burn, resctrl groups with rdt. Returns the state (also in runs/emulator-up/active.json and
    runs/emulator-up/<name>/state.json). Refused before anything is made if it cannot; a failure while
    bringing up takes down what was made, then goes on. log: where its lines go."""
    if os.geteuid() != 0:
        raise RefusedError("needs root: run it with docker exec -u root oldnet ...")
    if not cgroup.is_ready():
        raise RefusedError("cgroup controllers are not delegated: run cginit --test 30 first")
    cluster = load_cluster(config)
    for w in cluster["warnings"]:
        log(f"warning: {w}")
    names = netns.existing()
    if names or ACTIVE.exists():
        raise RefusedError(f"already up ({len(names)} namespaces{', ' + str(ACTIVE) if ACTIVE.exists() else ''}): "
                      f"run down first")
    taken = rdt.existing([g["name"] for g in cluster["rdt"]["groups"]]) if cluster.get("rdt") else []
    if taken:
        raise RefusedError(f"resctrl groups {', '.join(taken)} exist (left over, or another OldNet's on this host): "
                      f"run down first if they are ours")
    launch.need()
    run_dir = runs_dir(STATE / cluster["name"])
    made = []           # the resctrl groups made, the only ones a failed bring-up removes
    with held():
        t0 = time.monotonic()
        try:
            netns.up(cluster)
            t1 = time.monotonic()
            netem.apply(cluster)
            t2 = time.monotonic()
            cgroup.create(cluster)
            if cluster.get("burn"):
                _burners.extend(cgroup.burners_on(cluster["burn"], launch.LAUNCH, launch.BURN))
            if cluster.get("rdt"):
                rdt.create(cluster, made)
            t3 = time.monotonic()
            state = {"config": str(Path(config).resolve()), "run_dir": str(run_dir),
                     "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "timing_s": {"netns": round(t1 - t0, 3), "shape": round(t2 - t1, 3), "cgroup": round(t3 - t2, 3)},
                     "cluster": cluster}
            (run_dir / "state.json").write_text(json.dumps(state, indent=1))
            (run_dir / "hosts.tsv").write_text(
                "".join(f"{n['id']}\t{n['ns']}\t{n['ip']}\t{n['leaf']}\t{n['cpus']}\n" for n in cluster["nodes"]))
            ACTIVE.write_text(json.dumps(state, indent=1))
        except BaseException as e:
            log(f"bring-up failed ({type(e).__name__}: {str(e).strip()[:500]}), taking down what was made")
            gone, left = _take_down(made)
            log(_removed(gone) + (f"; left: {'; '.join(left)}" if left else ""))
            if ACTIVE.exists() and not left:
                ACTIVE.unlink()
            raise
    give_back(run_dir, ACTIVE)
    burn = f", a burner on each of {len(cluster['burn'])} CPUs" if cluster.get("burn") else ""
    log(f"{cluster['name']}: {len(cluster['nodes'])} nodes up in {t3 - t0:.2f} s "
        f"(namespaces {t1 - t0:.2f} s, shaping {t2 - t1:.2f} s, cgroups {t3 - t2:.2f} s){burn}; "
        f"addresses in {run_dir}/hosts.tsv")
    return state


def down(log=print):
    """Kill what runs in the nodes and the burners, remove the node cgroups, the resctrl groups the state names
    (every oldnet-g<k> when there is no state, and it says so) and the namespaces, by name; active.json once
    nothing is left. Returns {what: how many removed}; NotDownError, after all of that, if something is left."""
    with held():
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
        gone, left = _take_down(groups)
        if not left and ACTIVE.exists():
            ACTIVE.unlink()
    log(_removed(gone))
    if left:
        raise NotDownError("not removed: " + "; ".join(left) + f" ({ACTIVE} kept: run down again)")
    return gone


def _take_down(groups):
    """everything of the emulator's, each step whatever the others left: what runs in the nodes and the burners
    (killed) and their cgroups, the resctrl groups named (None: all of OldNet's name), the namespaces"""
    gone, left = {}, []
    gone["node cgroups"], more = cgroup.destroy()
    left += more
    while _burners:                 # killed with their cgroups: reaped
        p = _burners.pop()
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
        gone["namespaces (nodes and switches)"], more = netns.down()
        left += more
    except (RuntimeError, OSError, subprocess.CalledProcessError) as e:
        left.append(f"namespaces ({str(e).strip()[:300]})")
    return gone, left


def _removed(gone):
    return "removed " + ", ".join(f"{n} {what}" for what, n in gone.items())
