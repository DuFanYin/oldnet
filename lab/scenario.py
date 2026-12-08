"""Scenarios: what a run needs and what goes wrong while it generates, and when (docs/lab.md,
Faults). A scenario is a TOML file (configs/scenarios/<group>/<name>.toml):

  description = "the owner (seat 0's primary) dies while decoding: a copy takes over"

  [run]                 # lab/run.py's options by their long names, - as _ (true: a flag)
  local = 8
  split_layers = 2
  copies = 2
  check = true

  client = 5            # emulated runs: the node the client runs in (default: one the faults leave alone)
  converge = 1.0        # seconds (wall) the switches take to route around a change

  faults = [            # seconds of wall clock after the client starts
    { at = 2.0, kill = 3 },                    # node 3's power off: its processes killed
    { at = 2.0, cut = 3 },                     # cut off: its link down (local: stopped), no FIN, nothing
    { at = 6.0, heal = 3 },                    # back (link up; local: continued)
    { at = 2.0, stop = 3, seconds = 0.5 },     # stopped for 0.5 s, then on (slow, not dead)
    { at = 2.0, kill_leaf = 1 },               # every node under access switch 1 killed
    { at = 2.0, kill_switch = "spine0" },      # every port of a switch down (emulated; leaf<k>, spine<k>,
    { at = 4.0, heal_switch = "spine0" },      #   core as sim/network.py names them) ... and up again
    { at = 2.0, cut_link = ["leaf0", "leaf1"] },   # the link between two switches down ... and up again
    { at = 4.0, heal_link = ["leaf0", "leaf1"] },
  ]

  [chaos]               # faults at random, drawn once the run's size is known, the same for the same seed
  seed = 1
  every = 4             # from 2 s to `until`, a fault about every `every` s (evenly in [0.5, 1.5] x every)
  until = 60
  kills = 2             # at most this many kills, of nodes of different seats
  kinds = ["kill", "cut", "stop"]   # also "switch"; a cut is healed after 1-4 s, a stop lasts 0.1-2.5 s,
                                    # an access switch is down for 1-4 s; never two at once on one node

sim/faults.py makes the faults on emulated nodes and their network (how switches route around a
change); Local here on node processes in the container. lab/run.py --scenario FILE runs one; --fault
"at 2 kill 3" (repeatable) adds a fault from the command line.
"""
import os
import signal
import threading
import time
import tomllib
from dataclasses import dataclass, field

from sim.faults import CONVERGE_S

ACTIONS = {"kill": 1, "cut": 1, "heal": 1, "stop": 2, "kill-leaf": 1,
           "kill-switch": 1, "heal-switch": 1, "cut-link": 2, "heal-link": 2}
SWITCH_ACTIONS = ("kill-switch", "heal-switch", "cut-link", "heal-link")


@dataclass
class Fault:
    at: float
    action: str
    args: tuple


@dataclass
class Scenario:
    faults: list = field(default_factory=list)
    client: int = None
    converge: float = CONVERGE_S
    chaos: dict = None          # chaos()'s parameters, if any
    run: dict = field(default_factory=dict)     # lab/run.py's options
    description: str = ""

    def switches(self):
        """whether it touches switches or links (an emulated network's)"""
        return any(f.action in SWITCH_ACTIONS for f in self.faults) or \
            (self.chaos is not None and "switch" in self.chaos["kinds"])


CHAOS_KINDS = ("kill", "cut", "stop", "switch")


def chaos(p, n, S, leaves, avoid=()):
    """the faults of a "chaos" line (p: its parameters) for n nodes of S seats (node i starts in
    seat i mod S), leaves: each node's access switch; avoid: nodes never touched (the client's)"""
    import random
    rng = random.Random(p["seed"])
    busy = {}                   # node -> until when it is cut or stopped
    killed, seats_killed, out = set(), set(), []
    sw_busy = 0.0
    t = 2.0
    n_leaves = len(set(leaves))
    while True:
        t += rng.uniform(0.5, 1.5) * p["every"]
        if t > p["until"]:
            break
        kinds = [k for k in p["kinds"] if k != "kill" or len(killed) < p["kills"]]
        if "switch" in kinds and (n_leaves < 2 or t < sw_busy):
            kinds.remove("switch")
        kind = rng.choice(kinds)
        if kind == "switch":
            leaf = rng.randrange(n_leaves)
            if any(leaves[m] == leaf and busy.get(m, 0) > t for m in range(n)) or \
                    any(leaves[m] == leaf for m in avoid):
                continue
            up = t + rng.uniform(1, 4)
            out += [Fault(t, "kill-switch", (f"leaf{leaf}",)), Fault(up, "heal-switch", (f"leaf{leaf}",))]
            for m in range(n):
                if leaves[m] == leaf:
                    busy[m] = up + 1
            sw_busy = up + 1
            continue
        free = [m for m in range(n) if m not in killed and m not in avoid and busy.get(m, 0) < t and
                (kind != "kill" or m % S not in seats_killed)]
        if not free:
            continue
        m = rng.choice(free)
        if kind == "kill":
            killed.add(m)
            seats_killed.add(m % S)
            out.append(Fault(t, "kill", (m,)))
        elif kind == "cut":
            up = t + rng.uniform(1, 4)
            out += [Fault(t, "cut", (m,)), Fault(up, "heal", (m,))]
            busy[m] = up + 1
        else:
            d = rng.uniform(0.1, 2.5)
            out.append(Fault(t, "stop", (m, d)))
            busy[m] = t + d + 1
    return sorted(out, key=lambda f: f.at)


def fault_of(d, where):
    """a Fault from a scenario's table: at, one action and its arguments"""
    acts = [k for k in d if k.replace("_", "-") in ACTIONS]
    extra = set(d) - {"at", "seconds", *acts}
    if "at" not in d or len(acts) != 1 or extra:
        raise ValueError(f"{where}: {d} (at, one of {', '.join(a.replace('-', '_') for a in ACTIONS)}; "
                         "seconds with stop)")
    act, v = acts[0].replace("_", "-"), d[acts[0]]
    if act in ("cut-link", "heal-link"):
        args = tuple(v)
    elif act in SWITCH_ACTIONS:
        args = (v,)
    elif act == "stop":
        if "seconds" not in d:
            raise ValueError(f"{where}: {d} (stop needs seconds)")
        args = (int(v), float(d["seconds"]))
    else:
        args = (int(v),)
    if len(args) != ACTIONS[act] or "seconds" in d and act != "stop":
        raise ValueError(f"{where}: {d}")
    return Fault(float(d["at"]), act, args)


def load(path):
    """the Scenario of a TOML file"""
    with open(path, "rb") as fh:
        d = tomllib.load(fh)
    where = str(path)
    unknown = set(d) - {"description", "run", "client", "converge", "faults", "chaos"}
    if unknown:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    sc = Scenario(faults=sorted((fault_of(f, where) for f in d.get("faults", [])), key=lambda f: f.at),
                  client=d.get("client"), converge=float(d.get("converge", CONVERGE_S)),
                  run=d.get("run", {}), description=" ".join(d.get("description", "").split()))
    if "chaos" in d:
        c = d["chaos"]
        sc.chaos = {"seed": int(c.get("seed", 1)), "every": float(c.get("every", 4)),
                    "until": float(c.get("until", 60)), "kills": int(c.get("kills", 0)),
                    "kinds": list(c.get("kinds", ["cut", "stop"]))}
        if set(c) - {"seed", "every", "until", "kills", "kinds"} or \
                any(k not in CHAOS_KINDS for k in sc.chaos["kinds"]):
            raise ValueError(f"{where}: [chaos] {c} (seed, every, until, kills, kinds of {', '.join(CHAOS_KINDS)})")
    return sc


def run_args(run):
    """a scenario's [run] table as lab/run.py's command line"""
    out = []
    for k, v in run.items():
        opt = "--" + k.replace("_", "-")
        if v is True:
            out.append(opt)
        elif v is not False:
            out += [opt, str(v)]
    return out


def parse_fault(line):
    """a Fault from the command line: at <s> kill|cut|heal <node>, at <s> stop <node> <s>, at <s>
    kill-leaf <leaf>, at <s> kill-switch|heal-switch <switch>, at <s> cut-link|heal-link <a> <b>"""
    w = line.split()
    if len(w) < 3 or w[0] != "at" or w[2] not in ACTIONS or len(w) != 3 + ACTIONS[w[2]]:
        raise ValueError(f"--fault {line!r} (at <s> kill|cut|heal <node>, at <s> stop <node> <s>, at <s> kill-leaf "
                         "<leaf>, at <s> kill-switch|heal-switch <switch>, at <s> cut-link|heal-link <a> <b>)")
    args = tuple(w[3:]) if w[2] in SWITCH_ACTIONS else (int(w[3]),) + tuple(float(x) for x in w[4:])
    return Fault(float(w[1]), w[2], args)


def leaf_of_switch(name):
    """an access switch's number, or None (a spine, the core)"""
    return int(name[4:]) if name.startswith("leaf") and name[4:].isdigit() else None


def nodes_hit(faults, leaves):
    """every node a scenario kills or cuts (leaves: node -> access switch)"""
    hit = set()
    for f in faults:
        if f.action in ("kill", "cut", "stop"):
            hit.add(f.args[0])
        elif f.action == "kill-leaf":
            hit.update(n for n, lf in enumerate(leaves) if lf == f.args[0])
        elif f.action == "kill-switch" and leaf_of_switch(f.args[0]) is not None:
            hit.update(n for n, lf in enumerate(leaves) if lf == leaf_of_switch(f.args[0]))
    return hit


class Local:
    """faults on node processes in the container (lab.run --local)"""

    def __init__(self, procs):
        self.procs = procs

    def kill(self, n):
        os.kill(self.procs[n].pid, signal.SIGKILL)

    def cut(self, n):
        os.kill(self.procs[n].pid, signal.SIGSTOP)

    def heal(self, n):
        os.kill(self.procs[n].pid, signal.SIGCONT)

    def finish(self, n):
        if self.procs[n].poll() is None:
            os.kill(self.procs[n].pid, signal.SIGKILL)


class Injector:
    """runs a scenario on a thread from t0 (time.monotonic()); log(str) records each fault"""

    def __init__(self, faults, how, leaves, log):
        self.faults, self.how, self.leaves, self.log = faults, how, leaves, log
        self.done = []          # (wall s after t0, action, node or switch or "a-b")
        self.cut = set()        # nodes cut off and not healed
        self.hit = set()        # nodes killed or cut off (an access switch down: its nodes)
        self.healed = set()     # nodes cut off and back

    def start(self, t0):
        self.t0 = t0
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def act(self, action, n):
        getattr(self.how, action)(n)
        t = time.monotonic() - self.t0
        self.done.append((round(t, 3), action, n))
        self.log(f"fault: {action} node {n} at {t:.2f} s (wall)")
        if action in ("kill", "cut"):
            self.hit.add(n)
        elif action == "heal":
            self.healed.add(n)

    def act_net(self, action, args):
        up = action.startswith("heal")
        if action.endswith("switch"):
            self.how.switch(args[0], up)
            what = args[0]
            lf = leaf_of_switch(args[0])
            nodes = {n for n, x in enumerate(self.leaves) if x == lf} if lf is not None else set()
            if up:
                self.cut -= nodes
                self.healed |= nodes
            else:
                self.cut |= nodes
                self.hit |= nodes
        else:
            self.how.link(args[0], args[1], up)
            what = f"{args[0]}-{args[1]}"
        t = time.monotonic() - self.t0
        self.done.append((round(t, 3), action, what))
        self.log(f"fault: {action} {' '.join(args)} at {t:.2f} s (wall)")

    def run(self):
        for f in self.faults:
            time.sleep(max(0.0, self.t0 + f.at - time.monotonic()))
            n = f.args[0]
            if f.action in SWITCH_ACTIONS:
                self.act_net(f.action, f.args)
            elif f.action == "kill-leaf":
                for m, lf in enumerate(self.leaves):
                    if lf == n:
                        self.act("kill", m)
            elif f.action == "stop":
                self.act("cut", n)
                time.sleep(f.args[1])
                self.act("heal", n)
            else:
                self.act(f.action, n)
                if f.action == "cut":
                    self.cut.add(n)
                elif f.action == "heal":
                    self.cut.discard(n)

    def finish(self):
        """nodes still cut off never hear the end: stop them"""
        for n in self.cut:
            self.how.finish(n)
        if hasattr(self.how, "stop_timers"):
            self.how.stop_timers()
