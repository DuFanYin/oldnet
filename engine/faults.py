"""Faults injected while a run generates, from a scenario (the design notes, 12.13).

A scenario is lines of "at <seconds> <action> <args>", seconds of wall clock after the client starts;
"#" starts a comment, and "client <node>" (emulated runs) names the node the client runs in (one
the scenario leaves alone; default node 0):

  at 2.0 kill 3          node 3's power off: its processes killed, the kernel closes its connections
  at 2.0 cut 3           node 3 cut off: its link down (local: the process stopped), no FIN, nothing
  at 6.0 heal 3          a node cut off comes back (link up; local: the process continued)
  at 2.0 stop 3 0.5      node 3 stopped for 0.5 s, then goes on (a slow node, not a dead one)
  at 2.0 kill-leaf 1     every node under access switch 1 killed

Switches and the links between them (emulated runs only; names as sim/network.py gives them:
leaf<k>, spine<k>, core):

  at 2.0 kill-switch spine0      every port of the switch down (an access switch: its nodes cut off)
  at 4.0 heal-switch spine0      ... and up again
  at 2.0 cut-link leaf0 leaf1    the fabric link between two switches down
  at 4.0 heal-link leaf0 leaf1   ... and up again
  converge 1.0                   seconds (wall) the switches take to route around a change

Faults at random (the design notes, section 14), drawn once the run's size is known
(chaos()), the same for the same seed:

  chaos seed 1 every 4 until 60 kills 2 kinds kill,cut,stop[,switch]

  from 2 s to `until`, a fault about every `every` seconds (drawn evenly in [0.5, 1.5] x every):
  cut (healed after 1-4 s), stop (0.1-2.5 s), kill (at most `kills`, of nodes of different seats),
  switch (an access switch down, up after 1-4 s; emulated); never two at once on one node

A switch next to a link that went down stops using it at once (the kernel marks the next hop
dead); the others route around it only after the convergence time, when the routes are computed
again over what is left (sim/network.py's, the same rule) and replaced: until then what they send
that way is lost, as in a routed network waiting for its routing protocol.

engine/run.py takes one with --faults FILE (or --fault "at 2 kill 3", repeatable).
"""
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass

from sim import netns, network

ACTIONS = {"kill": 1, "cut": 1, "heal": 1, "stop": 2, "kill-leaf": 1,
           "kill-switch": 1, "heal-switch": 1, "cut-link": 2, "heal-link": 2}
SWITCH_ACTIONS = ("kill-switch", "heal-switch", "cut-link", "heal-link")
CONVERGE_S = 1.0


@dataclass
class Fault:
    at: float
    action: str
    args: tuple


@dataclass
class Scenario:
    faults: list
    client: int = None
    converge: float = CONVERGE_S
    chaos: dict = None          # chaos()'s parameters, if any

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


def parse_scenario(text):
    """a Scenario: the faults in time order, the client's node or None, the convergence time"""
    faults, client, converge, ch = [], None, CONVERGE_S, None
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.split("#")[0].split()
        if not line:
            continue
        if line[0] == "chaos":
            kv = dict(zip(line[1::2], line[2::2]))
            try:
                ch = {"seed": int(kv.get("seed", 1)), "every": float(kv.get("every", 4)),
                      "until": float(kv.get("until", 60)), "kills": int(kv.get("kills", 0)),
                      "kinds": kv.get("kinds", "cut,stop").split(",")}
            except ValueError:
                ch = None
            if ch is None or len(line) % 2 != 1 or any(k not in CHAOS_KINDS for k in ch["kinds"]):
                raise ValueError(f"fault scenario line {n}: {raw.strip()!r} (chaos seed <n> every <s> until <s> "
                                 "kills <n> kinds kill,cut,stop,switch)")
            continue
        if line[0] == "client" and len(line) == 2:
            client = int(line[1])
            continue
        if line[0] == "converge" and len(line) == 2:
            converge = float(line[1])
            continue
        if len(line) < 3 or line[0] != "at" or line[2] not in ACTIONS or len(line) != 3 + ACTIONS[line[2]]:
            raise ValueError(f"fault scenario line {n}: {raw.strip()!r} (at <s> kill|cut|heal <node>, "
                             "at <s> stop <node> <s>, at <s> kill-leaf <leaf>, at <s> kill-switch|heal-switch "
                             "<switch>, at <s> cut-link|heal-link <switch> <switch>, client <node>, converge <s>)")
        if line[2] in SWITCH_ACTIONS:
            args = tuple(line[3:])
        else:
            args = (int(line[3]),) + tuple(float(x) for x in line[4:])
        faults.append(Fault(float(line[1]), line[2], args))
    return Scenario(sorted(faults, key=lambda f: f.at), client, converge, ch)


def parse(text):
    """(faults in time order, the client's node or None)"""
    sc = parse_scenario(text)
    return sc.faults, sc.client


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
    """faults on node processes in the container (engine.run --local)"""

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


class Emulated:
    """faults on emulated nodes: cgroup.kill, the node's link down and up; and on the network
    (topo: sim/network.py's graph): a switch's ports, a fabric link, the routes computed again"""

    def __init__(self, procs, cgroup_root, topo=None, converge=CONVERGE_S, log=print):
        self.procs, self.root, self.topo, self.converge, self.log = procs, cgroup_root, topo, converge, log
        self.down_switches, self.down_links = set(), set()     # names; frozensets of two names
        self.lock = threading.Lock()
        self.timers = []

    def kill(self, n):
        (self.root / f"n{n}" / "cgroup.kill").write_text("1")

    def _link(self, n, state):
        subprocess.run(["ip", "netns", "exec", f"n{n}", "ip", "link", "set", "eth0", state], check=True)

    def cut(self, n):
        self._link(n, "down")

    def heal(self, n):
        self._link(n, "up")

    def finish(self, n):
        if self.procs[n].poll() is None:
            self.kill(n)

    def _ports(self, sw):
        """(namespace, device) of every port of switch sw: fabric links' ends, an access switch's nodes'"""
        out = []
        for ln in self.topo["links"]:
            for e in ln["ends"]:
                if e["ns"] == sw:
                    out.append((sw, e["dev"]))
        return out

    def _set(self, ports, state):
        by_ns = {}
        for ns, dev in ports:
            by_ns.setdefault(ns, []).append(f"link set dev {dev} {state}")
        for ns, lines in by_ns.items():
            netns.run_batch(lines, netns=ns)

    def _fabric(self, a, b):
        for ln in self.topo["links"]:
            if ln["kind"] == "fabric" and {e["ns"] for e in ln["ends"]} == {a, b}:
                return ln
        raise ValueError(f"no link between {a} and {b}")

    def switch(self, name, up):
        if name not in {s["name"] for s in self.topo["switches"]}:
            raise ValueError(f"no switch {name}")
        self._set(self._ports(name), "up" if up else "down")
        with self.lock:
            (self.down_switches.discard if up else self.down_switches.add)(name)
        self._converge_later()

    def link(self, a, b, up):
        ln = self._fabric(a, b)
        self._set([(e["ns"], e["dev"]) for e in ln["ends"]], "up" if up else "down")
        with self.lock:
            (self.down_links.discard if up else self.down_links.add)(frozenset((a, b)))
        self._converge_later()

    def _converge_later(self):
        tm = threading.Timer(self.converge, self.reroute)
        tm.daemon = True
        self.timers.append(tm)
        tm.start()

    def reroute(self):
        """every switch up: its routes computed again over the switches and links up, and replaced
        (a segment it cannot reach: unreachable)"""
        with self.lock:
            dead_sw, dead_ln = set(self.down_switches), set(self.down_links)
            alive = [s["name"] for s in self.topo["switches"] if s["name"] not in dead_sw]
            fabric = [ln for ln in self.topo["links"] if ln["kind"] == "fabric"
                      and not ({e["ns"] for e in ln["ends"]} & dead_sw)
                      and frozenset(e["ns"] for e in ln["ends"]) not in dead_ln]
            subnets = {s["name"]: s["subnet"] for s in self.topo["switches"] if "subnet" in s}
            routes = network._routes(alive, fabric, subnets, partial=True)
            for sw, table in routes.items():
                lines = []
                for prefix, hops in table.items():
                    if not hops:
                        lines.append(f"route replace unreachable {prefix}")
                    elif len(hops) == 1:
                        lines.append(f"route replace {prefix} via {hops[0]}")
                    else:
                        lines.append(f"route replace {prefix} " + " ".join(f"nexthop via {h}" for h in hops))
                netns.run_batch(lines, netns=sw)
            lost = sorted({p for t in routes.values() for p, h in t.items() if not h})
        self.log("fault: routes computed again" + (f" (unreachable: {' '.join(lost)})" if lost else ""))

    def stop_timers(self):
        for tm in self.timers:
            tm.cancel()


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
