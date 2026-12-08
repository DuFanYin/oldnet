"""Faults on emulated nodes and their network (lab/scenario.py says when): a node's power off
(cgroup.kill: its processes killed, the kernel closes its connections), its link down and up (cut
off: no FIN, nothing); a switch's ports down and up, a link between two switches down and up.

A switch next to a link that went down stops using it at once (the kernel marks the next hop dead:
ignore_routes_with_linkdown, sim/netns.py); the others route around it only after the convergence
time, when the routes are computed again over what is left (network.routes, the same rule) and
replaced: until then what they send that way is lost, as in a routed network waiting for its routing
protocol.
"""
import subprocess
import threading

from sim import netns, network

CONVERGE_S = 1.0        # seconds (wall) the switches take to route around a change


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
            routes = network.routes(alive, fabric, subnets, partial=True)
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
