"""Is the network that is up the one its graph describes (emulator/cluster/network.py)? Run inside the container as
root, with something up:

  uv run -m emulator up && uv run -m emulator verify; uv run -m emulator down

It reads back every namespace's addresses, routes, neighbours and qdiscs against the graph; and pings every node from
every other (beyond 15 nodes, each the next), each reply's TTL (one router on the way) and round trip against the two
uplinks' delays. Results in runs/emulator/cluster-<config name>-<time>/; exit status 1 if anything is off.
"""

import json
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from common.record import ExperimentTest
from common.signals import end_on
from emulator import need_root
from emulator.cluster import network
from emulator.cluster.cluster import Cluster, Downlink, LinkEnd, Uplink
from emulator.cluster.network import rate_bps, time_us
from emulator.kernel import launch, netns
from emulator.state import ACTIVE, read_state

# a round trip may take this much longer than its links' delays (scheduling, serialisation)
RTT_SLACK_US, RTT_SLACK = 150, 0.05


def tc_json(ns: str) -> list[dict[str, Any]]:
    out = subprocess.run(
        [*netns.inside(ns), "tc", "-j", "qdisc", "show"], text=True, capture_output=True, check=True
    ).stdout
    return json.loads(out or "[]")


def netem_differs(q: dict[str, Any] | None, sh: Uplink | Downlink) -> str | None:
    """what of netem q is not as sh says (an Uplink or a Downlink)"""
    if not q or q["kind"] != "netem":
        return "no netem"
    o = q["options"]
    if abs(o["rate"]["rate"] * 8 - rate_bps(sh.rate)) > 0.01 * rate_bps(sh.rate):
        return f"rate {o['rate']}, not {sh.rate}"
    if isinstance(sh, Uplink) and (
        abs(o.get("delay", {}).get("delay", 0) * 1e6 - time_us(sh.delay)) > 1
        or abs(o.get("delay", {}).get("jitter", 0) * 1e6 - time_us(sh.jitter)) > 1
    ):
        return f"delay {o.get('delay')}, not {sh.delay} {sh.jitter}"
    return None


def readback(cluster: Cluster) -> list[str]:
    """what differs between the namespaces and the graph"""
    bad = []
    want_neigh = {ns: sorted(v) for ns, v in network.neighbours(cluster.links).items()}
    ends: dict[str, dict[str, tuple[LinkEnd, Uplink | Downlink]]] = {}  # by namespace and device: the end, its shaping
    for link in cluster.links:
        ends.setdefault(link.node.ns, {})[link.node.dev] = (link.node, cluster.shaping.up)
        ends.setdefault(link.router.ns, {})[link.router.dev] = (link.router, cluster.shaping.down)
    gateway = {n.ns: n.gateway for n in cluster.nodes}
    for ns, devs in ends.items():
        links = {x["ifname"].split("@")[0]: x for x in netns.ip_json(["link", "show"], ns)}
        addrs = {
            x["ifname"]: {f"{a['local']}/{a['prefixlen']}" for a in x.get("addr_info", []) if a["family"] == "inet"}
            for x in netns.ip_json(["addr", "show"], ns)
        }
        qd = {q["dev"]: q for q in tc_json(ns) if q.get("root")}
        for dev, (e, sh) in devs.items():
            if dev not in links:
                bad.append(f"{ns}: no {dev}")
                continue
            if links[dev]["address"] != e.mac:
                bad.append(f"{ns}/{dev}: MAC {links[dev]['address']}, not {e.mac}")
            if f"{e.ip}/{network.PREFIX}" not in addrs.get(dev, set()):
                bad.append(f"{ns}/{dev}: no address {e.ip}/{network.PREFIX}")
            if why := netem_differs(qd.get(dev), sh):
                bad.append(f"{ns}/{dev}: {why}")
        # routes: a node's default through the router's end of its link; the router's, its links' alone
        got = {r["dst"]: r["gateway"] for r in netns.ip_json(["route", "show"], ns) if "gateway" in r}
        want = {"default": gateway[ns]} if ns in gateway else {}
        if got != want:
            bad.append(f"{ns}: routes {got}, not {want}")
        neigh = sorted(
            (x["dst"], x["dev"], x["lladdr"]) for x in netns.ip_json(["neigh", "show", "nud", "permanent"], ns)
        )
        if neigh != want_neigh.get(ns, []):
            bad.append(f"{ns}: {len(neigh)} static neighbours, not the {len(want_neigh.get(ns, []))} of the graph")
    return bad


def ping(argv: Sequence[str]) -> tuple[int | None, float | None]:
    """(the reply's TTL, the least round trip in us) of a ping so run; None for what it did not say"""
    out = subprocess.run(argv, text=True, capture_output=True).stdout
    ttl = next((int(w[4:]) for w in out.split() if w.startswith("ttl=")), None)
    rtt = next(
        (float(line.split("=")[1].split("/")[0]) * 1000 for line in out.splitlines() if line.startswith("rtt")), None
    )
    return ttl, rtt


def pings(t: ExperimentTest, cluster: Cluster) -> list[str]:
    """every pair of nodes (beyond 15 nodes, each node to the next): TTL 63, the router on the way; the least of three
    round trips within the two uplinks' delays, each from its netem delay less to more its jitter"""
    nodes = cluster.nodes
    if len(nodes) <= 15:
        pairs = [(a, b) for a in nodes for b in nodes if a is not b]
    else:
        pairs = [(a, nodes[(i + 1) % len(nodes)]) for i, a in enumerate(nodes)]
    cmd = ["ping", "-n", "-c", "3", "-i", "0.2", "-W", "2"]
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda p: ping(launch.argv(cluster, p[0], cmd + [p[1].ip])), pairs))
    delay, jitter = time_us(cluster.shaping.up.delay), time_us(cluster.shaping.up.jitter)
    lo, hi = 2 * (delay - jitter) - 20, 2 * (delay + jitter) * (1 + RTT_SLACK) + RTT_SLACK_US
    bad = []
    for (a, b), (ttl, rtt) in zip(pairs, res, strict=True):
        if ttl != 63 or rtt is None or not lo <= rtt <= hi:
            bad.append(f"node {a.id} -> {b.id}: ttl {ttl} (want 63), rtt {rtt} us (want {lo:.0f} - {hi:.0f})")
    t.log(
        f"pings: {len(pairs)} pairs, {len(pairs) - len(bad)} with the right TTL and round trip ({lo:.0f} - {hi:.0f} us)"
    )
    t.data["pings"] = {"pairs": len(pairs), "bad": bad}
    return bad


def main() -> int:
    need_root("verify")
    end_on("verify")
    if not ACTIVE.exists():
        sys.exit("verify: nothing is up")
    cluster = read_state().cluster
    launch.need()
    t = ExperimentTest(f"cluster-{cluster.name}", "emulator")
    try:
        t.log(f"{cluster.name}: {len(cluster.nodes)} nodes on a WAN")
        bad = readback(cluster)
        t.log(f"read back: {'as the graph' if not bad else f'{len(bad)} differences'}")
        bad += pings(t, cluster)
        t.data["bad"] = bad
        for b in bad:
            t.log(f"FAIL {b}")
        t.log("PASS" if not bad else f"FAIL: {len(bad)} problems")
    finally:
        t.save()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
