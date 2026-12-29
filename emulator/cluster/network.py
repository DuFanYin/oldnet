"""The emulated network, pure: the nodes on a wide-area network, each on a link of its own, and how tc shapes it.

Every node reaches every other directly, as hosts across the internet do: one router (the namespace "wan") stands for
the network between them, and each node is joined to it by a veth pair of its own, a /31. A node's uplink is its end's
way out (the network's one-way delay and jitter, its loss, the link's rate up); its downlink is the router's end's way
out (the rate down). So a packet from node a to node b takes a's uplink, the delay, and b's downlink, as in the
simulator's network (simulator/network/network.h).

Each end of a pair has one netem qdisc, given the configured link dilated (dilate()). netem draws a packet's delay
evenly from delay - jitter to delay + jitter, so its delay is the configured one and the jitter's mean: the simulator's
draw. netem keeps a link's packets in order, whoever each is for; the simulator keeps only those of one path in order.
So a packet of a burst may cross up to twice the jitter's mean later here than there; for the burst as a whole the
time is distributed alike.
Loss in runs (burst over 1) is netem's Gilbert model (gemodel): from the good state, which loses none, into the bad,
which loses all, at loss / (1 - loss) / burst a packet, back at 1 / burst, as the simulator draws it.

A cut is the router's (cut_lines()): it drops what one set of nodes sends another. So a datagram on its way as the cut
begins is lost if it has not reached the router yet, and the links and their queues stay as they are.

The graph and its tc lines can be printed and checked without the system (emulator/kernel/netns.py brings them up).
"""

import functools
import ipaddress
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from typing import Any

from common.device import device_lines
from emulator.cluster.cluster import Cluster, Downlink, LinkEnd, LinkSpec, NodeLink, Shaping, Uplink
from emulator.cluster.names import WAN, node_name

BURST = 1  # the network the nodes stand for loses packets one at a time (device/network.h)
NODE_NETWORK = ipaddress.IPv4Network("10.1.0.0/16")  # a /31 a node: the router's end, then the node's
PREFIX = 31
NODE_DEV = "eth0"  # a node's end of its link
CUT_TABLE = 1000  # the routing tables of the cuts in the router's namespace: two each, from this one on
LIMIT = 100000  # netem's queue length in packets: large enough that the rate limit, not the queue, decides

RATE = re.compile(r"^\d+(\.\d+)?(bit|kbit|mbit|gbit)$")
TIME = re.compile(r"^\d+(\.\d+)?(us|ms)$")
PCT = re.compile(r"^\d+(\.\d+)?%$")


def time_us(s: str) -> float:
    v = float(s[:-2])
    return v * 1000 if s.endswith("ms") else v


def rate_bps(s: str) -> float:
    v = s.rstrip("bitkmg")
    return float(v) * {"bit": 1, "kbit": 1e3, "mbit": 1e6, "gbit": 1e9}[s.removeprefix(v)]


@functools.cache
def system_link() -> LinkSpec:
    """the link a node has unless a config gives its own: the network's"""
    v = {k: float(line.split()[1]) for k, line in device_lines("host").items() if k.startswith("link_")}
    return LinkSpec(
        up=f"{v['link_up_mbit']:g}mbit",
        down=f"{v['link_down_mbit']:g}mbit",
        delay=f"{v['link_delay_ms']:g}ms",
        jitter=f"{v['link_jitter_ms']:g}ms",
        loss=f"{v['link_loss'] * 100:g}%",
        burst=BURST,
    )


def link_of(given: Mapping[str, Any], system: LinkSpec) -> LinkSpec:
    """a config's network section as a node's link (the system's link where it gives nothing), checked: ValueError says
    what is wrong"""
    if not isinstance(given, dict):
        raise ValueError("network: expected a table")
    link = asdict(system)
    unknown = set(given) - set(link)
    if unknown:
        raise ValueError(f"network: unknown keys {sorted(unknown)}")
    link |= given
    for k in ("up", "down"):
        if not RATE.match(str(link[k])):
            raise ValueError(f"network.{k}: {link[k]!r}, expected e.g. 20mbit")
    for k in ("delay", "jitter"):
        if not TIME.match(str(link[k])):
            raise ValueError(f"network.{k}: {link[k]!r}, expected e.g. 20ms or 500us")
    if not PCT.match(str(link["loss"])) or float(link["loss"][:-1]) >= 100:
        raise ValueError(f"network.loss: {link['loss']!r}, expected e.g. 0.1% (under 100%)")
    if not isinstance(link["burst"], (int, float)) or link["burst"] < 1:
        raise ValueError(f"network.burst: {link['burst']!r}, the packets a run of loss has on average, 1 or more")
    return LinkSpec(**link)


def dilate(link: LinkSpec, f: float) -> Shaping:
    """A node's link as tc should shape it when time runs f times slower: delays x f, rates / f. Up: netem's delay,
    the network's and the jitter's mean, and its spread about it, the mean; the loss. Down: the rate."""
    jitter = time_us(link.jitter)
    return Shaping(
        Uplink(
            rate=f"{rate_bps(link.up) / f:.0f}bit",
            delay=f"{(time_us(link.delay) + jitter) * f:.1f}us",
            jitter=f"{jitter * f:.1f}us",
            loss=link.loss,
            burst=link.burst,
        ),
        Downlink(rate=f"{rate_bps(link.down) / f:.0f}bit"),
    )


def loss_args(up: Uplink) -> list[str]:
    """netem's loss for an uplink: none, at random, or in runs"""
    loss = float(up.loss.rstrip("%")) / 100
    if loss <= 0:
        return []
    if up.burst <= 1:
        return [f"loss random {up.loss}"]
    leave = 1 / up.burst
    return [f"loss gemodel {100 * loss / (1 - loss) * leave:.6f}% {100 * leave:.6f}%"]


def up_args(up: Uplink) -> str:
    args = [f"limit {LIMIT}", f"delay {up.delay}"]
    if float(up.jitter[:-2]) > 0:
        args.append(up.jitter)
    return " ".join(args + loss_args(up) + [f"rate {up.rate}"])


def down_args(down: Downlink) -> str:
    return f"limit {LIMIT} rate {down.rate}"


def mac_of(ip: str) -> str:
    """A fixed, locally administered MAC for an address (static neighbours need it known)."""
    b = ipaddress.ip_address(ip).packed
    return "02:00:" + ":".join(f"{x:02x}" for x in b)


def build(count: int) -> tuple[NodeLink, ...]:
    """The links of so many nodes, by node: a veth pair from each to the router, eth0 at the node, n<id> at the router,
    an address each of its /31. ValueError when there are not so many /31s."""
    if 2 * count > NODE_NETWORK.num_addresses:
        raise ValueError(f"{count} nodes' /{PREFIX}s do not fit in {NODE_NETWORK}")

    def end(ns: str, dev: str, address: ipaddress.IPv4Address) -> LinkEnd:
        return LinkEnd(ns, dev, str(address), mac_of(str(address)))

    return tuple(
        NodeLink(node=end(node_name(i), NODE_DEV, net[1]), router=end(WAN, node_name(i), net[0]))
        for i, net in zip(range(count), NODE_NETWORK.subnets(new_prefix=PREFIX), strict=False)
    )


def neighbours(links: Sequence[NodeLink]) -> dict[str, list[tuple[str, str, str]]]:
    """{ns: [(ip, dev, mac)]}: the static neighbour entries of every namespace: a node's, the router's end of its link;
    the router's, each node on its link"""
    out: dict[str, list[tuple[str, str, str]]] = {}
    for link in links:
        for mine, other in ((link.node, link.router), (link.router, link.node)):
            out.setdefault(mine.ns, []).append((other.ip, mine.dev, other.mac))
    return out


def qdisc_lines(cluster: Cluster) -> dict[str, list[str]]:
    """{ns: tc lines}: a netem qdisc on each end of every link, the node's its uplink, the router's its downlink"""
    out: dict[str, list[str]] = {}
    up, down = up_args(cluster.shaping.up), down_args(cluster.shaping.down)
    for link in cluster.links:
        for end, args in ((link.node, up), (link.router, down)):
            out.setdefault(end.ns, []).append(f"qdisc replace dev {end.dev} root netem {args}")
    return out


def cut_lines(
    cluster: Cluster, no: int, a: Sequence[int], b: Sequence[int], oneway: bool
) -> tuple[list[str], list[str]]:
    """The ip lines, in the router's namespace, that begin cut number no, and those that end it: nothing the nodes a
    (ids) send reaches the nodes b, nor, unless oneway, the other way. What comes in from a node of one side is looked
    up first in a routing table with a black hole for each node of the other, and goes on to the main table when it is
    for none of them. So a cut takes a line a node, however many pairs it parts, and cuts at once, each with tables of
    its own, add up."""
    begin, end = [], []
    for table, (src, dst) in enumerate([(a, b)] if oneway else [(a, b), (b, a)], CUT_TABLE + 2 * no):
        rules = [f"pref {table} iif n{i} lookup {table}" for i in src]
        begin += [f"route add blackhole {cluster.nodes[i].ip}/32 table {table}" for i in dst]
        begin += [f"rule add {r}" for r in rules]
        end += [f"rule del {r}" for r in rules] + [f"route flush table {table}"]
    return begin, end
