"""The emulated network, pure: the nodes on a wide-area network, each on a link of its own, and how tc shapes it.

Every node reaches every other directly, as hosts across the internet do: one router (the namespace "wan") stands for
the network between them, and each node is joined to it by a veth pair of its own, a /31. A node's uplink is its end's
way out (the network's one-way delay and jitter, its loss, the link's rate up); its downlink is the router's end's way
out (the rate down). So a packet from node a to node b takes a's uplink, the delay, and b's downlink, as in the
simulator's network (simulator/network/network.h).

Each end of a pair has one netem qdisc. The link's "shaping" is the configured link dilated (dilate()): its delay there
is netem's, the configured delay and the jitter's mean, and its jitter netem's spread about it (netem draws a delay
uniformly from delay - jitter to delay + jitter: the configured delay plus 0 to twice the mean, the simulator's draw).
With a rate netem sends a link's packets in order, jitter and all: it draws a packet's delay first, and the packet does
not leave before the one queued ahead of it has, whoever each is for (netem_times()). The simulator's network sends
them the other way round: a packet leaves the uplink after the one before it, then crosses on its own, kept behind
only those of its own path (model_times()). Packets that never wait cross alike under both. Of a burst a node sends at
once, the time until all of it is across has the same distribution under both (netem's with the draws in one order is
the simulator's with them reversed); one packet of it crosses, under netem, up to the jitter's range (twice its mean)
later than under the simulator, and never outside the range either gives it.
Loss in runs (burst over 1) is netem's Gilbert model (gemodel): from the good state, which loses none, into the bad,
which loses all, at loss / (1 - loss) / burst a packet, back at 1 / burst, as the simulator draws it.

A cut is the router's (cut_lines()): it drops what one set of nodes sends another. So a datagram on its way as the cut
begins is lost if it has not reached the router yet, and the links and their queues stay as they are.

Everything here is pure, like emulator/config.py's layout: the graph and its tc lines can be printed and checked without
the system (emulator/netns.py brings them up). The names of the emulator's namespaces and devices are here too, with
the rule that tells them from others.
"""
import ipaddress
import re

# A link: its rates up and down, the one-way delay to any node, the jitter's mean (from 0 to twice it), the packets
# lost, and the mean run they are lost in (Gilbert's model when over 1). The network the nodes stand for is the system's
# (device/network.h, emulator.system_link()), which loses packets one at a time.
LINK_KEYS = ("up", "down", "delay", "jitter", "loss", "burst")
BURST = 1
NODE_NETWORK = ipaddress.ip_network("10.1.0.0/16")   # a /31 a node: the router's end, then the node's
WAN = "wan"                                      # the router's namespace
NETNS_RE = re.compile(r"^(n\d+|wan)$")              # the emulator's namespaces: the nodes and the router
NODE_DEV = "eth0"                                # a node's end of its link
IFNAME_MAX = 15
CUT_TABLE = 1000    # the routing tables of the cuts in the router's namespace: two each, from this one on
LIMIT = 100000      # netem's queue length in packets: large enough that the rate limit, not the queue, decides

RATE = re.compile(r"^\d+(\.\d+)?(bit|kbit|mbit|gbit)$")
TIME = re.compile(r"^\d+(\.\d+)?(us|ms)$")
PCT = re.compile(r"^\d+(\.\d+)?%$")


def time_us(s):
    v = float(s[:-2])
    return v * 1000 if s.endswith("ms") else v


def rate_bps(s):
    v, unit = re.match(r"^(\d+(?:\.\d+)?)(bit|kbit|mbit|gbit)$", s).groups()
    return float(v) * {"bit": 1, "kbit": 1e3, "mbit": 1e6, "gbit": 1e9}[unit]


def link_of(spec, system):
    """a config's network section as a node's link (the system's link, burst BURST, where it gives nothing), checked:
    ValueError says what is wrong"""
    if not isinstance(spec, dict):
        raise ValueError("network: expected a table")
    unknown = set(spec) - set(LINK_KEYS)
    if unknown:
        raise ValueError(f"network: unknown keys {sorted(unknown)}")
    default = {**system, "burst": BURST}
    link = {k: spec.get(k, default[k]) for k in LINK_KEYS}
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
    return link


def dilate(link, f):
    """A node's link as tc should shape it when time runs f times slower: delays x f, rates / f. Up: netem's delay,
    the network's and the jitter's mean, and its spread about it, the mean; the loss. Down: the rate."""
    jitter = time_us(link["jitter"])
    return {"up": {"rate": f"{rate_bps(link['up']) / f:.0f}bit",
                   "delay": f"{(time_us(link['delay']) + jitter) * f:.1f}us",
                   "jitter": f"{jitter * f:.1f}us",
                   "loss": link["loss"], "burst": link["burst"]},
            "down": {"rate": f"{rate_bps(link['down']) / f:.0f}bit"}}


def netem_times(packets, rate_bps):
    """When each packet has crossed an uplink as netem shapes it with a rate (sch_netem.c, netem_enqueue).
    packets: [(sent, the delay drawn, bytes, to)] in the order sent, times in seconds."""
    out, last = [], 0.0
    for sent, delay, size, _ in packets:
        last = max(sent + delay, last) + size * 8 / rate_bps
        out.append(last)
    return out


def netem_mean_crossed(sizes, delay, spread, rate_bps, steps=4000):
    """The mean time (s) after which the last of the packets handed to an idle uplink at once (a datagram's frames)
    has crossed it, as netem_times() gives it, a delay drawn for each evenly within spread of delay: the last has
    crossed at the latest, over the packets, of a packet's delay and the bytes from it on going out one after
    another. So a datagram of several frames takes longer than one delay and its bytes: it waits for the latest of
    its frames' delays."""
    after = [sum(sizes[j:]) * 8 / rate_bps for j in range(len(sizes))]
    lo, hi = delay - spread, delay + spread
    least = lo + after[0]
    if hi <= lo:
        return least
    h, over = (hi - lo) / steps, 0.0
    for k in range(steps):                  # the integral of the chance that it has not crossed yet
        x, under = least + (k + 0.5) * h, 1.0
        for a in after:
            under *= min(1.0, (x - a - lo) / (hi - lo))
        over += 1 - under
    return least + over * h


def model_times(packets, rate_bps):
    """The same packets as the simulator's network sends them (simulator/network/network.cpp, send)."""
    out, up, path = [], 0.0, {}
    for sent, delay, size, to in packets:
        up = max(up, sent) + size * 8 / rate_bps
        path[to] = max(up + delay, path.get(to, 0.0))
        out.append(path[to])
    return out


def loss_args(up):
    """netem's loss for an uplink: none, at random, or in runs"""
    loss = float(up["loss"].rstrip("%")) / 100
    if loss <= 0:
        return []
    burst = float(up["burst"])
    if burst <= 1:
        return [f"loss random {up['loss']}"]
    leave = 1 / burst
    return [f"loss gemodel {100 * loss / (1 - loss) * leave:.6f}% {100 * leave:.6f}%"]


def up_args(up):
    args = [f"limit {LIMIT}", f"delay {up['delay']}"]
    if float(up["jitter"][:-2]) > 0:
        args.append(up["jitter"])
    return " ".join(args + loss_args(up) + [f"rate {up['rate']}"])


def down_args(down):
    return f"limit {LIMIT} rate {down['rate']}"


def mac_of(ip):
    """A fixed, locally administered MAC for an address (static neighbours need it known)."""
    b = ipaddress.ip_address(ip).packed
    return "02:00:" + ":".join(f"{x:02x}" for x in b)


def build(nodes):
    """The network of nodes (emulator/config.py's, given "id" and "ns"; this sets their "ip" and "gateway", the
    router's end): a veth pair from each node to the router, eth0 at the node, n<id> at the router, each a link as the
    cluster's (its "link", and its "shaping": what tc gets of it, dilated)."""
    if 2 * len(nodes) > NODE_NETWORK.num_addresses:
        raise ValueError(f"{len(nodes)} nodes' /31s do not fit in {NODE_NETWORK}")
    links = []
    for n, net in zip(nodes, NODE_NETWORK.subnets(new_prefix=31), strict=False):
        gateway, ip = str(net[0]), str(net[1])
        n["ip"], n["gateway"] = ip, gateway
        links.append({"ends": [{"ns": n["ns"], "dev": NODE_DEV, "ip": ip, "mac": mac_of(ip)},
                               {"ns": WAN, "dev": f"n{n['id']}", "ip": gateway, "mac": mac_of(gateway)}]})
    for ln in links:
        for e in ln["ends"]:
            if len(e["dev"]) > IFNAME_MAX or len(e["ns"]) > IFNAME_MAX:
                raise ValueError(f"name too long: {e['ns']}/{e['dev']}")
    return {"links": links, "prefixlen": 31}


def neighbours(net):
    """{ns: [(ip, dev, mac)]}: the static neighbour entries of every namespace: a node's, the router's end of its link;
    the router's, each node on its link"""
    out = {}
    for ln in net["links"]:
        a, b = ln["ends"]
        out.setdefault(a["ns"], []).append((b["ip"], a["dev"], b["mac"]))
        out.setdefault(b["ns"], []).append((a["ip"], b["dev"], a["mac"]))
    return out


def shaping(cluster):
    """{ns: tc lines}: a netem qdisc on each end of every link, the node's its uplink, the router's its downlink"""
    by_netns = {}
    sh = cluster["shaping"]
    for ln in cluster["links"]:
        node, router = ln["ends"]
        by_netns.setdefault(node["ns"], []).append(f"qdisc replace dev {node['dev']} root netem {up_args(sh['up'])}")
        by_netns.setdefault(router["ns"], []).append(
            f"qdisc replace dev {router['dev']} root netem {down_args(sh['down'])}")
    return by_netns


def cut_lines(cluster, no, a, b, oneway):
    """The ip lines, in the router's namespace, that begin cut number no, and those that end it: nothing the nodes a
    (ids) send reaches the nodes b, nor, unless oneway, the other way. What comes in from a node of one side is looked
    up first in a routing table with a black hole for each node of the other, and goes on to the main table when it is
    for none of them. So a cut takes a line a node, however many pairs it parts, and cuts at once, each with tables of
    its own, add up."""
    nodes = cluster["nodes"]
    begin, end = [], []
    for table, (src, dst) in enumerate([(a, b)] if oneway else [(a, b), (b, a)], CUT_TABLE + 2 * no):
        rules = [f"pref {table} iif n{i} lookup {table}" for i in src]
        begin += [f"route add blackhole {nodes[i]['ip']}/32 table {table}" for i in dst]
        begin += [f"rule add {r}" for r in rules]
        end += [f"rule del {r}" for r in rules] + [f"route flush table {table}"]
    return begin, end
