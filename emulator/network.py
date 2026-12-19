"""The emulated network as a graph: the nodes on a wide-area network, each on a link of its own.

Every node reaches every other directly, as hosts across the internet do: one router (the namespace "wan") stands for
the network between them, and each node is joined to it by a veth pair of its own, a /31. A node's link up is its end's
way out (emulator/netem.py: the network's one-way delay and jitter, its loss, the link's rate up); its link down is the
router's end's way out (the rate down). So a packet from node a to node b takes a's link up, the delay, and b's link
down, as in the simulator's network (simulator/cluster/fake_network.h).

build() is pure, like emulator/config.py's: the graph can be printed and checked without the system.
"""
import ipaddress

# The network the nodes stand for, unless a config gives its own: a node's link 20 Mbit up and 100 down, 20 ms one
# way between any two nodes and a jitter of 2 ms on average (from 0 to twice it), no loss; loss in runs of `burst`
# packets on average (Gilbert's model) when burst is more than 1.
LINK = {"up": "20mbit", "down": "100mbit", "delay": "20ms", "jitter": "2ms", "loss": "0%", "burst": 1}
NODE_NET = ipaddress.ip_network("10.1.0.0/16")   # a /31 a node: the router's end, then the node's
WAN = "wan"
IFNAME_MAX = 15


def mac_of(ip):
    """A fixed, locally administered MAC for an address (static neighbours need it known)."""
    b = ipaddress.ip_address(ip).packed
    return "02:00:" + ":".join(f"{x:02x}" for x in b)


def build(nodes, link, shape):
    """The network of nodes (emulator/config.py's, given "id" and "ns"; this sets their "ip" and "gateway", the
    router's end): a veth pair from each node to the router, eth0 at the node, n<id> at the router; link as configured,
    shape(link) what tc gets of it, dilated ({"up": ..., "down": ...})."""
    if 2 * len(nodes) > NODE_NET.num_addresses:
        raise ValueError(f"{len(nodes)} nodes' /31s do not fit in {NODE_NET}")
    links = []
    for n, net in zip(nodes, NODE_NET.subnets(new_prefix=31), strict=False):
        gateway, ip = str(net[0]), str(net[1])
        n["ip"], n["gateway"] = ip, gateway
        links.append({"link": link, "shaping": shape(link),
                      "ends": [{"ns": n["ns"], "dev": "eth0", "ip": ip, "mac": mac_of(ip)},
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
