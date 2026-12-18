"""The emulated network as a graph: switches, links, addresses and routes.

Two topologies: a star, every node under one access switch ("leaf"); a tree, leaves under a core switch, each joined
to it by a routed fabric link. A leaf is one L2 segment, a bridge with IGMP snooping whose address is the segment's
gateway, so multicast stays with the nodes of the leaf that joined its group. Between two leaves there is one path,
through the core: a leaf's default route goes to the core, and the core has a route to every leaf's segment.

build() is pure, like emulator/config.py's: the graph can be printed and checked without the system.
"""
import ipaddress
import math

TOPOLOGIES = ("star", "tree")
# The links of the network the nodes stand for, unless a config gives its own: a node's access link (a device's port
# rate replaces this one's: emulator/devices.py) and a link between switches.
ACCESS = {"rate": "1gbit", "delay": "0.2ms"}
FABRIC = {"rate": "10gbit", "delay": "0.3ms"}
NODE_NET = ipaddress.ip_network("10.1.0.0/16")   # the leaves' segments, all the same size
LINK_NET = ipaddress.ip_network("10.2.0.0/16")   # fabric links, a /31 each
IFNAME_MAX = 15
CORE = "core"
# A Linux bridge has 1023 ports (10-bit port numbers, 0 reserved): an access switch's nodes and its
# querier's port. A star of 1024 nodes does not fit one bridge (nor one real switch).
LEAF_MAX = 1022

# Names inside a leaf's namespace: its bridge, the querier's bridge and the veth joining them.
# The querier is a bridge of its own: in this kernel a bridge that is its own querier floods all
# multicast.
BRIDGE, QUERIER, QUERIER_PORT, QUERIER_UPLINK = "br", "q", "qa", "qb"


def mac_of(ip):
    """A fixed, locally administered MAC for an address (static neighbours need it known)."""
    b = ipaddress.ip_address(ip).packed
    return "02:00:" + ":".join(f"{x:02x}" for x in b)


def leaf_name(leaf):
    return f"leaf{leaf}"


def routes(switches, fabric_links):
    """Every switch's static routes, {switch: {prefix: next hop address}}: a leaf's default route goes to the core
    (its end of the leaf's fabric link), the core's route to each leaf's segment to that leaf. A star's switch has
    none."""
    out = {sw["name"]: {} for sw in switches}
    subnet = {sw["name"]: sw["subnet"] for sw in switches if "subnet" in sw}
    for ln in fabric_links:
        leaf, core = ln["ends"]
        out[leaf["ns"]]["default"] = core["ip"]
        out[CORE][subnet[leaf["ns"]]] = leaf["ip"]
    return out


def build(topology, nodes, leaf_size, access, fabric_link, shape, leaves=None):
    """The network of nodes (emulator/config.py's, given "id" and "ns"; this sets their "leaf", "ip",
    "gateway"): leaves of leaf_size consecutive nodes (all of them for a star), or each node under
    the access switch leaves[i] gives (0, 1, ..., every one with a node), a tree's core above them,
    access links to every node and a fabric link from every leaf to the core (link parameters as
    configured; shape(link) gives what tc gets, dilated). "leaf_size" in the result is the most
    nodes on one access switch."""
    if topology not in TOPOLOGIES:
        raise ValueError(f"topology {topology!r}")
    count = len(nodes)
    if leaves is None:
        if topology == "star":
            leaf_size = count
        if count % leaf_size:
            raise ValueError(f"leaf size {leaf_size} does not divide {count} nodes")
        leaves = [i // leaf_size for i in range(count)]
    elif topology == "star":
        raise ValueError("a star has one access switch: no leaves")
    if len(leaves) != count or not leaves or sorted(set(leaves)) != list(range(max(leaves) + 1)):
        raise ValueError(f"leaves: {count} access switches 0, 1, ..., each with a node")
    members = [[] for _ in range(max(leaves) + 1)]
    for n, x in zip(nodes, leaves, strict=True):
        members[x].append(n)
    n_leaves, leaf_size = len(members), max(len(m) for m in members)
    if leaf_size > LEAF_MAX:
        raise ValueError(f"{leaf_size} nodes on one access switch: a bridge takes {LEAF_MAX} and its querier")
    # each leaf's segment: its nodes, the gateway and the querier, besides network and broadcast
    plen = 32 - math.ceil(math.log2(leaf_size + 4))
    if n_leaves << (32 - plen) > NODE_NET.num_addresses:
        raise ValueError(f"{n_leaves} segments of /{plen} do not fit in {NODE_NET}")

    switches = []
    nets = NODE_NET.subnets(new_prefix=plen)
    for x in range(n_leaves):
        net = next(nets)
        name = leaf_name(x)
        switches.append({"name": name, "subnet": str(net), "gateway": str(net[-2]), "querier": str(net[-3])})
    if topology == "tree":
        switches.append({"name": CORE})

    links = []
    for x, sw in enumerate(switches[:n_leaves]):
        hosts = ipaddress.ip_network(sw["subnet"]).hosts()
        for n in members[x]:
            n["leaf"], n["ip"], n["gateway"] = x, str(next(hosts)), sw["gateway"]
            links.append({"kind": "access", "link": access, "shaping": shape(access),
                          "ends": [{"ns": n["ns"], "dev": "eth0", "ip": n["ip"], "mac": mac_of(n["ip"])},
                                   {"ns": sw["name"], "dev": f"n{n['id']}", "ip": None, "mac": None}]})
    p2p = LINK_NET.subnets(new_prefix=31)
    for leaf in switches[:n_leaves] if topology == "tree" else []:      # a leaf's end first
        net, a = next(p2p), leaf["name"]
        links.append({"kind": "fabric", "link": fabric_link, "shaping": shape(fabric_link),
                      "ends": [{"ns": a, "dev": CORE, "ip": str(net[0]), "mac": mac_of(net[0])},
                               {"ns": CORE, "dev": a, "ip": str(net[1]), "mac": mac_of(net[1])}]})

    for ln in links:
        for e in ln["ends"]:
            if len(e["dev"]) > IFNAME_MAX or len(e["ns"]) > IFNAME_MAX:
                raise ValueError(f"name too long: {e['ns']}/{e['dev']}")
    return {
        "topology": topology,
        "leaf_size": leaf_size,
        "leaves": n_leaves,
        "prefixlen": plen,
        "switches": switches,
        "links": links,
        "routes": routes(switches, [ln for ln in links if ln["kind"] == "fabric"]),
    }


def segments(net, nodes):
    """Every L2 segment's members as (ns, dev, ip, mac): each leaf's nodes and gateway, and each
    fabric link's two ends. Everyone knows everyone in its segments (static neighbours)."""
    by_leaf = {}
    for n in nodes:
        by_leaf.setdefault(n["leaf"], []).append((n["ns"], "eth0", n["ip"], mac_of(n["ip"])))
    for x, sw in enumerate(net["switches"][:net["leaves"]]):
        yield by_leaf[x] + [(sw["name"], BRIDGE, sw["gateway"], mac_of(sw["gateway"]))]
    for ln in net["links"]:
        if ln["kind"] == "fabric":
            yield [(e["ns"], e["dev"], e["ip"], e["mac"]) for e in ln["ends"]]


def neighbours(net, nodes):
    """{ns: [(ip, dev, mac)]}: the static neighbour entries of every namespace."""
    out = {}
    for seg in segments(net, nodes):
        for ns, dev, ip, _ in seg:
            out.setdefault(ns, []).extend((oip, dev, omac) for ons, _, oip, omac in seg if oip != ip)
    return out


def path(net, nodes, a, b):
    """The links a packet from node a to node b crosses, in order, for the latency it should take: a's access link,
    between two leaves a's leaf's link to the core and the core's to b's leaf, and b's access link."""
    access = {ln["ends"][0]["ns"]: ln for ln in net["links"] if ln["kind"] == "access"}
    up = {ln["ends"][0]["ns"]: ln for ln in net["links"] if ln["kind"] == "fabric"}     # a leaf's, to the core
    x, y = nodes[a]["leaf"], nodes[b]["leaf"]
    between = [] if x == y else [up[leaf_name(x)], up[leaf_name(y)]]
    return [access[nodes[a]["ns"]], *between, access[nodes[b]["ns"]]]
