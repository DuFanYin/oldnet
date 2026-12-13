"""The emulated network as a graph: switches, links, addresses and routes.

Every topology is access switches ("leaves") joined by routed fabric links. A leaf is one L2
segment, a bridge with IGMP snooping whose own address is the segment's gateway, so multicast
stays with the nodes of the leaf that joined its group (a stage never spans leaves) and
loops cannot form whatever the switches above are. Between switches, static routes over the
paths of least delay, all of them where several tie (ECMP). A topology is only which switches
there are and how they connect (fabric()); everything else here and in src/emulator/netns.py is the same
for all.

build() is pure, like src/emulator/topo.py's: the graph can be printed and checked without the system.
"""
import heapq
import ipaddress
import math

TOPOLOGIES = ("star", "tree", "leaf-spine", "ring")
NODE_NET = ipaddress.ip_network("10.1.0.0/16")   # the leaves' segments, all the same size
LINK_NET = ipaddress.ip_network("10.2.0.0/16")   # fabric links, a /31 each
IFNAME_MAX = 15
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


def fabric(topology, n_leaves, spines):
    """The switches above the leaves and the fabric links, as ([names], [(a, b)])."""
    leaves = [leaf_name(x) for x in range(n_leaves)]
    if topology == "star":
        return [], []
    if topology == "tree":
        return ["core"], [(x, "core") for x in leaves]
    if topology == "leaf-spine":
        tops = [f"spine{k}" for k in range(spines)]
        return tops, [(x, s) for x in leaves for s in tops]
    if topology == "ring":
        return [], [(leaves[i], leaves[(i + 1) % n_leaves]) for i in range(n_leaves)]
    raise ValueError(f"topology {topology!r}")


def _cost(link):
    """what a route minimises over a path: delay first, then hops (so that zero delays still
    give shortest paths, and every next hop is strictly closer: no loops)"""
    d = link["delay"]
    return (float(d[:-2]) * (1000 if d.endswith("ms") else 1), 1)


def routes(switch_names, fabric_links, subnets, partial=False):
    """Static routes of every switch to the other leaves' segments: {switch: {prefix: [next hop
    addresses]}}, every neighbour on a path of least cost (several: ECMP). partial: a segment a
    switch cannot reach (switches or links down) gets no next hop, not an error."""
    adj = {s: [] for s in switch_names}
    for ln in fabric_links:
        a, b = ln["ends"]
        adj[a["ns"]].append((b["ns"], b["ip"], _cost(ln["link"])))
        adj[b["ns"]].append((a["ns"], a["ip"], _cost(ln["link"])))
    out = {s: {} for s in switch_names}
    for dst, prefix in subnets.items():
        if dst not in adj:          # a leaf that is down: nobody reaches it
            for s in switch_names:
                out[s][prefix] = []
            continue
        dist = {dst: (0.0, 0)}
        heap = [((0.0, 0), dst)]
        while heap:
            d, s = heapq.heappop(heap)
            if d > dist[s]:
                continue
            for t, _, c in adj[s]:
                nd = (d[0] + c[0], d[1] + c[1])
                if t not in dist or nd < dist[t]:
                    dist[t] = nd
                    heapq.heappush(heap, (nd, t))
        for s in switch_names:
            if s == dst:
                continue
            if s not in dist:
                if partial:
                    out[s][prefix] = []
                    continue
                raise ValueError(f"{s} cannot reach {dst}")
            hops = sorted((ip for t, ip, c in adj[s]
                           if t in dist and (dist[t][0] + c[0], dist[t][1] + c[1]) == dist[s]),
                          key=ipaddress.ip_address)
            out[s][prefix] = hops
    return out


def build(topology, nodes, leaf_size, spines, access, fabric_link, shape, leaves=None):
    """The network of nodes (src/emulator/topo.py's, given "id" and "ns"; this sets their "leaf", "ip",
    "gateway"): leaves of leaf_size consecutive nodes (all of them for a star), or each node under
    the access switch leaves[i] gives (0, 1, ..., every one with a node), switches above as the
    topology has, access links to every node and fabric links between switches (link parameters as
    configured; shape(link) gives what tc gets, dilated). "leaf_size" in the result is the most
    nodes on one access switch."""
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
    if topology == "ring" and n_leaves < 3:
        raise ValueError(f"a ring of {n_leaves} leaves: at least 3")
    if topology == "leaf-spine" and spines < 1:
        raise ValueError("leaf-spine: at least one spine")
    # each leaf's segment: its nodes, the gateway and the querier, besides network and broadcast
    plen = 32 - math.ceil(math.log2(leaf_size + 4))
    if n_leaves << (32 - plen) > NODE_NET.num_addresses:
        raise ValueError(f"{n_leaves} segments of /{plen} do not fit in {NODE_NET}")
    tops, pairs = fabric(topology, n_leaves, spines)

    switches, subnets = [], {}
    nets = NODE_NET.subnets(new_prefix=plen)
    for x in range(n_leaves):
        net = next(nets)
        name = leaf_name(x)
        subnets[name] = str(net)
        switches.append({"name": name, "subnet": str(net), "gateway": str(net[-2]), "querier": str(net[-3])})
    switches += [{"name": s} for s in tops]

    links = []
    for x, sw in enumerate(switches[:n_leaves]):
        hosts = ipaddress.ip_network(sw["subnet"]).hosts()
        for n in members[x]:
            n["leaf"], n["ip"], n["gateway"] = x, str(next(hosts)), sw["gateway"]
            links.append({"kind": "access", "link": access, "shaping": shape(access),
                          "ends": [{"ns": n["ns"], "dev": "eth0", "ip": n["ip"], "mac": mac_of(n["ip"])},
                                   {"ns": sw["name"], "dev": f"n{n['id']}", "ip": None, "mac": None}]})
    p2p = LINK_NET.subnets(new_prefix=31)
    for a, b in pairs:
        net = next(p2p)
        links.append({"kind": "fabric", "link": fabric_link, "shaping": shape(fabric_link),
                      "ends": [{"ns": a, "dev": b, "ip": str(net[0]), "mac": mac_of(net[0])},
                               {"ns": b, "dev": a, "ip": str(net[1]), "mac": mac_of(net[1])}]})

    for ln in links:
        for e in ln["ends"]:
            if len(e["dev"]) > IFNAME_MAX or len(e["ns"]) > IFNAME_MAX:
                raise ValueError(f"name too long: {e['ns']}/{e['dev']}")
    names = [s["name"] for s in switches]
    return {
        "topology": topology,
        "leaf_size": leaf_size,
        "leaves": n_leaves,
        "prefixlen": plen,
        "switches": switches,
        "links": links,
        "routes": routes(names, [ln for ln in links if ln["kind"] == "fabric"], subnets),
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
    """The links a packet from node a to node b crosses, in order (the first next hop where ECMP
    offers several), for the latency it should take."""
    leaf_of = {n["id"]: n["leaf"] for n in nodes}
    access = {ln["ends"][0]["ns"]: ln for ln in net["links"] if ln["kind"] == "access"}
    by_ip = {}
    for ln in net["links"]:
        if ln["kind"] == "fabric":
            for e in ln["ends"]:
                by_ip[e["ip"]] = (ln, e["ns"])      # a next hop: the switch at that end
    out = [access[nodes[a]["ns"]]]
    sw, dst = leaf_name(leaf_of[a]), leaf_name(leaf_of[b])
    prefix = net["switches"][leaf_of[b]]["subnet"]
    while sw != dst:
        ln, nxt = by_ip[net["routes"][sw][prefix][0]]
        out.append(ln)
        sw = nxt
    return out + [access[nodes[b]["ns"]]]
