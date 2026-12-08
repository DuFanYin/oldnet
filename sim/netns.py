"""Network namespaces, veth pairs, bridges and static neighbour tables.

Runs as root inside the swarm container; everything lives in the container's
own network namespace, never the host's. Commands go to iproute2 in batches
(ip -batch) so that bring-up time grows with the work, not with process starts.
"""
import ipaddress
import json
import re
import subprocess

NS_RE = re.compile(r"^swn\d+$")
BRIDGE_RE = re.compile(r"^(swcore|swg\d+)$")
UPLINK_RE = re.compile(r"^swg\d+u$")   # group-side end of a group's uplink veth; the core side is swg<g>c
VETH_RE = re.compile(r"^swn\d+h$")     # bridge-side end of a node's veth; the node side is its eth0


def run_batch(lines, netns=None, tool="ip"):
    """Feed lines to `ip -batch -` (or tc), optionally inside netns; stop on the first error."""
    if not lines:
        return
    cmd = [tool]
    if netns:
        cmd += ["-n", netns]
    cmd += ["-batch", "-"]
    p = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True)
    if p.returncode != 0:
        where = f" in {netns}" if netns else ""
        raise RuntimeError(f"{tool} -batch{where} failed:\n{p.stderr.strip()}")


def mac_of(ip):
    """Locally administered MAC derived from the IPv4 address, so neighbours can be set up front."""
    b = ipaddress.ip_address(ip).packed
    return "02:00:" + ":".join(f"{x:02x}" for x in b)


def node_bridge(topo, n):
    return "swcore" if topo["topology"] == "star" else f"swg{n['group']}"


def uplinks(topo):
    """(group-side, core-side, group bridge) veth names for a tree; none for a star."""
    if topo["topology"] != "tree":
        return []
    return [(f"swg{g}u", f"swg{g}c", f"swg{g}") for g in range(topo["groups"])]


def up(topo):
    nodes = topo["nodes"]
    plen = topo["prefixlen"]

    # 1. bridges, uplinks, namespaces and veth pairs, from the container's namespace
    host = []
    for br in topo["bridges"]:
        # mcast_snooping 0: multicast floods every port, as on a switch without IGMP snooping
        host += [f"link add {br} type bridge stp_state 0 forward_delay 0 mcast_snooping 0",
                 f"link set {br} addrgenmode none",
                 f"link set {br} up"]
    for gside, cside, gbr in uplinks(topo):
        host += [f"link add {gside} type veth peer name {cside}"]
        for dev, br in ((gside, gbr), (cside, "swcore")):
            host += [f"link set {dev} addrgenmode none", f"link set {dev} master {br}", f"link set {dev} up"]
    for n in nodes:
        host += [f"netns add {n['ns']}",
                 f"link add {n['veth']} type veth peer name eth0 address {mac_of(n['ip'])} netns {n['ns']}",
                 f"link set {n['veth']} addrgenmode none",
                 f"link set {n['veth']} master {node_bridge(topo, n)}",
                 f"link set {n['veth']} up"]
    run_batch(host)

    # 2. inside each namespace: address, links up, static neighbours (no ARP storms at scale).
    # addrgenmode none keeps IPv6 link-local addresses and their chatter off the links.
    # initcwnd: TCP's initial congestion and receive window on the route to the other nodes.
    for n in nodes:
        lines = ["link set lo up",
                 "link set eth0 addrgenmode none",
                 f"addr add {n['ip']}/{plen} dev eth0",
                 "link set eth0 up"]
        if topo.get("initcwnd"):
            net = ipaddress.ip_interface(f"{n['ip']}/{plen}").network
            w = topo["initcwnd"]
            lines.append(f"route replace {net} dev eth0 proto kernel scope link src {n['ip']} "
                         f"initcwnd {w} initrwnd {w}")
        lines += [f"neigh replace {m['ip']} lladdr {mac_of(m['ip'])} dev eth0 nud permanent"
                  for m in nodes if m is not n]
        run_batch(lines, netns=n["ns"])


def existing():
    """Our namespaces, and our bridges, uplink veths and node veths that exist now, found by name."""
    ns = subprocess.run(["ip", "-j", "netns", "list"], text=True, capture_output=True, check=True).stdout
    names = [e["name"] for e in json.loads(ns or "[]") if NS_RE.match(e["name"])]
    links = json.loads(subprocess.run(["ip", "-j", "link", "show"], text=True,
                                      capture_output=True, check=True).stdout or "[]")
    bridges = [e["ifname"] for e in links if BRIDGE_RE.match(e["ifname"])]
    veths = [e["ifname"].split("@")[0] for e in links
             if UPLINK_RE.match(e["ifname"].split("@")[0]) or VETH_RE.match(e["ifname"].split("@")[0])]
    return sorted(names, key=lambda s: int(s[3:])), bridges + veths


def down():
    """Remove every swarm veth (a pair goes with either end), namespace and bridge, by name. The
    veths first: a namespace the kernel still holds once its name is gone (processes left in it, or
    IP fragments waiting in it to be put together) would keep its node's pair, and the next up
    could not make it again. Processes in the nodes must be gone first (cgroup.destroy)."""
    names, links = existing()
    veths = [x for x in links if UPLINK_RE.match(x) or VETH_RE.match(x)]
    bridges = [x for x in links if BRIDGE_RE.match(x)]
    run_batch([f"link del {v}" for v in veths] + [f"netns del {n}" for n in names] +
              [f"link del {b}" for b in bridges])
    return len(names), len(bridges)
