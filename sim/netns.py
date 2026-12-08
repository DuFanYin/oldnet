"""Network namespaces, veth pairs, bridges, routes and static neighbour tables.

Runs as root inside the swarm container; nothing goes into the host's namespaces. Every node and
every switch of sim/network.py's graph is a network namespace; every link a veth pair made with
its ends in their two namespaces. Commands go to iproute2 in batches (ip -batch), one per
namespace, so that bring-up time grows with the work, not with process starts.
"""
import json
import re
import subprocess
import time

from sim import network

SWITCH_RE = re.compile(r"^(leaf\d+|spine\d+|core)$")    # access switches, spines, the core
NS_RE = re.compile(r"^(n\d+|leaf\d+|spine\d+|core)$")  # and the nodes

# Kernel settings of a switch's namespace. Forwarding; ECMP by addresses (the engine's connections
# between switches are between different node pairs anyway) with a fixed seed, so that a pair takes
# the same spine every time; a next hop whose link lost its carrier not used (a switch next to a
# link that went down stops using it at once, engine/faults.py; the others wait for the routes).
# rp_filter stays as the namespace has it (checked: not strict).
SWITCH_SYSCTL = {"net.ipv4.ip_forward": "1", "net.ipv4.fib_multipath_hash_policy": "0",
                 "net.ipv4.fib_multipath_hash_seed": "1", "net.ipv4.conf.all.ignore_routes_with_linkdown": "1"}

# IGMP snooping, as on managed switches: multicast goes only to the ports whose nodes joined its
# group. A bridge floods all multicast until the querier has waited one response interval for the
# reports: 1 s instead of the default 10. The querier's first queries 1 s apart instead of 31: the
# bridges trust no querier before they have heard one.
SNOOP = "mcast_snooping 1 mcast_query_response_interval 100"
QUERIER_OPTS = ("mcast_querier 1 mcast_query_use_ifaddr 1 mcast_startup_query_interval 100 "
                "mcast_startup_query_count 5")


def run_batch(lines, netns=None, tool="ip"):
    """Feed lines to `ip -batch -` (or tc, or bridge), optionally inside netns; stop on the first error."""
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


def ip_json(args, netns=None):
    cmd = ["ip"] + (["-n", netns] if netns else []) + ["-j"] + args
    return json.loads(subprocess.run(cmd, text=True, capture_output=True, check=True).stdout or "[]")


def sysctl(netns, values):
    """Set kernel settings in netns: the container's /proc/sys is read-only, a namespace's own
    mount of /proc is not (ip netns exec gives the command a mount namespace of its own)."""
    sets = " ".join(f"{k}={v}" for k, v in values.items())
    subprocess.run(["ip", "netns", "exec", netns, "sh", "-c", f"mount -t proc proc /proc && sysctl -qw {sets}"],
                   check=True, capture_output=True, text=True)


def read_sysctl(netns, key):
    path = "/proc/sys/" + key.replace(".", "/")
    return subprocess.run(["ip", "netns", "exec", netns, "cat", path],
                          check=True, capture_output=True, text=True).stdout.strip()


def _leaf_lines(s, plen):
    """an access switch's bridge (the gateway) and the querier's bridge on a veth to it"""
    br, q, qa, qb = network.BRIDGE, network.QUERIER, network.QUERIER_PORT, network.QUERIER_UPLINK
    return [f"link add name {br} address {network.mac_of(s['gateway'])} type bridge stp_state 0 forward_delay 0 "
            f"{SNOOP} mcast_querier 0",
            f"addr add {s['gateway']}/{plen} dev {br}",
            f"link add name {q} type bridge stp_state 0 forward_delay 0 {SNOOP} {QUERIER_OPTS}",
            f"addr add {s['querier']}/32 dev {q}",
            f"link add name {qa} type veth peer name {qb}",
            f"link set dev {qa} master {q}",
            f"link set dev {qb} master {br}",
            # not a multicast router port: no copy of every group's traffic to the querier
            f"link set dev {qb} type bridge_slave mcast_router 0"] + \
           [f"link set dev {d} addrgenmode none" for d in (br, q, qa, qb)] + \
           [f"link set dev {d} up" for d in (q, qa, qb, br)]


def up(topo):
    nodes, plen = topo["nodes"], topo["prefixlen"]
    switches = topo["switches"]
    by_ns = {n["ns"]: [] for n in nodes} | {s["name"]: [] for s in switches}     # each namespace's batch

    # 1. namespaces and veth pairs, from the container's namespace (each end made in its own)
    host = [f"netns add {ns}" for ns in by_ns]
    for ln in topo["links"]:
        a, b = ln["ends"]
        ea, eb = (f"name {e['dev']} netns {e['ns']}" + (f" address {e['mac']}" if e["mac"] else "") for e in (a, b))
        host.append(f"link add {ea} type veth peer {eb}")
    run_batch(host)

    # 2. access switches' bridges; the nodes' ports, with a static forwarding entry each (an idle
    # node's would age out, and then traffic to it flood); fabric links' addresses. addrgenmode none
    # everywhere: no IPv6 link-local addresses and their chatter on the links.
    fdb = {}
    for s in switches:
        if "subnet" in s:
            by_ns[s["name"]] += _leaf_lines(s, plen)
    for ln in topo["links"]:
        a, b = ln["ends"]
        for e in (a, b):
            by_ns[e["ns"]].append(f"link set dev {e['dev']} addrgenmode none")
        if ln["kind"] == "access":
            by_ns[b["ns"]] += [f"link set dev {b['dev']} master {network.BRIDGE}", f"link set dev {b['dev']} up"]
            fdb.setdefault(b["ns"], []).append(f"fdb replace {a['mac']} dev {b['dev']} master static")
        else:
            for e in (a, b):
                by_ns[e["ns"]] += [f"addr add {e['ip']}/31 dev {e['dev']}", f"link set dev {e['dev']} up"]

    # 3. nodes: address, the default route through the gateway; the initial windows on both routes
    w = topo.get("initcwnd")
    win = f" initcwnd {w} initrwnd {w}" if w else ""
    for n in nodes:
        b = by_ns[n["ns"]]
        b += ["link set dev lo up", f"addr add {n['ip']}/{plen} dev eth0", "link set dev eth0 up"]
        if w:
            subnet = switches[n["leaf"]]["subnet"]
            b.append(f"route replace {subnet} dev eth0 proto kernel scope link src {n['ip']}{win}")
        if topo["leaves"] > 1:
            b.append(f"route replace default via {n['gateway']} dev eth0{win}")

    # 4. switches' routes to the other segments (several next hops: ECMP)
    for sw, table in topo["routes"].items():
        for prefix, hops in table.items():
            via = " ".join(f"nexthop via {h}" for h in hops) if len(hops) > 1 else f"via {hops[0]}"
            by_ns[sw].append(f"route replace {prefix} {via}")

    # 5. static neighbours: no ARP at scale
    for ns, entries in network.neighbours(topo, nodes).items():
        by_ns[ns] += [f"neigh replace {ip} lladdr {mac} dev {dev} nud permanent" for ip, dev, mac in entries]

    for s in switches:
        sysctl(s["name"], SWITCH_SYSCTL)
    for ns, lines in by_ns.items():
        run_batch(lines, netns=ns)
    for ns, lines in fdb.items():
        run_batch(lines, netns=ns, tool="bridge")
    for s in switches:
        for key, want in SWITCH_SYSCTL.items():
            if read_sysctl(s["name"], key) != want:
                raise RuntimeError(f"{s['name']}: {key} is not {want}")
        if read_sysctl(s["name"], "net.ipv4.conf.all.rp_filter") == "1":
            raise RuntimeError(f"{s['name']}: strict rp_filter would drop ECMP's asymmetric paths")
    wait_up(topo)


def wait_up(topo, timeout=10.0):
    """Until every link's ends are up. The kernel turns a device's carrier on later, in a work
    item that runs at most once a second (linkwatch), and only then gives it its qdisc: until
    then whatever it sends is dropped (the first pings after a bring-up were lost)."""
    want = {}
    for ln in topo["links"]:
        for e in ln["ends"]:
            want.setdefault(e["ns"], set()).add(e["dev"])
    end = time.monotonic() + timeout
    while want:
        for ns in list(want):
            up = {x["ifname"].split("@")[0] for x in ip_json(["link", "show"], ns) if x.get("operstate") == "UP"}
            want[ns] -= up
            if not want[ns]:
                del want[ns]
        if want and time.monotonic() > end:
            raise RuntimeError(f"links not up after {timeout:g} s: {sorted(want.items())[:5]}")
        if want:
            time.sleep(0.05)


def existing():
    """Our namespaces (nodes and switches) that exist now, found by name."""
    names = [e["name"] for e in ip_json(["netns", "list"]) if NS_RE.match(e["name"])]
    return sorted(names, key=lambda s: (re.sub(r"\d", "", s), int(re.sub(r"\D", "", s) or 0)))


def link_stats(netns):
    """{device: its stats64 (rx and tx bytes and packets, ...)} in netns."""
    return {e["ifname"]: e["stats64"] for e in ip_json(["-s", "link", "show"], netns)}


def down():
    """Remove every swarm namespace, and first the veths in the switches' (an end takes its pair
    along): a namespace the kernel still holds once its name is gone (processes left in it, or IP
    fragments waiting in it to be put together) would keep its veths, and the next up could not
    make them again. Processes in the nodes must be gone first (cgroup.destroy)."""
    names = existing()
    skip = {"lo", network.QUERIER_UPLINK}           # the querier's veth goes with its other end
    for sw in filter(SWITCH_RE.match, names):
        devs = [e["ifname"].split("@")[0] for e in ip_json(["link", "show"], sw)]
        run_batch([f"link del dev {d}" for d in devs if d not in skip], netns=sw)
    run_batch([f"netns del {n}" for n in names])
    return len(names)
