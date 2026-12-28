"""Network namespaces, veth pairs, routes and static neighbour tables.

Runs as root inside the container; nothing goes into the host's namespaces. Every node of emulator/network.py's graph
is a network namespace, and so is the router between them ("wan"); every node's link a veth pair made with its ends in
the node's namespace and the router's; every end of a link gets its netem qdisc (network.py's shaping). Commands go
to iproute2 in batches (ip -batch, tc -batch), worked out from the cluster first (up_batches), one per
namespace, so that bring-up time grows with the work, not with process starts; the namespaces' batches
run side by side (each_netns()), as they touch nothing of each other's. Every iproute2 process is in a process
group of its own, so that a Ctrl-C at the terminal does not cut a bring-up or a teardown short (the Python
side holds it back until it is over, common/signals.py).
"""
import json
import re
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from emulator import network

# The router's namespace forwards, and takes a packet whatever its source: with the source looked up (rp_filter), a path
# cut one way (cut()) would be cut the other way too. Its links take the default's as they are made
ROUTER_SYSCTL = {"net.ipv4.ip_forward": "1", "net.ipv4.conf.all.rp_filter": "0", "net.ipv4.conf.default.rp_filter": "0"}


POOL = 32         # iproute2 processes at once


def each_netns(fn, items):
    """fn(item) for every item, POOL at a time (one iproute2 process each, in its namespace); their results in
    order; the first error raised once all are done"""
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(POOL, len(items))) as ex:
        return list(ex.map(fn, items))


def run_batch(lines, netns=None, tool="ip", force=False):
    """Feed lines to `ip -batch -` (or tc), optionally inside netns; stop on the first error, or with
    force go on past errors (RuntimeError at the end all the same)."""
    if not lines:
        return
    cmd = [tool]
    if netns:
        cmd += ["-n", netns]
    if force:
        cmd.append("-force")
    cmd += ["-batch", "-"]
    p = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, process_group=0)
    if p.returncode != 0:
        where = f" in {netns}" if netns else ""
        raise RuntimeError(f"{tool} -batch{where} failed:\n{p.stderr.strip()}")


def ip_json(args, netns=None):
    cmd = ["ip"] + (["-n", netns] if netns else []) + ["-j"] + args
    return json.loads(subprocess.run(cmd, text=True, capture_output=True, check=True, process_group=0).stdout or "[]")


def sysctl(netns, values):
    """Set kernel settings in netns: the container's /proc/sys is read-only, a namespace's own
    mount of /proc is not (ip netns exec gives the command a mount namespace of its own)."""
    sets = " ".join(f"{k}={v}" for k, v in values.items())
    subprocess.run(["ip", "netns", "exec", netns, "sh", "-c", f"mount -t proc proc /proc && sysctl -qw {sets}"],
                   check=True, capture_output=True, text=True, process_group=0)


def read_sysctl(netns, key):
    path = "/proc/sys/" + key.replace(".", "/")
    return subprocess.run(["ip", "netns", "exec", netns, "cat", path],
                          check=True, capture_output=True, text=True, process_group=0).stdout.strip()


def up_batches(cluster):
    """what bringing the network of cluster up runs: the container's namespace's two batches (the namespaces, the veth
    pairs) and each namespace's ({ns: lines})"""
    nodes = cluster["nodes"]
    by_netns = {n["ns"]: [] for n in nodes} | {network.WAN: []}     # each namespace's batch

    # 1. namespaces and veth pairs, from the container's namespace (each end made in its own)
    spaces, pairs = [f"netns add {ns}" for ns in by_netns], []
    for ln in cluster["links"]:
        a, b = ln["ends"]
        ea, eb = (f"name {e['dev']} netns {e['ns']} address {e['mac']}" for e in (a, b))
        pairs.append(f"link add {ea} type veth peer {eb}")

    # 2. every link's two ends: an address each in its /31, up. addrgenmode none: no IPv6 link-local addresses and their
    # chatter on the links
    for ln in cluster["links"]:
        for e in ln["ends"]:
            by_netns[e["ns"]] += [f"link set dev {e['dev']} addrgenmode none", f"addr add {e['ip']}/31 dev {e['dev']}",
                                  f"link set dev {e['dev']} up"]

    # 3. nodes: the default route through the router's end of their link
    for n in nodes:
        by_netns[n["ns"]] += ["link set dev lo up", f"route replace default via {n['gateway']} dev {network.NODE_DEV}"]

    # 4. static neighbours: no ARP at scale
    for ns, entries in network.neighbours(cluster).items():
        by_netns[ns] += [f"neigh replace {ip} lladdr {mac} dev {dev} nud permanent" for ip, dev, mac in entries]
    return spaces, pairs, by_netns


def up(cluster):
    spaces, pairs, by_netns = up_batches(cluster)
    run_batch(spaces)
    sysctl(network.WAN, ROUTER_SYSCTL)
    run_batch(pairs)
    each_netns(lambda e: run_batch(e[1], netns=e[0]), by_netns.items())
    for key, want in ROUTER_SYSCTL.items():
        if read_sysctl(network.WAN, key) != want:
            raise RuntimeError(f"{network.WAN}: {key} is not {want}")
    wait_up(cluster)


def shape(cluster):
    """every link's netem qdiscs (network.py, shaping), a tc batch a namespace"""
    each_netns(lambda e: run_batch(e[1], netns=e[0], tool="tc"), network.shaping(cluster).items())


def cut(cluster, no, a, b, oneway=False):
    """cut number no begins: the router drops what the nodes a send the nodes b, and the other way unless oneway"""
    run_batch(network.cut_lines(cluster, no, a, b, oneway)[0], netns=network.WAN)


def heal(cluster, no, a, b, oneway=False):
    """... and ends"""
    run_batch(network.cut_lines(cluster, no, a, b, oneway)[1], netns=network.WAN)


def wait_up(cluster, timeout=10.0):
    """Until every link's ends are up. The kernel turns a device's carrier on later, in a work
    item that runs at most once a second (linkwatch), and only then gives it its qdisc: until
    then whatever it sends is dropped (the first pings after a bring-up were lost)."""
    want = {}
    for ln in cluster["links"]:
        for e in ln["ends"]:
            want.setdefault(e["ns"], set()).add(e["dev"])
    end = time.monotonic() + timeout

    def up_in(ns):
        return {x["ifname"].split("@")[0] for x in ip_json(["link", "show"], ns) if x.get("operstate") == "UP"}
    while want:
        for ns, up in zip(list(want), each_netns(up_in, list(want)), strict=True):
            want[ns] -= up
            if not want[ns]:
                del want[ns]
        if want and time.monotonic() > end:
            raise RuntimeError(f"links not up after {timeout:g} s: {sorted(want.items())[:5]}")
        if want:
            time.sleep(0.05)


def existing():
    """Our namespaces (the nodes and the router) that exist now, found by name."""
    names = [e["name"] for e in ip_json(["netns", "list"]) if network.NETNS_RE.match(e["name"])]
    return sorted(names, key=lambda s: (re.sub(r"\d", "", s), int(re.sub(r"\D", "", s) or 0)))


def link_stats(netns):
    """{device: its stats64 (rx and tx bytes and packets, ...)} in netns."""
    return {e["ifname"]: e["stats64"] for e in ip_json(["-s", "link", "show"], netns)}


def down():
    """Remove every namespace of the emulator's, and first the veths in the router's (an end takes its pair along): a
    namespace the kernel still holds once its name is gone (processes left in it, or IP fragments waiting in it to be
    put together) would keep its veths, and the next up could not make them again. Processes in the nodes must be gone
    first (cgroup.destroy). Goes on past what it cannot remove; returns how many namespaces there were and what could
    not be removed."""
    names = existing()
    left = []
    if network.WAN in names:
        try:
            devs = [e["ifname"].split("@")[0] for e in ip_json(["link", "show"], network.WAN)]
            run_batch([f"link del dev {d}" for d in devs if d != "lo"], netns=network.WAN, force=True)
        except (RuntimeError, OSError, subprocess.CalledProcessError, ValueError) as e:
            left.append(f"links in {network.WAN} ({str(e).strip()[:200]})")
    try:
        run_batch([f"netns del {n}" for n in names], force=True)
    except (RuntimeError, OSError) as e:
        left.append(f"namespaces ({str(e).strip()[:300]})")
    return len(names), left
