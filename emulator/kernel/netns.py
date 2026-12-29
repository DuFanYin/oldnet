"""Network namespaces, veth pairs, routes and static neighbour tables.

Runs as root inside the container; nothing goes into the host's namespaces. Every node of the cluster's graph
(emulator/cluster/network.py) is a network namespace, and so is the router between them ("wan"); a node's link is a veth
pair between the two, with a netem qdisc on each end (qdisc_lines(), there).

Commands go to iproute2 in batches, one a namespace (up_batches), a few at a time (side_by_side). A command enters a
namespace by nsenter, its network alone: `ip -n` would make it a mount namespace too, a copy of every mount, under the
whole host's lock. Every iproute2 process is in a process group of its own, so that a Ctrl-C at the terminal does not
cut a bring-up or a teardown short (common/signals.py holds it back on the Python side).
"""

import json
import re
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from emulator.cluster import network
from emulator.cluster.cluster import Cluster
from emulator.cluster.names import NETNS_RE, WAN
from emulator.host.facts import mounts
from emulator.kernel import side_by_side

# The router's namespace forwards, and takes a packet whatever its source: with the source looked up (rp_filter), a path
# cut one way (cut()) would be cut the other way too. Its links take the default's as they are made
ROUTER_SYSCTL = {"net.ipv4.ip_forward": "1", "net.ipv4.conf.all.rp_filter": "0", "net.ipv4.conf.default.rp_filter": "0"}


NAMES = Path("/run/netns")  # where iproute2 keeps the namespaces' names, a file each


def hold_names() -> None:
    """A memory file system for the namespaces' names, unless there is one: the container's own is on the host's root
    disk. It stays when they are gone"""
    at = [m.type for m in mounts() if m.target == str(NAMES)]
    if not at or at[-1] != "tmpfs":
        NAMES.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["mount", "-t", "tmpfs", "-o", "mode=0755", "oldnet-netns", str(NAMES)],
            check=True,
            capture_output=True,
            text=True,
            process_group=0,
        )


def inside(netns: str | None) -> list[str]:
    """what begins a command run in netns (None: where we are)"""
    return ["nsenter", f"--net={NAMES / netns}"] if netns else []


def run_batch(lines: Sequence[str], netns: str | None = None, tool: str = "ip", force: bool = False) -> None:
    """Feed lines to `ip -batch -` (or tc), optionally inside netns; stop on the first error, or with
    force go on past errors (RuntimeError at the end all the same)."""
    if not lines:
        return
    cmd = [*inside(netns), tool]
    if force:
        cmd.append("-force")
    cmd += ["-batch", "-"]
    p = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, process_group=0)
    if p.returncode != 0:
        where = f" in {netns}" if netns else ""
        raise RuntimeError(f"{tool} -batch{where} failed:\n{p.stderr.strip()}")


def ip_json(args: list[str], netns: str | None = None) -> list[dict[str, Any]]:
    cmd = [*inside(netns), "ip", "-j", *args]
    return json.loads(subprocess.run(cmd, text=True, capture_output=True, check=True, process_group=0).stdout or "[]")


def sysctl(netns: str, values: dict[str, str]) -> None:
    """Set kernel settings in netns: the container's /proc/sys is read-only, a namespace's own
    mount of /proc is not (ip netns exec gives the command a mount namespace of its own)."""
    sets = " ".join(f"{k}={v}" for k, v in values.items())
    subprocess.run(
        ["ip", "netns", "exec", netns, "sh", "-c", f"mount -t proc proc /proc && sysctl -qw {sets}"],
        check=True,
        capture_output=True,
        text=True,
        process_group=0,
    )


def read_sysctl(netns: str, key: str) -> str:
    path = "/proc/sys/" + key.replace(".", "/")
    return subprocess.run(
        ["ip", "netns", "exec", netns, "cat", path], check=True, capture_output=True, text=True, process_group=0
    ).stdout.strip()


def up_batches(cluster: Cluster) -> tuple[list[str], list[str], dict[str, list[str]]]:
    """what bringing the network of cluster up runs: the container's namespace's two batches (the namespaces, the veth
    pairs) and each namespace's ({ns: lines})"""
    by_netns: dict[str, list[str]] = {n.ns: [] for n in cluster.nodes} | {WAN: []}  # each namespace's batch

    # 1. namespaces and veth pairs, from the container's namespace (each end made in its own)
    spaces, pairs = [f"netns add {ns}" for ns in by_netns], []
    for link in cluster.links:
        node, router = (f"name {e.dev} netns {e.ns} address {e.mac}" for e in (link.node, link.router))
        pairs.append(f"link add {node} type veth peer {router}")

    # 2. every link's two ends: an address each in its /31, up. addrgenmode none: no IPv6 link-local addresses and their
    # chatter on the links
    for link in cluster.links:
        for e in (link.node, link.router):
            by_netns[e.ns] += [
                f"link set dev {e.dev} addrgenmode none",
                f"addr add {e.ip}/{network.PREFIX} dev {e.dev}",
                f"link set dev {e.dev} up",
            ]

    # 3. nodes: the default route through the router's end of their link
    for n in cluster.nodes:
        by_netns[n.ns] += ["link set dev lo up", f"route replace default via {n.gateway} dev {network.NODE_DEV}"]

    # 4. static neighbours: no ARP at scale
    for ns, entries in network.neighbours(cluster.links).items():
        by_netns[ns] += [f"neigh replace {ip} lladdr {mac} dev {dev} nud permanent" for ip, dev, mac in entries]
    return spaces, pairs, by_netns


def up(cluster: Cluster) -> None:
    spaces, pairs, by_netns = up_batches(cluster)
    hold_names()
    run_batch(spaces)
    sysctl(WAN, ROUTER_SYSCTL)
    run_batch(pairs)
    side_by_side(lambda e: run_batch(e[1], netns=e[0]), by_netns.items())
    for key, want in ROUTER_SYSCTL.items():
        if read_sysctl(WAN, key) != want:
            raise RuntimeError(f"{WAN}: {key} is not {want}")
    wait_up(cluster)


def shape(cluster: Cluster) -> None:
    """every link's netem qdiscs (network.py, qdisc_lines), a tc batch a namespace"""
    side_by_side(lambda e: run_batch(e[1], netns=e[0], tool="tc"), network.qdisc_lines(cluster).items())


def cut(cluster: Cluster, no: int, a: Sequence[int], b: Sequence[int], oneway: bool = False) -> None:
    """cut number no begins: the router drops what the nodes a send the nodes b, and the other way unless oneway"""
    run_batch(network.cut_lines(cluster, no, a, b, oneway)[0], netns=WAN)


def heal(cluster: Cluster, no: int, a: Sequence[int], b: Sequence[int], oneway: bool = False) -> None:
    """cut number no ends (cut()'s arguments)"""
    run_batch(network.cut_lines(cluster, no, a, b, oneway)[1], netns=WAN)


def wait_up(cluster: Cluster, timeout: float = 10.0) -> None:
    """Until every link's ends are up. The kernel turns a device's carrier on in a work item that runs at most once a
    second (linkwatch): until then whatever the device sends is dropped."""
    want: dict[str, set[str]] = {}
    for link in cluster.links:
        for e in (link.node, link.router):
            want.setdefault(e.ns, set()).add(e.dev)
    end = time.monotonic() + timeout

    def up_in(ns: str) -> set[str]:
        return {x["ifname"].split("@")[0] for x in ip_json(["link", "show"], ns) if x.get("operstate") == "UP"}

    while want:
        for ns, up in zip(list(want), side_by_side(up_in, list(want)), strict=True):
            want[ns] -= up
            if not want[ns]:
                del want[ns]
        if want and time.monotonic() > end:
            raise RuntimeError(f"links not up after {timeout:g} s: {sorted(want.items())[:5]}")
        if want:
            time.sleep(0.05)


def existing() -> list[str]:
    """Our namespaces (the nodes and the router) that exist now, found by name."""
    names = [e["name"] for e in ip_json(["netns", "list"]) if NETNS_RE.match(e["name"])]
    return sorted(names, key=lambda s: (re.sub(r"\d", "", s), int(re.sub(r"\D", "", s) or 0)))


def link_stats(netns: str) -> dict[str, Any]:
    """{device: its stats64 (rx and tx bytes and packets, ...)} in netns."""
    return {e["ifname"]: e["stats64"] for e in ip_json(["-s", "link", "show"], netns)}


def down() -> tuple[int, list[str]]:
    """Remove every namespace of the emulator's, and first the veths in the router's (an end takes its pair along): a
    namespace the kernel still holds once its name is gone (processes left in it, or IP fragments waiting in it to be
    put together) would keep its veths, and the next up could not make them again. Processes in the nodes must be gone
    first (cgroup.destroy). Goes on past what it cannot remove; returns how many namespaces there were and what could
    not be removed."""
    names = existing()
    left = []
    if WAN in names:
        try:
            devs = [e["ifname"].split("@")[0] for e in ip_json(["link", "show"], WAN)]
            run_batch([f"link del dev {d}" for d in devs if d != "lo"], netns=WAN, force=True)
        except (RuntimeError, OSError, subprocess.CalledProcessError, ValueError) as e:
            left.append(f"links in {WAN} ({str(e).strip()[:200]})")
    try:
        run_batch([f"netns del {n}" for n in names], force=True)
    except (RuntimeError, OSError) as e:
        left.append(f"namespaces ({str(e).strip()[:300]})")
    return len(names), left
