"""Is the network that is up the one its graph describes (emulator/network.py)? Run inside the container as root,
with something up:

  uv run -m emulator up && uv run -m emulator verify; uv run -m emulator down

It reads back every namespace's routes, neighbours, qdiscs, bridge ports and addresses against the graph; pings every
node from every other (beyond 15 nodes, a sample), each reply's TTL and round trip against the path; pings every
fabric link; and checks that multicast reaches only the nodes that joined its group. Results in
runs/emulator/cluster-<config name>-<time>/; exit status 1 if anything is off.
"""
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from emulator import ACTIVE, launch, netns, network
from emulator import harness as h
from emulator.config import rate_bps, time_us

# a round trip may take this much longer than its links' delays (scheduling, serialisation)
RTT_SLACK_US, RTT_SLACK = 150, 0.05
GROUP, PORT = "239.193.0.1", 7300
SENT = 1000             # datagrams of 8 KB: 6 IP fragments each

RECV = ("import socket,struct,sys\n"
        "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
        "s.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)\n"
        f"s.bind(('{GROUP}',{PORT}))\n"
        "s.setsockopt(socket.IPPROTO_IP,socket.IP_ADD_MEMBERSHIP,"
        f"struct.pack('4s4s',socket.inet_aton('{GROUP}'),socket.inet_aton(sys.argv[1])))\n"
        "s.settimeout(8)\nn=0\n"
        "try:\n  while True: s.recv(65536); n+=1\n"
        "except socket.timeout: pass\nprint(n)\n")
SEND = ("import socket,sys,time\n"
        "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)\n"
        "s.setsockopt(socket.IPPROTO_IP,socket.IP_MULTICAST_IF,socket.inet_aton(sys.argv[1]))\n"
        "s.setsockopt(socket.IPPROTO_IP,socket.IP_MULTICAST_TTL,1)\n"
        f"for i in range({SENT}):\n  s.sendto(b'x'*8192,('{GROUP}',{PORT})); time.sleep(0.001)\n")


def tc_json(ns):
    out = subprocess.run(["tc", "-n", ns, "-j", "qdisc", "show"], text=True, capture_output=True, check=True).stdout
    return json.loads(out or "[]")


def readback(cluster):
    """what differs between the namespaces and the graph"""
    bad = []
    nodes = cluster["nodes"]
    want_neigh = {ns: sorted(v) for ns, v in network.neighbours(cluster, nodes).items()}
    ends = {}           # ns -> {dev: (link, end)}
    for ln in cluster["links"]:
        for e in ln["ends"]:
            ends.setdefault(e["ns"], {})[e["dev"]] = (ln, e)
    leaves = {s["name"]: s for s in cluster["switches"] if "subnet" in s}
    for ns, devs in ends.items():
        links = {x["ifname"].split("@")[0]: x for x in netns.ip_json(["link", "show"], ns)}
        addrs = {x["ifname"]: {f"{a['local']}/{a['prefixlen']}" for a in x.get("addr_info", [])
                               if a["family"] == "inet"} for x in netns.ip_json(["addr", "show"], ns)}
        qd = {q["dev"]: q for q in tc_json(ns) if q.get("root")}
        for dev, (ln, e) in devs.items():
            if dev not in links:
                bad.append(f"{ns}: no {dev}")
                continue
            if e["mac"] and links[dev]["address"] != e["mac"]:
                bad.append(f"{ns}/{dev}: MAC {links[dev]['address']}, not {e['mac']}")
            if ln["kind"] == "access" and ns in leaves and links[dev].get("master") != network.BRIDGE:
                bad.append(f"{ns}/{dev}: not a port of {network.BRIDGE}")
            if e["ip"]:
                plen = 31 if ln["kind"] == "fabric" else cluster["prefixlen"]
                if f"{e['ip']}/{plen}" not in addrs.get(dev, set()):
                    bad.append(f"{ns}/{dev}: no address {e['ip']}/{plen}")
            q = qd.get(dev)
            sh = ln["shaping"]
            if not q or q["kind"] != "netem":
                bad.append(f"{ns}/{dev}: no netem")
                continue
            o = q["options"]
            if abs(o["delay"]["delay"] * 1e6 - time_us(sh["delay"])) > 1 or \
               abs(o["delay"]["jitter"] * 1e6 - time_us(sh["jitter"])) > 1 or \
               abs(o["rate"]["rate"] * 8 - rate_bps(sh["rate"])) > 0.01 * rate_bps(sh["rate"]):
                bad.append(f"{ns}/{dev}: netem {o['delay']} {o['rate']}, not {sh}")
        if ns in leaves:
            s = leaves[ns]
            if f"{s['gateway']}/{cluster['prefixlen']}" not in addrs.get(network.BRIDGE, set()):
                bad.append(f"{ns}: the gateway's address is not on {network.BRIDGE}")
            if links.get(network.BRIDGE, {}).get("address") != network.mac_of(s["gateway"]):
                bad.append(f"{ns}: {network.BRIDGE} has not the gateway's MAC")
        # routes: every prefix not on a link, with its next hop
        got = {r["dst"]: r["gateway"] for r in netns.ip_json(["route", "show"], ns) if "gateway" in r}
        if ns in cluster["routes"]:
            want = cluster["routes"][ns]
        else:
            n = next(n for n in nodes if n["ns"] == ns)
            want = {"default": n["gateway"]} if cluster["leaves"] > 1 else {}
        if got != want:
            bad.append(f"{ns}: routes {got}, not {want}")
        neigh = sorted((x["dst"], x["dev"], x["lladdr"])
                       for x in netns.ip_json(["neigh", "show", "nud", "permanent"], ns))
        if neigh != want_neigh.get(ns, []):
            bad.append(f"{ns}: {len(neigh)} static neighbours, not the {len(want_neigh.get(ns, []))} of the graph")
    return bad


def ping(argv):
    out = subprocess.run(argv, text=True, capture_output=True).stdout
    ttl = next((int(w[4:]) for w in out.split() if w.startswith("ttl=")), None)
    rtt = next((float(line.split("=")[1].split("/")[0]) * 1000 for line in out.splitlines()
                if line.startswith("rtt")), None)
    return ttl, rtt


def expect_rtt_us(links):
    return 2 * sum(time_us(ln["shaping"]["delay"]) for ln in links)


def rtt_ok(got, want):
    return got is not None and want - 20 <= got <= want * (1 + RTT_SLACK) + RTT_SLACK_US


def pings(t, cluster):
    nodes = cluster["nodes"]
    if len(nodes) <= 15:
        pairs = [(a, b) for a in nodes for b in nodes if a is not b]
    else:   # every node to another of its access switch; the switches' first nodes to each other
        by_leaf = members(nodes)
        pairs = [(a, m[(i + 1) % len(m)]) for m in by_leaf for i, a in enumerate(m) if len(m) > 1]
        firsts = [m[0] for m in by_leaf]
        pairs += [(a, b) for a in firsts for b in firsts if a is not b]
    cmd = ["ping", "-n", "-c", "3", "-i", "0.2", "-W", "2"]
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda p: ping(launch.argv(cluster, p[0], cmd + [p[1]["ip"]])), pairs))
    bad, worst = [], 0.0
    for (a, b), (ttl, rtt) in zip(pairs, res, strict=True):
        path = network.path(cluster, nodes, a["id"], b["id"])
        want_ttl = 64 if a["leaf"] == b["leaf"] else 64 - (len(path) - 1)
        want = expect_rtt_us(path)
        if ttl != want_ttl or not rtt_ok(rtt, want):
            bad.append(f"node {a['id']} -> {b['id']}: ttl {ttl} (want {want_ttl}), rtt {rtt} us (want {want:.0f})")
        elif rtt:
            worst = max(worst, rtt / want if want else 0)
    t.log(f"pings: {len(pairs)} pairs, {len(pairs) - len(bad)} with the right TTL and round trip "
          f"(the slowest {worst:.3f} x its links' delays)")
    t.data["pings"] = {"pairs": len(pairs), "bad": bad}
    return bad


def fabric_pings(t, cluster):
    fab = [ln for ln in cluster["links"] if ln["kind"] == "fabric"]
    cmd = ["ping", "-n", "-c", "3", "-i", "0.2", "-W", "2"]
    with ThreadPoolExecutor(max_workers=16) as ex:
        res = list(ex.map(lambda ln: ping(["ip", "netns", "exec", ln["ends"][0]["ns"]] + cmd + [ln["ends"][1]["ip"]]),
                          fab))
    bad = [f"{ln['ends'][0]['ns']} -> {ln['ends'][1]['ns']}: rtt {rtt} us (want {expect_rtt_us([ln]):.0f})"
           for ln, (_, rtt) in zip(fab, res, strict=True) if not rtt_ok(rtt, expect_rtt_us([ln]))]
    if fab:
        t.log(f"fabric links: {len(fab)}, {len(fab) - len(bad)} with the right round trip")
    return bad


def tx_packets(cluster):
    """packets every link end sent, and what the access switches' bridges took in themselves"""
    out = {}
    for ns in {e["ns"] for ln in cluster["links"] for e in ln["ends"]} | {s["name"] for s in cluster["switches"]}:
        for dev, st in netns.link_stats(ns).items():
            out[(ns, dev)] = (st["tx"]["packets"], st["rx"]["packets"])
    return out


def members(nodes):
    """each access switch's nodes, in order"""
    out = [[] for _ in range(max(n["leaf"] for n in nodes) + 1)]
    for n in nodes:
        out[n["leaf"]].append(n)
    return out


def multicast(t, cluster):
    """in access switch 0: its second node joins, its first sends, its third does not join; and a node elsewhere"""
    by_leaf = members(cluster["nodes"])
    if len(by_leaf[0]) < 3:
        t.log("multicast: skipped (fewer than 3 nodes on access switch 0)")
        return []
    sender, member = by_leaf[0][0], by_leaf[0][1]
    others = [by_leaf[0][2]] + ([by_leaf[1][0]] if len(by_leaf) > 1 else [])
    rp = subprocess.Popen(launch.argv(cluster, member, ["python3", "-c", RECV, member["ip"]]),
                          stdout=subprocess.PIPE, text=True)
    time.sleep(3)                                   # the join's report; the querier's response interval
    before = tx_packets(cluster)
    subprocess.run(launch.argv(cluster, sender, ["python3", "-c", SEND, sender["ip"]]), check=True)
    got = int(rp.communicate()[0].strip() or 0)
    after = tx_packets(cluster)
    delta = {k: (after[k][0] - before[k][0], after[k][1] - before[k][1]) for k in after if k in before}
    port = {ln["ends"][0]["ns"]: (ln["ends"][1]["ns"], ln["ends"][1]["dev"])
            for ln in cluster["links"] if ln["kind"] == "access"}
    towards = {n["id"]: delta[port[n["ns"]]][0] for n in [member] + others}
    fabric = sum(delta[(e["ns"], e["dev"])][0] for ln in cluster["links"] if ln["kind"] == "fabric" for e in ln["ends"])
    leaf0 = network.leaf_name(0)
    bridge_in = delta[(leaf0, network.BRIDGE)][1]
    querier = delta[(leaf0, network.QUERIER_UPLINK)][0]
    t.log(f"multicast: node {member['id']} joined and received {got} of {SENT}; packets towards node "
          + ", ".join(f"{i} {v}" for i, v in towards.items())
          + f"; fabric links {fabric}; into {leaf0}'s bridge {bridge_in}; to its querier {querier}")
    t.data["multicast"] = {"received": got, "towards": towards, "fabric": fabric, "bridge_in": bridge_in,
                           "querier": querier}
    bad = []
    if got != SENT:
        bad.append(f"multicast: the member received {got} of {SENT}")
    for n in others:
        if towards[n["id"]] > 20:           # queries and reports only
            bad.append(f"multicast: {towards[n['id']]} packets towards node {n['id']}, which did not join")
    if fabric > 20 or bridge_in > 20:
        bad.append(f"multicast: {fabric} packets on fabric links, {bridge_in} into the bridge")
    return bad


def main():
    h.need_root("verify")
    h.end_on("verify")
    if not ACTIVE.exists():
        sys.exit("verify: nothing is up")
    cluster = json.loads(ACTIVE.read_text())["cluster"]
    launch.need()
    t = h.ExperimentTest(f"cluster-{cluster['name']}", "emulator")
    try:
        t.log(f"{cluster['name']}: {len(cluster['nodes'])} nodes, {cluster['topology']}, {cluster['leaves']} access "
              f"switch(es), {len(cluster['switches']) - cluster['leaves']} above")
        bad = readback(cluster)
        t.log(f"read back: {'as the graph' if not bad else f'{len(bad)} differences'}")
        bad += pings(t, cluster)
        bad += fabric_pings(t, cluster)
        bad += multicast(t, cluster)
        t.data["bad"] = bad
        for b in bad:
            t.log(f"FAIL {b}")
        t.log("PASS" if not bad else f"FAIL: {len(bad)} problems")
    finally:
        t.save()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
