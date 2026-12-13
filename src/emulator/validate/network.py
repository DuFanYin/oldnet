"""The network: ping between neighbours, one-way delays of 4 KB messages between all nodes at three
loads with the host CPU they cost, iperf3 with 16 flows (python -m emulator.validate network, dilation)."""
import json
import statistics
import sys
import time
from pathlib import Path

from emulator import network as netgraph
from emulator import stats
from emulator import topo as topomod
from emulator.harness import collect, node_usage, run_nodes, spawn, up
from emulator.validate.common import PROBE, fmt_stats, hist_merge, hist_stats, late, start_at, tree32


def frames(udp_payload, mtu=1500):
    """Ethernet frame lengths (as the qdisc counts them) of one UDP datagram."""
    data, out = udp_payload + 8, []
    while data > 0:
        n = min(mtu - 20, data)
        out.append(14 + 20 + n)
        data -= n
    return out


def expected_oneway_us(topo, payload, a, b):
    """Wall-clock one-way time from node a to node b on the shaped links of its path: delays plus
    serialization, the whole datagram on the first link, then one full frame on each later link
    (fragments pipeline)."""
    hops = [ln["shaping"] for ln in netgraph.path(topo, topo["nodes"], a, b)]
    f = frames(payload)
    delay = sum(topomod.time_us(h["delay"]) for h in hops)
    ser = (sum(f) * 8 / topomod.rate_bps(hops[0]["rate"]) * 1e6 +
           sum(max(f) * 8 / topomod.rate_bps(h["rate"]) * 1e6 for h in hops[1:]))
    return delay, delay + ser


def scaled(stats, f):
    """Histogram stats in emulated time (wall / dilation)."""
    return {k: (v if k == "count" else round(v / f, 1)) for k, v in stats.items()}


def net_checks(t, cfg):
    """ping, all-to-all one-way delays at three loads, iperf3. Everything reported in emulated
    time (wall clock / dilation); with dilation 1 the two are the same."""
    d = t.dur(10, 2)
    with up(t, cfg) as st:
        topo, nodes = st["topo"], st["topo"]["nodes"]
        f = topo["dilation"]
        hosts = Path(st["run_dir"]) / "hosts.tsv"
        cpus = stats.parse_list(topo["cpu"]["cpus"])
        acc, fab = topo["access"], topo["fabric"]
        t.log(f"== {topo['name']}: {len(nodes)} nodes, {topo['topology']}, {topo['leaves']} access switch(es); access "
              f"{acc['rate']} {acc['delay']}" + (f", fabric {fab['rate']} {fab['delay']}" if fab else "") +
              f"; netem; time dilation {f:g}")
        if f != 1:
            t.log(f"   all times below are wall clock / {f:g}")
        t.data["dilation"] = f

        t.log("== ping: node i -> i+1, 50 pings, one pair at a time (ms, emulated)")
        pings = []
        for n in nodes:
            m = nodes[(n["id"] + 1) % len(nodes)]
            far = n["leaf"] != m["leaf"]
            out = run_nodes(t, st, {n["id"]: ["ping", "-q", "-n", "-c", 50, "-i", round(0.01 * f, 3), m["ip"]]},
                            f"ping-{n['id']}", parse=False)[n["id"]]
            line = next(x for x in out.splitlines() if x.startswith("rtt"))
            mn, avg, mx, mdev = (float(x) / f for x in line.split("=")[1].split()[0].split("/"))
            loss = next(x for x in out.splitlines() if "packet loss" in x).split(",")[2].split()[0]
            exp = 2 * expected_oneway_us(topo, 56, n["id"], m["id"])[0] / 1000 / f
            pings.append({"from": n["id"], "to": m["id"], "far": far, "min": round(mn, 4), "avg": round(avg, 4),
                          "max": round(mx, 4), "mdev": round(mdev, 4), "loss": loss, "expected_ms": exp})
        for far in (False, True):
            ps = [p for p in pings if p["far"] == far]
            if not ps:
                continue
            t.log(f"{'other switch' if far else 'same switch':12} ({len(ps):2} pairs, "
                  f"expected {ps[0]['expected_ms']:.3f}): "
                  f"avg {min(p['avg'] for p in ps):.3f}-{max(p['avg'] for p in ps):.3f}, "
                  f"min {min(p['min'] for p in ps):.3f}, max {max(p['max'] for p in ps):.3f}, "
                  f"mdev up to {max(p['mdev'] for p in ps):.3f}, loss {sorted({p['loss'] for p in ps})}")
        t.data["ping"] = pings

        size = 4096
        far_node = topo["leaf_size"] % len(nodes)          # the first node under another switch (0: none)
        en, ef = ([x / f for x in expected_oneway_us(topo, size, 0, b)] for b in (1, far_node or 1))
        t.log(f"== all to all: {size} B UDP messages, every node to every other once per period, {d * f:g} s wall")
        t.log(f"expected one-way: same switch {en[1]:.0f} us (delay {en[0]:.0f}), other switch {ef[1]:.0f} us "
              f"(delay {ef[0]:.0f}); kernel = kernel receive time, app = when the receiver got it")
        mesh = []
        for period_us in (100000, 10000, 2000):         # emulated time
            s = start_at()
            ps0, (nu0, _) = stats.cpu_sum(stats.proc_stat(), cpus), node_usage(topo)
            r = run_nodes(t, st, {n["id"]: [PROBE / "latency", "--hosts", hosts, "--self", n["id"], "--size", size,
                                            "--period-us", round(period_us * f), "--start", s,
                                            "--dur", d * f] for n in nodes}, f"mesh-{period_us}")
            ps1, (nu1, _) = stats.cpu_sum(stats.proc_stat(), cpus), node_usage(topo)
            sent = sum(x["sent"] for x in r.values())
            recv = sum(x["recv"] for x in r.values())
            row = {"period_us": period_us, "msgs_per_s": round(sent / d), "wall_msgs_per_s": round(sent / d / f),
                   "sent": sent, "recv": recv, "send_err": sum(x["send_err"] for x in r.values()),
                   "late_us": late(r)}
            for k in ("kernel_near", "kernel_far", "app_near", "app_far"):
                row[k] = scaled(hist_stats(hist_merge([x[k] for x in r.values()])), f)
            dt = {k: ps1[k] - ps0[k] for k in ps0}
            total = sum(dt.values())
            row["host_cpu"] = {k: round(v / total, 4) for k, v in dt.items()}
            row["node_cpu_s"] = {k: round((nu1[k] - nu0[k]) / 1e6, 2) for k in nu0}
            mesh.append(row)
            mbit = sent / d * sum(frames(size)) * 8 / len(nodes) / 1e6
            t.log(f"period {period_us / 1000:g} ms: {row['msgs_per_s']} msg/s in all ({mbit:.0f} Mbit/s per node "
                  f"each way; wall {row['wall_msgs_per_s']} msg/s), sent {sent}, received {recv}, "
                  f"send errors {row['send_err']}")
            for k in ("kernel_near", "kernel_far", "app_near", "app_far"):
                t.log(f"  {k:11} {fmt_stats(row[k])}")
            hc = row["host_cpu"]
            t.log(f"  CPUs {topo['cpu']['cpus']} (wall): user {hc['user']:.1%} system {hc['system']:.1%} "
                  f"softirq {hc['softirq']:.1%} idle {hc['idle']:.1%}; node cgroups used "
                  f"{row['node_cpu_s']['usage_usec']} CPU-s (user {row['node_cpu_s']['user_usec']}, "
                  f"system {row['node_cpu_s']['system_usec']})")
        t.data["mesh"] = {"size": size, "expected_near_us": en, "expected_far_us": ef, "runs": mesh}

        di = t.dur(5, 2)
        limit = topomod.rate_bps(acc["rate"]) / 1e6 * 1448 / 1514
        t.log(f"== iperf3: 16 flows at once, {di * f:g} s wall; receiver Mbit/s per flow (emulated)")
        flows = {}
        for kind, pairs in (("same switch", [(g * 8 + i, g * 8 + i + 4) for g in range(4) for i in range(4)]),
                            ("other switch", [(i, i + 16) for i in range(16)])):
            srv = {b: spawn(t, st, b, ["iperf3", "-s", "-1", "-J"], f"iperf-{kind[0]}-srv") for _, b in pairs}
            time.sleep(1)
            cli = {a: spawn(t, st, a, ["iperf3", "-c", nodes[b]["ip"], "-t", round(di * f), "-J"],
                            f"iperf-{kind[0]}-cli") for a, b in pairs}
            res = collect(cli, parse=False)
            collect(srv, parse=False)
            mb = [json.loads(res[a])["end"]["sum_received"]["bits_per_second"] / 1e6 * f for a, _ in pairs]
            flows[kind] = {"pairs": pairs, "mbit": [round(x, 1) for x in mb]}
            t.log(f"{kind:11}: mean {statistics.mean(mb):.0f}, min {min(mb):.0f}, max {max(mb):.0f} "
                  f"(link limit ~{limit:.0f} for TCP)")
        t.data["iperf3"] = flows


def network(t):
    """the network checks on src/emulator/topologies/tree32.toml without time dilation"""
    net_checks(t, tree32(dilation=1))


def dilation(t):
    """the network checks on src/emulator/topologies/tree32.toml with its time dilation, in emulated time"""
    cfg = tree32()
    if cfg.get("emulation", {}).get("dilation", 1) == 1:
        sys.exit("emulator.validate dilation: src/emulator/topologies/tree32.toml has no time dilation; "
                 "set [emulation] dilation from its calib")
    net_checks(t, cfg)
