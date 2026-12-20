"""The network: ping between neighbours, one-way delays of 4 KB messages between all nodes at three loads of the links
up with the host CPU they cost, iperf3 with 16 flows (python -m emulator.validate network, dilation)."""
import json
import statistics
import time

from emulator import host
from emulator import network as networkmod
from emulator.config import wan32
from emulator.lifecycle import collect, emulated
from emulator.noise import node_usage
from emulator.validate.common import PROBE, fmt_stats, hist_merge, hist_stats, late, start_at


def frames(udp_payload, mtu=1500):
    """Ethernet frame lengths (as the qdisc counts them) of one UDP datagram."""
    data, out = udp_payload + 8, []
    while data > 0:
        n = min(mtu - 20, data)
        out.append(14 + 20 + n)
        data -= n
    return out


def expected_oneway_us(cluster, payload):
    """Wall-clock one-way time from a node to another on their shaped links: the sender's link up's delay (netem's, the
    jitter's mean in it), and serialization: the whole datagram on the link up, then one full frame on the link down
    (fragments pipeline)."""
    sh = cluster["shaping"]
    f = frames(payload)
    delay = networkmod.time_us(sh["up"]["delay"])
    ser = (sum(f) * 8 / networkmod.rate_bps(sh["up"]["rate"]) * 1e6 +
           max(f) * 8 / networkmod.rate_bps(sh["down"]["rate"]) * 1e6)
    return delay, delay + ser


def scaled(stats, f):
    """Histogram stats in emulated time (wall / dilation)."""
    return {k: (v if k == "count" else round(v / f, 1)) for k, v in host.items()}


def net_checks(t, cfg):
    """ping, all-to-all one-way delays at three loads of the links up, iperf3. Everything reported in emulated time
    (wall clock / dilation); with dilation 1 the two are the same."""
    d = t.dur(10, 2)
    with emulated(t, cfg) as emu:
        cluster, nodes = emu.cluster, emu.cluster["nodes"]
        f = cluster["dilation"]
        hosts = emu.run_dir / "hosts.tsv"
        cpus = host.parse_list(cluster["cpu"]["cpus"])
        link = cluster["link"]
        t.log(f"== {cluster['name']}: {len(nodes)} nodes on a WAN: each link {link['up']} up, {link['down']} down, "
              f"{link['delay']} one way, jitter {link['jitter']} on average, loss {link['loss']}; netem; "
              f"time dilation {f:g}")
        if f != 1:
            t.log(f"   all times below are wall clock / {f:g}")
        t.data["dilation"] = f

        t.log("== ping: node i -> i+1, 50 pings, one pair at a time (ms, emulated)")
        exp = 2 * expected_oneway_us(cluster, 56)[0] / 1000 / f
        pings = []
        for n in nodes:
            m = nodes[(n["id"] + 1) % len(nodes)]
            out = emu.run_nodes(t, {n["id"]: ["ping", "-q", "-n", "-c", 50, "-i", round(0.05 * f, 3), m["ip"]]},
                            f"ping-{n['id']}", parse=False)[n["id"]]
            line = next(x for x in out.splitlines() if x.startswith("rtt"))
            mn, avg, mx, mdev = (float(x) / f for x in line.split("=")[1].split()[0].split("/"))
            loss = next(x for x in out.splitlines() if "packet loss" in x).split(",")[2].split()[0]
            pings.append({"from": n["id"], "to": m["id"], "min": round(mn, 4), "avg": round(avg, 4),
                          "max": round(mx, 4), "mdev": round(mdev, 4), "loss": loss, "expected_ms": exp})
        t.log(f"{len(pings)} pairs, expected {exp:.3f} on average: avg {min(p['avg'] for p in pings):.3f}-"
              f"{max(p['avg'] for p in pings):.3f}, min {min(p['min'] for p in pings):.3f}, "
              f"max {max(p['max'] for p in pings):.3f}, mdev up to {max(p['mdev'] for p in pings):.3f}, "
              f"loss {sorted({p['loss'] for p in pings})}")
        t.data["ping"] = pings

        size = 4096
        e = [x / f for x in expected_oneway_us(cluster, size)]
        up_bps = networkmod.rate_bps(link["up"])
        t.log(f"== all to all: {size} B UDP messages, every node to every other once per period, {d * f:g} s wall")
        t.log(f"expected one-way {e[1]:.0f} us (delay {e[0]:.0f}); kernel = kernel receive time, app = when the "
              f"receiver got it")
        mesh = []
        for load in (0.05, 0.25, 0.65):         # of each node's link up
            period_us = round((len(nodes) - 1) * sum(frames(size)) * 8 / (load * up_bps) * 1e6)    # emulated time
            s = start_at()
            ps0, (nu0, _) = host.cpu_sum(host.proc_stat(), cpus), node_usage(cluster)
            r = emu.run_nodes(t, {n["id"]: [PROBE / "latency", "--hosts", hosts, "--self", n["id"], "--size", size,
                                            "--period-us", round(period_us * f), "--start", s,
                                            "--dur", d * f] for n in nodes}, f"mesh-{round(100 * load)}")
            ps1, (nu1, _) = host.cpu_sum(host.proc_stat(), cpus), node_usage(cluster)
            sent = sum(x["sent"] for x in r.values())
            recv = sum(x["recv"] for x in r.values())
            row = {"load": load, "period_us": period_us, "msgs_per_s": round(sent / d),
                   "wall_msgs_per_s": round(sent / d / f), "sent": sent, "recv": recv,
                   "send_err": sum(x["send_err"] for x in r.values()), "late_us": late(r)}
            for k in ("kernel", "app"):
                row[k] = scaled(hist_stats(hist_merge([x[k] for x in r.values()])), f)
            dt = {k: ps1[k] - ps0[k] for k in ps0}
            total = sum(dt.values())
            row["host_cpu"] = {k: round(v / total, 4) for k, v in dt.items()}
            row["node_cpu_s"] = {k: round((nu1[k] - nu0[k]) / 1e6, 2) for k in nu0}
            mesh.append(row)
            t.log(f"{100 * load:.0f}% of a link up (a period of {period_us / 1000:g} ms): {row['msgs_per_s']} msg/s in "
                  f"all (wall {row['wall_msgs_per_s']} msg/s), sent {sent}, received {recv}, "
                  f"send errors {row['send_err']}")
            for k in ("kernel", "app"):
                t.log(f"  {k:6} {fmt_stats(row[k])}")
            hc = row["host_cpu"]
            t.log(f"  CPUs {cluster['cpu']['cpus']} (wall): user {hc['user']:.1%} system {hc['system']:.1%} "
                  f"softirq {hc['softirq']:.1%} idle {hc['idle']:.1%}; node cgroups used "
                  f"{row['node_cpu_s']['usage_usec']} CPU-s (user {row['node_cpu_s']['user_usec']}, "
                  f"system {row['node_cpu_s']['system_usec']})")
        t.data["mesh"] = {"size": size, "expected_us": e, "runs": mesh}

        di = t.dur(5, 2)
        limit = min(up_bps, networkmod.rate_bps(link["down"])) / 1e6 * 1448 / 1514
        t.log(f"== iperf3: 16 flows at once, node i to node i + 16, {di * f:g} s wall; receiver Mbit/s per flow "
              f"(emulated)")
        pairs = [(i, i + 16) for i in range(16)]
        srv = {b: emu.spawn(t, b, ["iperf3", "-s", "-1", "-J"], "iperf-srv") for _, b in pairs}
        time.sleep(1)
        cli = {a: emu.spawn(t, a, ["iperf3", "-c", nodes[b]["ip"], "-t", round(di * f), "-J"], "iperf-cli")
               for a, b in pairs}
        res = collect(cli, parse=False)
        collect(srv, parse=False)
        mb = [json.loads(res[a])["end"]["sum_received"]["bits_per_second"] / 1e6 * f for a, _ in pairs]
        t.log(f"mean {statistics.mean(mb):.1f}, min {min(mb):.1f}, max {max(mb):.1f} (link limit ~{limit:.1f} for TCP)")
        t.data["iperf3"] = {"pairs": pairs, "mbit": [round(x, 1) for x in mb]}


def lossless(cfg):
    """cfg with no packet loss: the checks measure delays and rates, which a lost packet would only blur"""
    return {**cfg, "network": {**cfg.get("network", {}), "loss": "0%"}}


def network(t):
    """the network checks on the reference config (emulator/config.py, wan32()) without time dilation, no loss"""
    net_checks(t, lossless(wan32(dilation=1)))


def dilation(t):
    """the network checks on the reference config with its time dilation, in emulated time, no loss"""
    net_checks(t, lossless(wan32()))
