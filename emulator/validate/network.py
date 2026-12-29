"""The network: ping between neighbours, one-way delays of 4 KB messages between all nodes at three loads of the
uplinks with the host CPU they cost, iperf3 with 16 flows (python -m emulator.validate network, dilation)."""

import json
import math
import statistics
import time
from typing import Any

from common.ranges import parse_list
from common.record import ExperimentTest
from emulator.cluster.config import Config, wan32
from emulator.cluster.network import rate_bps, time_us
from emulator.host.facts import cpu_sum, proc_stat
from emulator.host.this_host import CCD0
from emulator.lifecycle import collect, emulated
from emulator.measure.link_delay import LATENCY, expected_latency_us, frames
from emulator.measure.noise import node_usage
from emulator.validate.common import LEAD_IN_S, fmt_stats, hist_merge, hist_stats, late, start_at


def scaled(stats: dict[str, float], f: float) -> dict[str, float]:
    """Histogram stats in emulated time (wall / dilation)."""
    return {k: (v if k == "count" else round(v / f, 1)) for k, v in stats.items()}


DELAY_WITHIN, RATE_WITHIN = 0.02, 0.05  # of what the links are shaped to: a delay measured, a rate
PINGS = 50
LOADS = (0.05, 0.25, 0.65)  # of each node's uplink: the runs of the messages between all nodes


def mesh_tag(load: float) -> str:
    """what the nodes' outputs of the run at that load are named by (<tag>.n<i>.out)"""
    return f"mesh-{round(100 * load)}"


def linger_us(oneway_us: float, f: float) -> int:
    """how long the wall clock's a probe stays for what is still on its way, a message's way (emulated) being so long"""
    return round(4 * oneway_us * f)


def mesh_wall_s(row: dict[str, Any], oneway_us: float, f: float) -> float:
    """the wall clock's seconds in which the summary's row of a load counted the CPU's time"""
    return LEAD_IN_S + row["sent"] / row["msgs_per_s"] * f + linger_us(oneway_us, f) / 1e6


def network_checks(t: ExperimentTest, cfg: Config) -> None:
    """ping, all-to-all one-way delays at three loads of the uplinks, iperf3, all reported in emulated time (wall clock
    / dilation). RuntimeError unless the pings and the lightest load's delays are within DELAY_WITHIN of what the
    shaping gives, nothing is lost, and every iperf3 flow is within RATE_WITHIN of the link's rate. Under a dilation a
    flow may be slower: TCP's own clocks are the host's."""
    d = t.dur(10, 2)
    bad = []
    with emulated(t, cfg) as emu:
        cluster, nodes = emu.cluster, emu.cluster.nodes
        f = cluster.dilation
        hosts = emu.run_dir / "hosts.tsv"
        cpus = parse_list(cluster.cpu.cpus)
        link = cluster.link
        t.log(
            f"== {cluster.name}: {len(nodes)} nodes on a WAN: each link {link.up} up, {link.down} down, "
            f"{link.delay} one way, jitter {link.jitter} on average, loss {link.loss}; netem; "
            f"time dilation {f:g}"
        )
        if f != 1:
            t.log(f"   all times below are wall clock / {f:g}")
        t.data["dilation"] = f

        t.log(f"== ping: node i -> i+1, {PINGS} pings, one pair at a time (ms, emulated)")
        exp = 2 * expected_latency_us(cluster.shaping, 56)[1] / 1000 / f
        # a pair's mean is of PINGS round trips, each two delays drawn evenly within the jitter of the mean
        drawn = 4 * time_us(cluster.shaping.up.jitter) / 1000 / f * math.sqrt(2 / 3 / PINGS)
        pings = []
        for n in nodes:
            m = nodes[(n.id + 1) % len(nodes)]
            out = emu.run_nodes(
                t,
                {n.id: ["ping", "-q", "-n", "-c", PINGS, "-i", round(0.05 * f, 3), m.ip]},
                f"ping-{n.id}",
                parse=False,
            )[n.id]
            line = next(x for x in out.splitlines() if x.startswith("rtt"))
            mn, avg, mx, mdev = (float(x) / f for x in line.split("=")[1].split()[0].split("/"))
            loss = next(x for x in out.splitlines() if "packet loss" in x).split(",")[2].split()[0]
            pings.append(
                {
                    "from": n.id,
                    "to": m.id,
                    "min": round(mn, 4),
                    "avg": round(avg, 4),
                    "max": round(mx, 4),
                    "mdev": round(mdev, 4),
                    "loss": loss,
                    "expected_ms": exp,
                }
            )
        t.log(
            f"{len(pings)} pairs, expected {exp:.3f} on average: avg {min(p['avg'] for p in pings):.3f}-"
            f"{max(p['avg'] for p in pings):.3f}, min {min(p['min'] for p in pings):.3f}, "
            f"max {max(p['max'] for p in pings):.3f}, mdev up to {max(p['mdev'] for p in pings):.3f}, "
            f"loss {sorted({p['loss'] for p in pings})}"
        )
        t.data["ping"] = pings
        off = [p for p in pings if abs(p["avg"] - exp) > DELAY_WITHIN * exp + drawn or p["loss"] != "0%"]
        bad += [
            f"ping: {len(off)} pairs off {exp:.3f} ms by more than {DELAY_WITHIN:.0%} and {drawn:.3f} ms, or losing"
        ] * bool(off)
        all_avg = statistics.mean(p["avg"] for p in pings)
        if abs(all_avg - exp) > DELAY_WITHIN * exp:
            bad.append(f"ping: {all_avg:.3f} ms over all pairs, expected {exp:.3f} within {DELAY_WITHIN:.0%}")

        size = 4096
        e = [x / f for x in expected_latency_us(cluster.shaping, size)]
        uplink_bps = rate_bps(link.up)
        t.log(f"== all to all: {size} B UDP messages, every node to every other once per period, {d * f:g} s wall")
        t.log(
            f"expected one-way {e[1]:.0f} us (delay {e[0]:.0f}); kernel = kernel receive time, app = when the "
            f"receiver got it"
        )
        mesh = []
        for load in LOADS:
            period_us = round((len(nodes) - 1) * sum(frames(size)) * 8 / (load * uplink_bps) * 1e6)  # emulated time
            s = start_at()
            st0 = proc_stat()
            ps0, (nu0, _) = cpu_sum(st0, cpus), node_usage(cluster)
            r = emu.run_nodes(
                t,
                {
                    n.id: [
                        LATENCY,
                        "--hosts",
                        hosts,
                        "--self",
                        n.id,
                        "--size",
                        size,
                        "--period-us",
                        round(period_us * f),
                        "--start",
                        s,
                        "--dur",
                        d * f,
                        "--linger-us",
                        linger_us(e[1], f),
                    ]
                    for n in nodes
                },
                mesh_tag(load),
            )
            st1 = proc_stat()
            ps1, (nu1, _) = cpu_sum(st1, cpus), node_usage(cluster)
            sent = sum(x["sent"] for x in r.values())
            recv = sum(x["recv"] for x in r.values())
            row: dict[str, Any] = {
                "load": load,
                "period_us": period_us,
                "msgs_per_s": round(sent / d),
                "wall_msgs_per_s": round(sent / d / f),
                "sent": sent,
                "recv": recv,
                "send_err": sum(x["send_err"] for x in r.values()),
                "late_us": late(r),
            }
            for k in ("kernel", "app"):
                row[k] = scaled(hist_stats(hist_merge([x[k] for x in r.values()])), f)
            dt = {k: ps1[k] - ps0[k] for k in ps0}
            total = sum(dt.values())
            row["host_cpu"] = {k: round(v / total, 4) for k, v in dt.items()}
            row["node_cpu_s"] = {k: round((nu1[k] - nu0[k]) / 1e6, 2) for k in nu0}
            if load == LOADS[0] and (recv != sent or abs(row["kernel"]["mean"] - e[1]) > DELAY_WITHIN * e[1]):
                bad.append(
                    f"at {load:.0%}: sent {sent}, received {recv}, kernel mean {row['kernel']['mean']} us, "
                    f"expected {e[1]:.0f} within {DELAY_WITHIN:.0%}"
                )
            mesh.append(row)
            t.log(
                f"{100 * load:.0f}% of a link up (a period of {period_us / 1000:g} ms): {row['msgs_per_s']} msg/s in "
                f"all (wall {row['wall_msgs_per_s']} msg/s), sent {sent}, received {recv}, "
                f"send errors {row['send_err']}"
            )
            for k in ("kernel", "app"):
                t.log(f"  {k:6} {fmt_stats(row[k])}")
            hc = row["host_cpu"]
            t.log(
                f"  CPUs {cluster.cpu.cpus} (wall): user {hc['user']:.1%} system {hc['system']:.1%} "
                f"softirq {hc['softirq']:.1%} idle {hc['idle']:.1%}; node cgroups used "
                f"{row['node_cpu_s']['usage_usec']} CPU-s (user {row['node_cpu_s']['user_usec']}, "
                f"system {row['node_cpu_s']['system_usec']})"
            )
        t.data["mesh"] = {"size": size, "expected_us": e, "runs": mesh}

        di = t.dur(5, 2)
        limit = min(uplink_bps, rate_bps(link.down)) / 1e6 * 1448 / 1514
        half = len(nodes) // 2
        t.log(
            f"== iperf3: {half} flows at once, node i to node i + {half}, {di * f:g} s wall; receiver Mbit/s per "
            f"flow (emulated)"
        )
        pairs = [(i, i + half) for i in range(half)]
        srv = {b: emu.spawn(t, b, ["iperf3", "-s", "-1", "-J"], "iperf-srv") for _, b in pairs}
        time.sleep(1)
        cli = {
            a: emu.spawn(t, a, ["iperf3", "-c", nodes[b].ip, "-t", round(di * f), "-J"], "iperf-cli") for a, b in pairs
        }
        res = collect(cli, parse=False)
        collect(srv, parse=False)
        mb = [json.loads(res[a])["end"]["sum_received"]["bits_per_second"] / 1e6 * f for a, _ in pairs]
        t.log(f"mean {statistics.mean(mb):.1f}, min {min(mb):.1f}, max {max(mb):.1f} (link limit ~{limit:.1f} for TCP)")
        t.data["iperf3"] = {"pairs": pairs, "mbit": [round(x, 1) for x in mb]}
        if max(mb) > (1 + RATE_WITHIN) * limit or (f == 1 and min(mb) < (1 - RATE_WITHIN) * limit):
            bad.append(
                f"iperf3: flows of {min(mb):.1f} to {max(mb):.1f} Mbit/s, the link's {limit:.1f} within "
                f"{RATE_WITHIN:.0%}"
            )
    t.data["failed"] = bad
    t.log(f"== {t.name}: " + ("PASS" if not bad else "FAIL: " + "; ".join(bad)))
    if bad:
        raise RuntimeError(f"{t.name}: {len(bad)} wrong")


def lossless(cfg: Config) -> Config:
    """cfg with no packet loss: the checks measure delays and rates, which a lost packet would only blur"""
    return {**cfg, "network": {**cfg.get("network", {}), "loss": "0%"}}


def network(t: ExperimentTest) -> None:
    """the network checks on the reference config (emulator/cluster/config.py, wan32()) without time dilation, no
    loss"""
    network_checks(t, lossless(wan32(1, t.cpus or CCD0)))


def dilation(t: ExperimentTest) -> None:
    """the network checks on the reference config with its time dilation, in emulated time, no loss"""
    network_checks(t, lossless(wan32(cpus=t.cpus or CCD0)))
