"""The emulator's checks (uv run -m emulator.validate): each figure from the newest full run of its check,
runs/emulator/<check>-*/ (or, for the older runs, runs/stage0/ under the old names), its summary.json and the nodes' raw
output."""
import json
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from emulator import ROOT
from experiments.figures.style import INK2, MARK, S, end_label, end_labels, footer, log2_axis, save

RUNS, OLD_RUNS = ROOT / "runs" / "emulator", ROOT / "runs" / "stage0"
OLD_NAMES = {"isolation": "cgroup", "cpu": "v1", "scheduling": "v2", "bandwidth": "v3", "cache": "v4",
             "resctrl": "rdt", "network": "v5"}     # the checks' names in runs/stage0/


def latest(check):
    """the newest full run of an emulator check: runs/emulator/<check>-*, or before 12-08
    runs/stage0/<its old name>-* (the run names end in the time, so they sort)"""
    dirs = [d for base, name in ((RUNS, check), (OLD_RUNS, OLD_NAMES.get(check, check)))
            for d in base.glob(f"{name}-*")]
    full = sorted((d for d in dirs if "(quick)" not in (d / "summary.txt").read_text().splitlines()[0]),
                  key=lambda d: d.name[-15:])
    if not full:
        sys.exit(f"figures: no full run of {check} under {RUNS} or {OLD_RUNS}")
    return full[-1]


def summary(test):
    return json.loads((latest(test) / "summary.json").read_text())


def source(check):
    """'runs/<emulator|stage0>/<dir> · commit <commit>' for the newest full run of a check."""
    d = latest(check)
    git = json.loads((d / "summary.json").read_text()).get("git")
    return f"{d.relative_to(ROOT)}" + (f" · commit {git}" if git else "")


def fig_cpu():
    rows = summary("cpu")["share"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.axhspan(-10, 10, color="#f2f2f2", zorder=0, lw=0)
    ax.text(1.02, 9.0, "±10%", fontsize=9, color=INK2, va="top")
    series = [("share", 0.5, "pin 0.5 MB"), ("share", 48, "pin 48 MB"),
              ("quota", 0.5, "quota 0.5 MB"), ("quota", 48, "quota 48 MB")]
    ends = []
    for c, (mode, mb, name) in zip(S, series, strict=False):
        pts = sorted((r["per_cpu"], r["err_mean"] * 100) for r in rows if r["mode"] == mode and r["mb"] == mb)
        xs, ys = zip(*pts, strict=False)
        ax.plot(xs, ys, color=c, label=name, **MARK)
        ends.append((xs[-1], ys[-1], f"{ys[-1]:+.1f}%"))
    log2_axis(ax, [1, 2, 4, 8])
    ax.set_xlim(0.85, 10.5)
    ax.set_ylim(-21, 12)
    end_labels(ax, ends)
    ax.set_xlabel("nodes per CPU")
    ax.set_ylabel("error vs expected")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0"))
    ax.set_title("V1 CPU share")
    ax.legend(loc="lower left", fontsize=9, ncol=2)
    footer(fig, source("cpu"))
    save(fig, "cpu_share")


def fig_scheduling():
    runs = summary("scheduling")["runs"]
    slices = ["default", "1ms", "0.3ms"]
    labels = ["default (2.8 ms)", "1 ms", "0.3 ms"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    ends = []
    for c, k in zip(S, (1, 2, 4), strict=False):
        rs = {r["slice"]: r for r in runs if r["per_cpu"] == k}
        p99 = [rs[s]["pauses"]["p99"] / 1000 for s in slices]
        w999 = [rs[s]["wake"]["p999"] / 1000 for s in slices]
        a.plot(range(3), p99, color=c, label=f"{k} per CPU", **MARK)
        b.plot(range(3), w999, color=c, label=f"{k} per CPU", **MARK)
        ends.append((2, p99[-1], f"{p99[-1]:.1f} ms"))
    a.axhline(2, color=INK2, lw=1)
    a.text(2.35, 2.25, "2 ms", fontsize=9, color=INK2, ha="right")
    for ax, title, ylab in ((a, "pause p99", "ms"),
                            (b, "wake-up delay p99.9", "ms")):
        ax.set_xticks(range(3), labels)
        ax.set_xlim(-0.25, 2.6)
        ax.set_ylim(0, None)
        ax.set_xlabel("slice")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    a.legend(loc="upper right", fontsize=9)
    end_labels(a, ends)
    fig.suptitle("V2 scheduling", x=0.06, ha="left", fontsize=12)
    fig.tight_layout()
    footer(fig, source("scheduling"))
    save(fig, "scheduling")


def fig_bandwidth():
    runs = summary("bandwidth")["runs"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ns = [1, 2, 4, 8, 16, 32]
    for c, mode, name in ((S[0], "triad", "triad"), (S[1], "read", "read")):
        pts = sorted((r["nodes"], r["per_node"]["mean"]) for r in runs if r["mode"] == mode)
        xs, ys = zip(*pts, strict=False)
        ax.plot(xs, ys, color=c, label=name, **MARK)
    ax.axhline(10, color=INK2, lw=1)
    ax.text(68, 10.6, "Pi 5", fontsize=9, color=INK2, va="bottom", ha="right")
    log2_axis(ax, ns, lambda v: f"{v:g}")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.85, 70)
    ax.set_ylim(1, 80)
    ax.set_xlabel("nodes")
    ax.set_ylabel("GB/s per node")
    ax.set_title("V3 memory bandwidth (one CCD)")
    ax.legend(loc="upper right", fontsize=9)
    footer(fig, source("bandwidth"))
    save(fig, "memory_bandwidth")


def fig_cache():
    runs = summary("cache")["runs"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axvline(32, color=INK2, lw=1)
    ax.text(34, 24.5, "L3", fontsize=9, color=INK2)
    for c, n in zip(S, (1, 8, 16, 32), strict=False):
        running = min(n, 16)            # 32 nodes on 16 threads: 16 run at a time
        pts = sorted((r["mb"] * running, r["per_cpu_s"]) for r in runs if r["nodes"] == n)
        xs, ys = zip(*pts, strict=False)
        ax.plot(xs, ys, color=c, label=f"{n} node{'s' if n > 1 else ''}", **MARK)
    log2_axis(ax, [0.5, 2, 8, 32, 128, 512], lambda v: f"{v:g}")
    ax.set_ylim(0, 26)
    ax.set_xlabel("total working set (MB)")
    ax.set_ylabel("GB/s per CPU")
    ax.set_title("V4 Q4 matvec vs working set")
    ax.legend(loc="upper right", fontsize=9)
    footer(fig, source("cache"))
    save(fig, "memory_l3")


def mesh_hist(run_dir, period, key):
    b, n = {}, 0
    for p in sorted(run_dir.glob(f"mesh-{period}.*.out")):
        h = json.loads(p.read_text().strip().splitlines()[-1])[key]
        for us, c in h["b"]:
            b[us] = b.get(us, 0) + c
        n += h["count"]
    return b, n


def cdf(ax, b, n, f, color, label):
    xs, ys, acc = [], [], 0
    for us in sorted(b):
        acc += b[us]
        xs.append((us + 0.5) / f)
        ys.append(acc / n)
    ax.plot(xs, ys, color=color, label=label)


def fig_network():
    d = latest("network")
    exp = summary("network")["mesh"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    loads = [(100000, "10 Mbit/s"), (10000, "100 Mbit/s"), (2000, "500 Mbit/s")]
    for ax, key, e, title in ((axes[0], "kernel_near", exp["expected_near_us"][1], "Same access switch"),
                              (axes[1], "kernel_far", exp["expected_far_us"][1], "Other access switch")):
        for c, (period, name) in zip(S, loads, strict=False):
            b, n = mesh_hist(d, period, key)
            cdf(ax, b, n, 1, c, name)
        ax.axvline(e, color=INK2, lw=1)
        ax.text(e * 0.985, 0.5, "expected", fontsize=9, color=INK2, ha="right", va="center")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([400, 600, 1000, 2000, 3000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlim(e * 0.78, 3500)
        ax.set_ylim(0, 1.01)
        ax.set_xlabel("one-way delay (µs)")
        ax.set_title(title)
    axes[0].set_ylabel("CDF")
    axes[1].legend(loc="lower right", fontsize=9)
    fig.suptitle("V5 one-way delay, 4 KB messages", x=0.06, ha="left", fontsize=12)
    fig.tight_layout()
    footer(fig, source("network"))
    save(fig, "network_latency")


def net_cpu(row, f, cpus=16):
    """Our nodes' kernel time plus softirq, as a share of CCD 0 per wall second. The wall window
    of a run is its traffic (sent / msgs_per_s emulated seconds, x f) plus the 2 s lead-in and the
    0.3 s drain; /proc/stat's system column is left out because it includes other users."""
    wall = row["sent"] / row["msgs_per_s"] * f + 2.3
    return (row["node_cpu_s"]["system_usec"] / wall / cpus + row["host_cpu"]["softirq"]) * 100


def fig_dilation():
    d1, d6 = latest("network"), latest("dilation")
    s1, s6 = summary("network"), summary("dilation")
    f = s6["dilation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    e = s6["mesh"]["expected_near_us"][1]
    for c, (dd, ff, name) in zip(S, ((d1, 1, "f = 1"), (d6, f, f"f = {f:g}")), strict=False):
        bb, n = mesh_hist(dd, 2000, "kernel_near")
        cdf(a, bb, n, ff, c, name)
    a.axvline(e, color=INK2, lw=1)
    a.text(e * 0.985, 0.5, "expected", fontsize=9, color=INK2, ha="right", va="center")
    a.set_xscale("log")
    a.xaxis.set_major_locator(FixedLocator([400, 600, 1000, 2000]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.xaxis.set_minor_locator(NullLocator())
    a.set_xlim(e * 0.78, 3000)
    a.set_ylim(0, 1.01)
    a.set_xlabel("one-way delay (µs, emulated)")
    a.set_ylabel("CDF")
    a.set_title("delay at 500 Mbit/s per node")
    a.legend(loc="lower right", fontsize=9)

    for c, (s, ff, name) in zip(S, ((s1, 1, "f = 1"), (s6, f, f"f = {f:g}")), strict=False):
        pts = [(r["msgs_per_s"], net_cpu(r, ff)) for r in s["mesh"]["runs"]]
        xs, ys = zip(*pts, strict=False)
        b.plot(xs, ys, color=c, label=name, **MARK)
        end_label(b, xs[-1], ys[-1], f"{ys[-1]:.1f}%")
    b.set_xscale("log")
    b.xaxis.set_major_locator(FixedLocator([1e4, 1e5, 5e5]))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:g}K"))
    b.xaxis.set_minor_locator(NullLocator())
    b.set_xlim(7e3, 1.2e6)
    b.set_ylim(0, None)
    b.set_xlabel("messages/s (emulated)")
    b.set_ylabel("% of CCD 0")
    b.set_title("network CPU")
    b.legend(loc="upper left", fontsize=9)
    fig.suptitle("Time dilation", x=0.06, ha="left", fontsize=12)
    fig.tight_layout()
    footer(fig, source("network") + " and " + source("dilation"))
    save(fig, "dilation")
