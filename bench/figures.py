#!/usr/bin/env python3
"""Figures for the stage 0 docs, as SVG in docs/figures/.

  docker exec swarm uv run --group plots bench/figures.py

Reads the newest runs/stage0/<test>-*/ of each test (summary.json and the nodes'
raw output) and runs/tree32/hosts.tsv. The architecture and topology diagrams
are drawn as plain SVG; the data figures with matplotlib.
"""
import json
import subprocess
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "stage0"
BASELINE = ROOT / "runs" / "baseline"
OUT = ROOT / "docs" / "figures"
sys.dont_write_bytecode = True

# Reference palette (light): categorical slots in fixed order, chrome and ink.
S = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS, SURF, PLANE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff", "#f9f9f9"
BLUE_WASH, BLUE_DARK = "#cce3fd", "#1b64be"
FONT = "system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"

plt.rcParams.update({
    "svg.fonttype": "none", "font.family": ["DejaVu Sans"], "font.size": 10,
    "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "axes.titlesize": 11, "axes.titlelocation": "left", "axes.titlepad": 10,
    "svg.hashsalt": "swarm",            # same data, same file: no random ids in the SVG
})
MARK = {"marker": "o", "markersize": 7, "markeredgecolor": SURF, "markeredgewidth": 2}


def latest(test):
    dirs = sorted(RUNS.glob(f"{test}-*"))
    full = [d for d in dirs if "(quick)" not in (d / "summary.txt").read_text().splitlines()[0]]
    if not full:
        sys.exit(f"figures: no full run of {test} under {RUNS}")
    return full[-1]


def summary(test):
    return json.loads((latest(test) / "summary.json").read_text())


def footer(fig, text):
    """Where the data came from, small at the bottom right."""
    fig.text(0.995, -0.01, text, ha="right", va="top", fontsize=7.5, color=INK2)


def source(test):
    """'runs/stage0/<dir> · swarm <commit>' for the newest full run of a test."""
    d = latest(test)
    git = json.loads((d / "summary.json").read_text()).get("git")
    return f"runs/stage0/{d.name}" + (f" · swarm {git}" if git else "")


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    plt.close(fig)
    print(f"wrote docs/figures/{name}.svg")


def end_label(ax, x, y, text, dy=0):
    ax.annotate(text, (x, y), xytext=(8, dy), textcoords="offset points", va="center", fontsize=9, color=INK)


def end_labels(ax, items, min_pt=11):
    """Labels at line ends [(x, y, text)], nudged apart vertically so none overlap."""
    fig = ax.figure
    fig.canvas.draw()
    to_px = ax.transData.transform
    px = sorted(((to_px((x, y))[1], x, y, t) for x, y, t in items))
    need = min_pt * fig.dpi / 72
    placed = []
    for ypx, x, y, t in px:
        target = ypx if not placed or ypx - placed[-1] >= need else placed[-1] + need
        placed.append(target)
        end_label(ax, x, y, t, dy=(target - ypx) * 72 / fig.dpi)


def log2_axis(ax, ticks, fmt=lambda v: f"{v:g}"):
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt(v)))
    ax.xaxis.set_minor_locator(NullLocator())


# ---------------------------------------------------------------- diagrams (plain SVG)

class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []

    def rect(self, x, y, w, h, fill=SURF, stroke=AXIS, rx=8, dash=False, sw=1):
        d = ' stroke-dasharray="5 4"' if dash else ""
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=12, color=INK, weight="normal", anchor="start", halo=False):
        h = f' stroke="{SURF}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}"{h}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color=AXIS, sw=1.5, arrow=False):
        a = ' marker-end="url(#arrow)"' if arrow else ""
        self.items.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                          f'stroke-width="{sw}" stroke-linecap="round"{a}/>')

    def circle(self, x, y, r, fill, stroke=SURF, sw=2):
        self.items.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')

    def save(self, name):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{FONT}">'
                f'<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{INK2}"/></marker></defs>'
                f'<rect width="100%" height="100%" fill="{SURF}"/>')
        (OUT / f"{name}.svg").write_text(head + "\n".join(self.items) + "</svg>\n")
        print(f"wrote docs/figures/{name}.svg")


def box(svg, x, y, w, h, title, lines=(), fill=SURF, stroke=AXIS, dash=False, title_color=INK, col=0):
    """A titled box; a line given as (name, text) is drawn in two columns, the text at col."""
    svg.rect(x, y, w, h, fill=fill, stroke=stroke, dash=dash)
    svg.text(x + 12, y + 22, title, size=13, weight="bold", color=title_color)
    for i, l in enumerate(lines):
        if isinstance(l, tuple):
            svg.text(x + 12, y + 42 + i * 18, l[0], size=11, color=INK)
            svg.text(x + 12 + col, y + 42 + i * 18, l[1], size=11, color=INK2)
        else:
            svg.text(x + 12, y + 42 + i * 18, l, size=11, color=INK2)


def fig_architecture():
    g = Svg(900, 410)
    g.rect(10, 10, 880, 390, fill=PLANE, stroke=AXIS)
    g.text(26, 34, "host · 4 CCDs", size=13, color=INK2)
    g.rect(26, 48, 848, 336, fill=SURF, stroke=AXIS)
    g.text(42, 72, "container swarm · CCD 0", size=13, weight="bold")

    # control plane: config -> swarm -> launch, bench beside
    for y, name in ((92, "config"), (168, "sim/swarm"), (244, "launch")):
        g.rect(42, y, 170, 48, fill=SURF, stroke=INK2)
        g.text(127, y + 29, name, size=13, anchor="middle")
    g.line(127, 140, 127, 168, color=INK2, arrow=True)
    g.line(127, 216, 127, 244, color=INK2, arrow=True)
    g.rect(42, 320, 170, 48, fill=SURF, stroke=INK2)
    g.text(127, 349, "bench", size=13, anchor="middle")
    g.line(212, 268, 262, 268, color=INK2, arrow=True)

    # data plane: nodes, netem, bridges
    g.rect(262, 92, 596, 36, fill=SURF, stroke=AXIS)
    g.text(560, 115, "cgroup /swarm/swn*", size=12, anchor="middle")
    xs = [262 + i * 152 for i in range(4)]
    for i, x in enumerate(xs):
        name = ["swn0", "swn1", "…", "swnN"][i]
        if name == "…":
            g.text(x + 68, 200, "…", size=22, color=INK2, anchor="middle")
            continue
        g.rect(x, 148, 136, 88, fill=BLUE_WASH, stroke=S[0])
        g.text(x + 68, 180, name, size=13, weight="bold", anchor="middle")
        g.text(x + 68, 202, "netns + cgroup", size=11, color=INK2, anchor="middle")
        g.line(x + 68, 236, x + 68, 292, color=S[0], sw=2)
        g.rect(x + 44, 254, 48, 18, fill=SURF, stroke=S[1], rx=4)
        g.text(x + 68, 267, "netem", size=10, color=INK2, anchor="middle")
    g.rect(262, 292, 596, 36, fill=SURF, stroke=AXIS)
    g.text(560, 315, "group bridges ─ core bridge", size=12, anchor="middle")

    g.save("arch")


def fig_topology():
    hosts = [l.split("\t") for l in (ROOT / "runs" / "tree32" / "hosts.tsv").read_text().splitlines()]
    g = Svg(1000, 290)
    cx = 500
    g.rect(cx - 60, 16, 120, 36, fill=SURF, stroke=INK2)
    g.text(cx, 39, "swcore", size=13, weight="bold", anchor="middle")
    gx = [130 + i * 247 for i in range(4)]
    for gi, x in enumerate(gx):
        g.line(cx, 52, x, 112, color=INK2, sw=2)
        g.rect(x - 50, 112, 100, 34, fill=SURF, stroke=INK2)
        g.text(x, 134, f"swg{gi}", size=13, weight="bold", anchor="middle")
        nodes = [h for h in hosts if int(h[3]) == gi]
        for k, h in enumerate(nodes):
            nx = x - 98 + k * 28
            g.line(x, 146, nx, 222, color=S[0], sw=1.2)
            g.circle(nx, 232, 11, S[0])
            g.text(nx, 236, h[0], size=9, color=SURF, anchor="middle", weight="bold")
        cpus = []
        for h in nodes:
            if h[4] not in cpus:
                cpus.append(h[4])
        g.text(x, 268, "CPU " + ",".join(cpus), size=11, color=INK2, anchor="middle")
    g.text(cx + 120, 76, "10 Gbit · 0.3 ms", size=11, color=INK, halo=True)
    g.text(gx[0] - 60, 182, "1 Gbit · 0.2 ms", size=11, color=INK, halo=True)
    g.save("tree32")


# ---------------------------------------------------------------- data figures

def fig_v1():
    rows = summary("v1")["share"]
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    ax.axhspan(-10, 10, color="#f2f2f2", zorder=0, lw=0)
    ax.text(1.02, 9.0, "±10%", fontsize=9, color=INK2, va="top")
    series = [("share", 0.5, "share 0.5 MB"), ("share", 48, "share 48 MB"),
              ("quota", 0.5, "quota 0.5 MB"), ("quota", 48, "quota 48 MB")]
    ends = []
    for c, (mode, mb, name) in zip(S, series):
        pts = sorted((r["per_cpu"], r["err_mean"] * 100) for r in rows if r["mode"] == mode and r["mb"] == mb)
        xs, ys = zip(*pts)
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
    footer(fig, source("v1"))
    save(fig, "v1_share")


def fig_v2():
    runs = summary("v2")["runs"]
    slices = ["default", "1ms", "0.3ms"]
    labels = ["default (2.8 ms)", "1 ms", "0.3 ms"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    ends = []
    for c, k in zip(S, (1, 2, 4)):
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
    footer(fig, source("v2"))
    save(fig, "v2_pauses")


def fig_v3():
    runs = summary("v3")["runs"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ns = [1, 2, 4, 8, 16, 32]
    for c, mode, name in ((S[0], "triad", "triad"), (S[1], "read", "read")):
        pts = sorted((r["nodes"], r["per_node"]["mean"]) for r in runs if r["mode"] == mode)
        xs, ys = zip(*pts)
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
    footer(fig, source("v3"))
    save(fig, "v3_bandwidth")


def fig_v4():
    runs = summary("v4")["runs"]
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    ax.axvline(32, color=INK2, lw=1)
    ax.text(34, 24.5, "L3", fontsize=9, color=INK2)
    for c, n in zip(S, (1, 8, 16, 32)):
        running = min(n, 16)            # 32 nodes on 16 threads: 16 run at a time
        pts = sorted((r["mb"] * running, r["per_cpu_s"]) for r in runs if r["nodes"] == n)
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=c, label=f"{n} node{'s' if n > 1 else ''}", **MARK)
    log2_axis(ax, [0.5, 2, 8, 32, 128, 512], lambda v: f"{v:g}")
    ax.set_ylim(0, 26)
    ax.set_xlabel("total working set (MB)")
    ax.set_ylabel("GB/s per CPU")
    ax.set_title("V4 Q4 matvec vs working set")
    ax.legend(loc="upper right", fontsize=9)
    footer(fig, source("v4"))
    save(fig, "v4_l3")


def mesh_hist(run_dir, period, key):
    b, n = {}, 0
    for p in sorted(run_dir.glob(f"mesh-{period}.swn*.out")):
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


def fig_v5():
    d = latest("v5")
    exp = summary("v5")["mesh"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    loads = [(100000, "10 Mbit/s"), (10000, "100 Mbit/s"), (2000, "500 Mbit/s")]
    for ax, key, e, title in ((axes[0], "kernel_near", exp["expected_near_us"][1], "Same group"),
                              (axes[1], "kernel_far", exp["expected_far_us"][1], "Other group")):
        for c, (period, name) in zip(S, loads):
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
    footer(fig, source("v5"))
    save(fig, "v5_latency")


def net_cpu(row, f, cpus=16):
    """Our nodes' kernel time plus softirq, as a share of CCD 0 per wall second. The wall window
    of a run is its traffic (sent / msgs_per_s emulated seconds, x f) plus the 2 s lead-in and the
    0.3 s drain; /proc/stat's system column is left out because it includes other users."""
    wall = row["sent"] / row["msgs_per_s"] * f + 2.3
    return (row["node_cpu_s"]["system_usec"] / wall / cpus + row["host_cpu"]["softirq"]) * 100


def fig_dilation():
    d1, d6 = latest("v5"), latest("dilation")
    s1, s6 = summary("v5"), summary("dilation")
    f = s6["dilation"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.2))
    e = s6["mesh"]["expected_near_us"][1]
    for c, (dd, ff, name) in zip(S, ((d1, 1, "f = 1"), (d6, f, f"f = {f:g}"))):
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

    for c, (s, ff, name) in zip(S, ((s1, 1, "f = 1"), (s6, f, f"f = {f:g}"))):
        pts = [(r["msgs_per_s"], net_cpu(r, ff)) for r in s["mesh"]["runs"]]
        xs, ys = zip(*pts)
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
    footer(fig, source("v5") + " and " + source("dilation"))
    save(fig, "dilation")


def baseline_run(prefix):
    """Newest runs/baseline/<prefix>-<time>/ measured with the full test (128-token prompt)."""
    for d in sorted(BASELINE.glob(f"{prefix}-2*"), reverse=True):
        try:
            s = json.loads((d / "summary.json").read_text())
        except (OSError, ValueError):
            continue
        r = {x["kind"]: x for x in s.get("results", [])}
        if r.get("prefill", {}).get("tokens") == 128:
            r["_run"], r["_summary"] = d.name, s
            return r
    return None


def fig_baseline():
    ref = baseline_run("single-pi")
    series = [("layer", "rpc{}-layer"), ("layer, no delay", "rpc{}-layer-nodelay"), ("tensor", "rpc{}-tensor")]
    nodes = (8, 15)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    width = 0.26
    for ax, kind in zip(axes, ("decode", "prefill")):
        for k, (name, pat) in enumerate(series):
            for j, n in enumerate(nodes):
                r = baseline_run(pat.format(n))
                if not r:
                    continue
                v = r[kind]["emulated_tok_s"]
                x = j + (k - 1) * width
                ax.bar(x, v, width * 0.9, color=S[k], label=name if j == 0 else None)
                ax.text(x, v, f"{v:.2f}" if v < 10 else f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
        if ref:
            v = ref[kind]["emulated_tok_s"]
            ax.axhline(v, color=INK2, lw=1)
            ax.text(1.45, v, "1 Pi", fontsize=9, color=INK2, va="bottom", ha="right")
        ax.set_xticks(range(len(nodes)), [f"{n} nodes" for n in nodes])
        ax.set_xlim(-0.5, 1.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel("tok/s (emulated)")
        ax.set_title(kind)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, fontsize=9, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle("llama.cpp RPC, Qwen4-35B-A3B Q4_K_M", x=0.06, ha="left", fontsize=12)
    fig.tight_layout()
    runs = [r for r in (baseline_run(p.format(n)) for _, p in series for n in nodes) if r] + ([ref] if ref else [])
    stamps = sorted(r["_run"].rsplit("-", 2)[-2] + "-" + r["_run"].rsplit("-", 1)[-1] for r in runs)
    llama = next((r["_summary"]["llama.cpp"] for r in runs if r["_summary"].get("llama.cpp")), None) \
        or subprocess.run(["git", "-C", str(ROOT / "third_party" / "llama.cpp"), "rev-parse", "--short=7", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    gits = sorted({r["_summary"]["git"] for r in runs if r["_summary"].get("git")})
    footer(fig, f"llama.cpp {llama} · runs/baseline/*-{stamps[0]} … {stamps[-1]}" +
           (f" · swarm {', '.join(gits)}" if gits else ""))
    save(fig, "baseline_rpc")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_topology()
    fig_v1()
    fig_v2()
    fig_v3()
    fig_v4()
    fig_v5()
    fig_dilation()
    fig_baseline()


if __name__ == "__main__":
    main()
