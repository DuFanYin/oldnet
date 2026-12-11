"""Figures for the docs, as SVG in docs/figures/.

  docker exec oldnet uv run --group plots -m analysis.figures

Reads the newest runs/emulator/<check>-*/ of each emulator check (python -m emulator.validate; before 12-08
runs/stage0/ under the old names), its summary.json and the nodes' raw output. The architecture
and topology diagrams are drawn as plain SVG (the topologies by analysis/topologies_figure.py); the data
figures with matplotlib.
"""
import json
import statistics
import subprocess
import sys
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from analysis import topologies_figure
from emulator import ROOT

plt.switch_backend("svg")
RUNS, OLD_RUNS = ROOT / "runs" / "emulator", ROOT / "runs" / "stage0"
OLD_NAMES = {"isolation": "cgroup", "cpu": "v1", "scheduling": "v2", "bandwidth": "v3", "cache": "v4",
             "resctrl": "rdt", "network": "v5"}     # the checks' names in runs/stage0/
BASELINE = ROOT / "runs" / "baseline"
OUT = ROOT / "docs" / "figures"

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
    "svg.hashsalt": "oldnet",           # same data, same file: no random ids in the SVG
})
MARK = {"marker": "o", "markersize": 7, "markeredgecolor": SURF, "markeredgewidth": 2}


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


def footer(fig, text):
    """Where the data came from, small at the bottom right."""
    fig.text(0.995, -0.01, text, ha="right", va="top", fontsize=7.5, color=INK2)


def source(check):
    """'runs/<emulator|stage0>/<dir> · commit <commit>' for the newest full run of a check."""
    d = latest(check)
    git = json.loads((d / "summary.json").read_text()).get("git")
    return f"{d.relative_to(ROOT)}" + (f" · commit {git}" if git else "")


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

    def rect(self, x, y, w, h, fill=SURF, stroke=AXIS, rx=8, dash=False, sw=1, ident=None):
        d = ' stroke-dasharray="5 4"' if dash else ""
        i = f' id="{ident}"' if ident else ""
        self.items.append(f'<rect{i} x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def text(self, x, y, s, size=12, color=INK, weight="normal", anchor="start", halo=False):
        h = f' stroke="{SURF}" stroke-width="5" stroke-linejoin="round" paint-order="stroke"' if halo else ""
        self.items.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
                          f'text-anchor="{anchor}"{h}>{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, color=AXIS, sw=1.5, arrow=False, ident=None):
        a = ' marker-end="url(#arrow)"' if arrow else ""
        i = f' id="{ident}"' if ident else ""
        self.items.append(f'<line{i} x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                          f'stroke-width="{sw}" stroke-linecap="round"{a}/>')

    def arrowhead(self, x1, y1, x2, y2, color, size=9):
        """a filled triangle at (x2, y2) pointing along the segment from (x1, y1)"""
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        p = [(x2, y2), (x2 - size * math.cos(a - 0.45), y2 - size * math.sin(a - 0.45)),
             (x2 - size * math.cos(a + 0.45), y2 - size * math.sin(a + 0.45))]
        self.items.append(f'<polygon points="{" ".join(f"{px:.1f},{py:.1f}" for px, py in p)}" fill="{color}"/>')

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
    for i, ln in enumerate(lines):
        if isinstance(ln, tuple):
            svg.text(x + 12, y + 42 + i * 18, ln[0], size=11, color=INK)
            svg.text(x + 12 + col, y + 42 + i * 18, ln[1], size=11, color=INK2)
        else:
            svg.text(x + 12, y + 42 + i * 18, ln, size=11, color=INK2)


def fig_architecture():
    g = Svg(900, 410)
    g.rect(10, 10, 880, 390, fill=PLANE, stroke=AXIS)
    g.text(26, 34, "host · 4 CCDs", size=13, color=INK2)
    g.rect(26, 48, 848, 336, fill=SURF, stroke=AXIS)
    g.text(42, 72, "container · CCD 0", size=13, weight="bold")

    # control plane: config -> emulator -> launch, the experiments beside
    for y, name in ((92, "config"), (168, "emulator"), (244, "launch")):
        g.rect(42, y, 170, 48, fill=SURF, stroke=INK2)
        g.text(127, y + 29, name, size=13, anchor="middle")
    g.line(127, 140, 127, 168, color=INK2, arrow=True)
    g.line(127, 216, 127, 244, color=INK2, arrow=True)
    g.rect(42, 320, 170, 48, fill=SURF, stroke=INK2)
    g.text(127, 349, "experiments, emulator.validate", size=13, anchor="middle")
    g.line(212, 268, 262, 268, color=INK2, arrow=True)

    # data plane: nodes, netem, bridges
    g.rect(262, 92, 596, 36, fill=SURF, stroke=AXIS)
    g.text(560, 115, "cgroup /nodes/n*", size=12, anchor="middle")
    xs = [262 + i * 152 for i in range(4)]
    for i, x in enumerate(xs):
        name = ["n0", "n1", "…", "nN"][i]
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
    g.text(560, 315, "access switch bridges ─ core bridge", size=12, anchor="middle")

    g.save("arch")


def fig_hardware():
    """The host as OldNet uses it, laid out along the data's way: one column per hardware thread,
    from the node's weights in DRAM up through the I/O die, its CCD's link, its L3 way, its core's
    L2 and L1, to the thread, and the nodes' network on top. Every token, the computing node's
    column carries its weights up (hundreds of MB) and a 32 KB message runs along the network to
    the next node's column. Elements carry ids (col-<cpu>-<part>) for a later animation driven by
    the nodes' traces. Slot r: a thread with its own resctrl group, on CCD r mod 4."""
    CW, GAP, X0 = 22, 26, 210			# column width, gap between CCDs, left margin for the layer names
    g = Svg(X0 + 4 * 16 * CW + 3 * GAP + 230, 760)
    GRAY, NODE, L2C = "#efefef", BLUE_WASH, "#f4f4f4"
    P1, P2, P3 = S[3], S[0], S[1]		# load, weights, messages
    rows = {"net": 70, "netem": 104, "thread": 140, "core": 232, "l3": 300, "link": 332, "iod": 410, "ddr": 470,
            "dram": 520}

    def col_x(ccd, k, t):
        return X0 + ccd * (16 * CW + GAP) + (2 * k + t) * CW

    def slot_of(ccd, k, t):
        if t == 0:
            return 4 * k + ccd
        return 32 + 4 * k + ccd if k < 7 else None	# core 7's second thread: spare

    g.text(20, 30, "Threadripper PRO 9975WX as OldNet uses it: one column per thread, data moves up and along",
           size=15, weight="bold")
    labels = [("net", "nodes' network", "bridge · veth · 1 Gbit, 0.2 ms ×4"), ("netem", "netem", "both ends"),
              ("thread", "threads", "64 · slot = own MBA + L3 way"), ("core", "cores", "32 · L1 48K+32K, L2 1 MB"),
              ("l3", "L3 ways", "16 × 2 MB per CCD (CAT)"), ("link", "CCD links", "≈55 GB/s · 2.5 GB/s per slot (MBA)"),
              ("iod", "I/O die", "Infinity Fabric · PCIe"), ("ddr", "DDR5", "channels"),
              ("dram", "DRAM 503 GiB", "each node's weights")]
    for key, name, sub in labels:
        y = rows[key] + (18 if key in ("thread", "core", "iod", "dram") else 4)
        g.text(20, y, name, size=12, weight="bold")
        g.text(20, y + 15, sub, size=10, color=INK2)

    xs_all = []
    for ccd in range(4):
        x0 = col_x(ccd, 0, 0)
        g.text(x0 + 8 * CW, 58, f"CCD{ccd}", size=12, weight="bold", anchor="middle")
        for k in range(8):
            # the core: L1 and L2, shared by its two threads
            cx = col_x(ccd, k, 0)
            g.rect(cx + 1, rows["core"], 2 * CW - 2, 52, fill=L2C, stroke=AXIS, rx=4, ident=f"core-{8 * ccd + k}")
            g.text(cx + CW, rows["core"] + 22, "L2", size=10, color=INK2, anchor="middle")
            g.text(cx + CW, rows["core"] + 38, "L1", size=9, color=INK2, anchor="middle")
            for t in range(2):
                x = col_x(ccd, k, t)
                cpu = 8 * ccd + k + 32 * t
                slot = slot_of(ccd, k, t)
                on = slot is not None
                xm = x + CW / 2
                xs_all.append(xm)
                g.rect(x + 2, rows["thread"], CW - 4, 80, fill=NODE if on else GRAY, stroke=S[0] if on else AXIS,
                       rx=3, ident=f"col-{cpu}-thread")
                g.text(xm, rows["thread"] + 34, str(slot) if on else "–", size=9, anchor="middle",
                       color=INK if on else INK2)
                g.text(xm, rows["thread"] + 70, str(cpu), size=8, color=INK2, anchor="middle")
                if on:	# the node's link to the network, netem at its end
                    g.line(xm, rows["thread"], xm, rows["net"] + 2, color=AXIS, sw=1, ident=f"col-{cpu}-veth")
                    g.rect(x + 5, rows["netem"], CW - 10, 10, fill=SURF, stroke=P3, rx=2, ident=f"col-{cpu}-netem")
                # its L3 way and its share of the CCD's link
                w = 2 * k + t
                g.rect(x + 2, rows["l3"], CW - 4, 20, fill=NODE if w < 15 else GRAY,
                       stroke=S[0] if w < 15 else AXIS, rx=2, ident=f"col-{cpu}-l3")
                g.line(xm, rows["l3"] + 20, x0 + 8 * CW, rows["iod"], color=AXIS, sw=0.6, ident=f"col-{cpu}-link")
                # its weights in DRAM
                if on:
                    g.rect(x + 2, rows["dram"], CW - 4, 56, fill=NODE, stroke=S[0], rx=3, ident=f"col-{cpu}-dram")
        g.text(x0 + 8 * CW, rows["l3"] + 36, "", size=1)
    # the network: one bridge, every node's veth on it
    g.line(min(xs_all), rows["net"], max(xs_all), rows["net"], color=INK2, sw=3, ident="bridge")
    # the I/O die, DDR5 channels, DRAM
    xr = col_x(3, 7, 1) + CW
    g.rect(X0, rows["iod"], xr - X0, 44, fill=SURF, stroke=INK2, rx=6, ident="iod")
    for c in range(8):
        xc = X0 + (c + 0.5) * (xr - X0) / 8
        g.line(xc, rows["iod"] + 44, xc, rows["dram"], color=INK2, sw=2, ident=f"ddr-{c}")
    g.rect(X0, rows["dram"] + 64, xr - X0, 30, fill=GRAY, stroke=AXIS, rx=4)
    g.text(X0 + 10, rows["dram"] + 84, "container 64 GiB (the nodes' weights above, caches, buffers) · rest "
           "of the machine 439 GiB", size=10, color=INK2)
    # PCIe: the model file's disk, at the right end of the I/O die
    nx = xr + 40
    g.line(xr, rows["iod"] + 22, nx, rows["iod"] + 22, color=P1, sw=2.5, ident="pcie")
    g.rect(nx, rows["iod"] - 6, 180, 56, fill=NODE, stroke=P1, sw=2, rx=6, ident="nvme0")
    g.text(nx + 10, rows["iod"] + 16, "nvme0 · 4 TB", size=12, weight="bold")
    g.text(nx + 10, rows["iod"] + 34, "model files 30.6 GB", size=10, color=INK2)

    # one moment: slot 5 (CCD1, core 1) computes; its message to slot 6 (CCD2, core 1) is on its way
    a, b = col_x(1, 1, 0) + CW / 2, col_x(2, 1, 0) + CW / 2
    for y1, y2 in ((rows["dram"], rows["iod"] + 44), (rows["iod"], rows["l3"] + 20), (rows["l3"], rows["core"] + 52),
                   (rows["core"], rows["thread"] + 80)):
        g.line(a, y1, a, y2 + 4, color=P2, sw=4)
        g.arrowhead(a, y1, a, y2, P2, 10)
    g.line(a, rows["thread"], a, rows["net"], color=P3, sw=3)
    g.line(a, rows["net"], (a + b) / 2, rows["net"], color=P3, sw=4)
    g.circle((a + b) / 2, rows["net"], 7, P3)
    g.text(a, rows["dram"] + 130, "", size=1)
    g.text(xr + 40, 160, "one moment of a token:", size=12, weight="bold")
    g.text(xr + 40, 182, "slot 5 reads its weights", size=11, color=P2)
    g.text(xr + 40, 198, "(DRAM → I/O die → link", size=10, color=INK2)
    g.text(xr + 40, 212, "→ L3 way → L2 → L1)", size=10, color=INK2)
    g.text(xr + 40, 236, "then sends 32 KB along", size=11, color=P3)
    g.text(xr + 40, 252, "the network to slot 6", size=11, color=P3)
    g.text(xr + 40, 290, "load, once: nvme0 →", size=11, color=P1)
    g.text(xr + 40, 306, "I/O die → DRAM", size=11, color=P1)
    g.text(xr + 40, 340, "grey: spare thread", size=10, color=INK2)
    g.text(xr + 40, 354, "and L3 way", size=10, color=INK2)
    g.text(xr + 210, 750, "read on the host 2026-12-08 (sysfs, lsblk)", size=10, color=INK2, anchor="end")
    g.save("hardware")


def fig_topology():
    """the four topologies emulator/network.py builds (analysis/topologies_figure.py)"""
    out = OUT / "topologies.svg"
    out.write_text(topologies_figure.combined())
    print(out)


# ---------------------------------------------------------------- data figures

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


def fig_llama_rpc():
    ref = baseline_run("single-pi")
    series = [("layer", "rpc{}-layer"), ("layer, no delay", "rpc{}-layer-nodelay"), ("tensor", "rpc{}-tensor")]
    nodes = (8, 15)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    width = 0.26
    for ax, kind in zip(axes, ("decode", "prefill"), strict=False):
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
           (f" · commit{'s' if len(gits) > 1 else ''} {', '.join(gits)}" if gits else ""))
    save(fig, "llama_rpc")


ENGINE_UNTIL = "20261207-150839"   # the last run of docs/results/speed.md's throughput figure (phase 2,
                                   # the host's CPU); later runs measure other things


def engine_runs(head_split=False):
    """(nodes, concurrency, total tok/s, run) of the engine runs on emulated nodes with default TCP, up to
    ENGINE_UNTIL: the head on the last node, or (head_split) on nodes of its own."""
    out = []
    pattern = "emu*-bytes-h*-2*" if head_split else "emu*-bytes-2*"
    for d in sorted((ROOT / "runs" / "engine").glob(pattern)):
        try:
            s = json.loads((d / "summary.json").read_text())
        except (OSError, ValueError):
            continue
        if not s.get("pass") or "total_tok_s" not in s or s.get("prompts", "short") != "short":
            continue
        if d.name[-15:] > ENGINE_UNTIL:
            continue
        conc = s.get("concurrency")
        if conc is None:	# runs before run.py recorded it: read the log
            first = (d / "summary.txt").read_text().split("\n")[0]
            conc = int(first.split("concurrency ")[1].split(",")[0])
        # measurement runs only (others check or diagnose something): one request of 64 tokens, or
        # 2S requests of 32 tokens
        if s.get("n_gen") not in (None, 32, 64) or conc > 1 and s.get("requests") not in (None, 2 * conc):
            continue
        out.append((s["nodes"], conc, s["total_tok_s"], d.name))
    return out


def fig_engine_throughput():
    runs, split = engine_runs(), engine_runs(head_split=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    for c, n in zip(S, (8, 15), strict=False):
        for rs, style, label in ((runs, dict(MARK), f"{n} nodes"),
                                 (split, dict(MARK, marker="D", markersize=6.5), f"{n} nodes, head split")):
            best = {}
            for nn, conc, tps, _name in rs:
                if nn == n:
                    best[conc] = tps	# the newest run of each concurrency
            pts = sorted(best.items())
            if pts:
                ax.plot(*zip(*pts, strict=False), color=c, ls="-" if rs is runs else "none", label=label, **style)
    ax.axhline(16.6, color=INK2, lw=1)
    ax.text(1.05, 17.3, "head on the last node", fontsize=9, color=INK2)
    log2_axis(ax, [1, 2, 4, 8, 16], lambda v: f"{v:g}")
    ax.set_ylim(0, 33)
    ax.set_xlabel("requests in flight")
    ax.set_ylabel("tok/s (emulated)")
    ax.set_title("Engine, several requests")
    ax.legend(loc="upper left", fontsize=9)
    stamps = sorted(name.rsplit("-", 2)[-2] + "-" + name.rsplit("-", 1)[-1] for _, _, _, name in runs + split)
    footer(fig, f"runs/engine/emu*-bytes-*{stamps[0]} … {stamps[-1]}")
    save(fig, "engine_throughput")


# ---------------------------------------------------------------- the first part: the fewest nodes are the fastest

DUO_NODES = (224, 240, 256, 384, 512, 640)   # 16 nodes a stage; 224 = 14 stages of at most 3 layers, the fewest
                                             # that fit; 640 = 40 stages of one layer, the most without replicas
FIT_LIST = ROOT / "runs" / "old" / "scale" / "fit-20261208-0721.txt"   # the runs the performance model is fitted on


def passed(pattern, n_gen=None):
    """the runs under runs/engine matching pattern whose check passed (of n_gen tokens if given), oldest first"""
    ok = []
    for d in (ROOT / "runs" / "engine").glob(pattern):
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            if s.get("pass") and (n_gen is None or s.get("n_gen") == n_gen):
                ok.append(d)
    return sorted(ok, key=lambda d: d.name[-15:])


def newest_passed(pattern):
    """the newest run under runs/engine matching pattern whose check passed, or None"""
    ok = passed(pattern)
    return ok[-1] if ok else None


def duo_runs():
    """{key: run dir}, the newest of each: one node equivalent to a Duo 256M holding the model ("one"), and the
    split layouts of n nodes in stages of 16 (n)"""
    runs = {"one": newest_passed("emu1-bytes-duo256m-2*")}
    runs |= {n: newest_passed(f"emu{n}-bytes-s16-*-duo256m-2*") for n in DUO_NODES}
    return {k: d for k, d in runs.items() if d}


def ms_per_token(d):
    return 1e3 / json.loads((d / "summary.json").read_text())["decode_tok_s"]


def duo_model(ns):
    """ms per token the performance model gives for n nodes equivalent to a Duo 256M in stages of 16 (fitted on
    Pi 5 runs)"""
    from analysis import layouts as layoutmod
    from analysis import speed_model as md
    from experiments import MODEL
    dense, exp, head = md.layer_bytes()
    m = md.Model(dense, exp, head, md.fit(dense, exp, head))
    c = layoutmod.costs(MODEL)
    cur = md.Current(m, c, md.read_runs(FIT_LIST)).on("duo256m")
    return {n: cur.split(layoutmod.split_layout(c, n, 16)[0], 16) * 1e3 for n in ns}


def duo_breakdown(d):
    """a token's time in ms: (reading weights, the rest of the CPU, waiting on all-reduces and passes between stages),
    from the run's breakdown.json (analysis.analyze), or for one node its decode steps in its trace"""
    bd = d / "breakdown.json"
    if bd.exists():
        b = json.loads(bd.read_text())
        P = b["split_layers"]
        G = b["nodes"] // P

        def total(key):
            return sum(statistics.mean(b[key][g * P:(g + 1) * P]) for g in range(G))
        mem = total("per_node_mem_ms")
        cpu = total("per_node_compute_ms") - mem + total("per_node_build_ms")
        return mem, cpu, total("per_node_wait_ms") + b["between_groups_ms"]
    from analysis import analyze
    dec = [v for (_seq, step, _node), v in analyze.node_steps(analyze.load(d)).items() if step > 0 and "mem" in v]
    mem = statistics.mean(v["mem"] for v in dec) / 1e6
    return mem, statistics.mean(v["compute"] + v["build"] for v in dec) / 1e6 - mem, 0.0


def fig_fewest_nodes():
    runs = duo_runs()
    ns = [n for n in DUO_NODES if n in runs]
    if not ns or "one" not in runs:
        print("figures: no runs of nodes equivalent to a Duo 256M yet (runs/engine/emu*-duo256m-*)")
        return
    reps = {n: [ms_per_token(d) / 1e3 for d in passed(f"emu{n}-bytes-s16-*-duo256m-2*", 32)] or
            [ms_per_token(runs[n]) / 1e3] for n in ns}
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    meas = [statistics.mean(reps[n]) for n in ns]
    ax.plot(ns, meas, color=S[0], label="measured, stages of 16 (mean; circles: each run)", **MARK)
    for n in ns:
        if len(reps[n]) > 1:
            ax.plot([n] * len(reps[n]), reps[n], ls="none", marker="o", markersize=4.5, mfc=SURF, mec=S[0],
                    mew=1.2, zorder=4)
    model = duo_model(ns)
    ax.plot(ns, [model[n] / 1e3 for n in ns], color=S[1], ls="--", lw=1.5, label="performance model (fitted on Pi 5)")
    one = ms_per_token(runs["one"]) / 1e3
    ax.axhline(one, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.text(ns[-1], one - 0.35, f"one such node holding the whole model: {one:.1f} s", ha="right", va="top", fontsize=9,
            color=INK2)
    crowded = {240}             # between 224 and 256: its value is in the table
    for n, y in zip(ns, meas, strict=True):
        if n not in crowded:
            ax.annotate(f"{y:.2f} s", (n, max(reps[n])), textcoords="offset points", xytext=(0, 9), ha="center",
                        fontsize=8.5, color=INK)
    ax.set_xticks(ns, ["" if n in crowded else str(n) for n in ns])
    ax.set_xlim(ns[0] - 50, ns[-1] + 50)
    ax.set_ylim(0, one * 1.08)
    ax.set_xlabel("compute nodes equivalent to a Duo 256M, in stages of 16 "
                  "(224: 14 stages, the fewest that hold the model; 640: 40 stages)")
    ax.set_ylabel("seconds per token")
    ax.set_title("One stream on compute nodes equivalent to a Duo 256M: the fewest that hold the model are the fastest")
    ax.legend(loc="center left", fontsize=9)
    stamps = sorted(runs[k].name[-15:] for k in ["one", *ns] if k in runs)
    fig.text(0.995, -0.07, f"runs/engine/emu*-duo256m-{stamps[0]} ... {stamps[-1]}; model: analysis/speed_model.py "
             f"fitted on {FIT_LIST.name}", ha="right", va="top", fontsize=7.5, color=INK2)
    save(fig, "fewest_nodes")


def fig_fewest_nodes_time():
    runs = duo_runs()
    keys = [k for k in ("one", *DUO_NODES) if k in runs]
    if len(keys) < 2:
        return
    parts = [duo_breakdown(runs[k]) for k in keys]
    names = ("reading weights", "the rest of the CPU", "all-reduces and passes")
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    x = range(len(keys))
    bottom = [0.0] * len(keys)
    for j, (name, col) in enumerate(zip(names, S, strict=False)):
        h = [p[j] / 1e3 for p in parts]
        ax.bar(x, h, 0.56, bottom=bottom, color=col, label=name, edgecolor=SURF, linewidth=2)
        for i, (b0, v) in enumerate(zip(bottom, h, strict=True)):
            if v > 0.25:        # white on the blue, ink on the lighter orange and aqua
                ax.text(i, b0 + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=8.5,
                        color=SURF if j == 0 else INK)
        bottom = [b + v for b, v in zip(bottom, h, strict=True)]
    for i, tot in enumerate(bottom):
        ax.text(i, tot + 0.15, f"{tot:.2f} s", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_ylim(0, max(bottom) * 1.12)
    ax.set_xticks(list(x), ["one node\n(whole model)" if k == "one" else f"{k} nodes\n({k // 16} stages)"
                            for k in keys])
    ax.set_ylabel("seconds per token")
    ax.set_title("Where a token's time goes on compute nodes equivalent to a Duo 256M")
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(axis="x", visible=False)
    stamps = sorted(runs[k].name[-15:] for k in keys)
    fig.text(0.995, -0.07, f"analysis.analyze of runs/engine/emu*-duo256m-{stamps[0]} ... {stamps[-1]} (one node: its "
             "trace)", ha="right", va="top", fontsize=7.5, color=INK2)
    save(fig, "fewest_nodes_time")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig_architecture()
    fig_hardware()
    fig_topology()
    fig_cpu()
    fig_scheduling()
    fig_bandwidth()
    fig_cache()
    fig_network()
    fig_dilation()
    fig_llama_rpc()
    fig_engine_throughput()
    fig_fewest_nodes()
    fig_fewest_nodes_time()


if __name__ == "__main__":
    main()
