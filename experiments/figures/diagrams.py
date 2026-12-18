"""The diagrams, as plain SVG: the emulator's architecture (arch), the host as the emulator uses it (hardware), and the
four topologies emulator/network.py builds (topologies)."""
import math

from emulator import network
from experiments.figures.style import (
    AXIS,
    BLUE_DARK,
    BLUE_WASH,
    FONT,
    GRID,
    INK,
    INK2,
    PLANE,
    SURF,
    S,
    SvgFigure,
    write_svg,
)


def fig_architecture():
    g = SvgFigure(900, 410)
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
    g = SvgFigure(X0 + 4 * 16 * CW + 3 * GAP + 230, 760)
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

    # one moment: slot 5 (CCD1, core 1) computes; its message to slot 6 (CCD2, core 1) is in flight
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
    """the two topologies emulator/network.py builds, 32 nodes, 4 per access switch, side by side with one legend"""
    write_svg("topologies", combined())


# ---------------------------------------------------------------- the topologies

N, LEAF = 32, 4
W, PANEL_H, LEGEND_H = 960, 670, 90
NODE, ACC_C, LEAF_C, TOP_C, FAB_C = INK2, AXIS, S[0], BLUE_DARK, S[0]
TITLES = {"star": "Star: one access switch", "tree": "Tree: 8 access switches under a core switch"}


def graph(topology):
    nodes = [{"id": i, "ns": f"n{i}"} for i in range(N)]
    g = network.build(topology, nodes, LEAF, network.ACCESS, network.FABRIC, lambda ln: ln)
    return g, nodes


def layout(topology, g):
    """positions of switches and nodes"""
    pos = {}
    leaves = [s["name"] for s in g["switches"] if "subnet" in s]
    if topology == "star":
        pos[leaves[0]] = (W / 2, 365)
        for i in range(N):
            a = 2 * math.pi * i / N - math.pi / 2
            pos[f"n{i}"] = (W / 2 + 260 * math.cos(a), 365 + 260 * math.sin(a))
        return pos
    xs = [W * (x + 0.5) / len(leaves) for x in range(len(leaves))]
    for x, name in enumerate(leaves):
        pos[name] = (xs[x], 400)
        for k in range(LEAF):           # a row under the switch
            pos[f"n{x * LEAF + k}"] = (xs[x] + 24 * (k - (LEAF - 1) / 2), 500)
    pos[network.CORE] = (W / 2, 190)
    return pos


def panel(topology):
    """one topology's title, links, nodes and switches, in a W x PANEL_H frame"""
    g, nodes = graph(topology)
    pos = layout(topology, g)
    sub = (f"{N} nodes on one switch; one-way delay between two nodes: 2 access links" if g["leaves"] == 1 else
           f"{N} nodes, {g['leaf_size']} per access switch; one-way delay between two nodes: 2 access links, "
           "plus the fabric links of the path")
    out = [f'<text x="24" y="38" font-size="20" font-weight="600" fill="{INK}">{TITLES[topology]}</text>',
           f'<text x="24" y="62" font-size="13" fill="{INK2}">{sub}</text>']
    for ln in g["links"]:           # links under the boxes
        (x1, y1), (x2, y2) = (pos[e["ns"]] for e in ln["ends"])
        fab = ln["kind"] == "fabric"
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="{FAB_C if fab else ACC_C}" stroke-width="{2.5 if fab else 1}"/>')
    for n in nodes:
        x, y = pos[n["ns"]]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{NODE}" stroke="{SURF}" stroke-width="1.5">'
                   f'<title>node {n["id"]} ({n["ns"]}) {n["ip"]}</title></circle>')
    for s in g["switches"]:
        x, y = pos[s["name"]]
        leaf = "subnet" in s
        w, h = (64, 26) if leaf else (76, 30)
        out.append(f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w}" height="{h}" rx="4" '
                   f'fill="{LEAF_C if leaf else TOP_C}" stroke="{SURF}" stroke-width="2">'
                   f'<title>{s["name"]}{" " + s["subnet"] if leaf else ""}</title></rect>')
        out.append(f'<text x="{x:.1f}" y="{y + 4.5:.1f}" font-size="12" fill="{SURF}" text-anchor="middle">'
                   f'{s["name"]}</text>')
    return out


def legend(y, width):
    """the legend's two rows from y, and the provenance at the bottom right"""
    out = [f'<circle cx="34" cy="{y}" r="5" fill="{NODE}"/>',
           f'<text x="48" y="{y + 4}" font-size="12" fill="{INK}">node (Pi-class)</text>',
           f'<rect x="170" y="{y - 9}" width="30" height="18" rx="3" fill="{LEAF_C}"/>',
           f'<text x="208" y="{y + 4}" font-size="12" fill="{INK}">access switch (one L2 segment, its gateway)</text>',
           f'<line x1="24" y1="{y + 26}" x2="54" y2="{y + 26}" stroke="{ACC_C}" stroke-width="1"/>',
           f'<text x="62" y="{y + 30}" font-size="12" fill="{INK}">access link, 1 Gbit, 0.2 ms</text>',
           f'<rect x="490" y="{y - 9}" width="30" height="18" rx="3" fill="{TOP_C}"/>',
           f'<text x="528" y="{y + 4}" font-size="12" fill="{INK}">core switch (routes)</text>',
           f'<line x1="250" y1="{y + 26}" x2="280" y2="{y + 26}" stroke="{FAB_C}" stroke-width="2.5"/>',
           f'<text x="288" y="{y + 30}" font-size="12" fill="{INK}">fabric link, 10 Gbit, 0.3 ms (routed)</text>']
    return out + [f'<text x="{width - 24}" y="{y + 56}" font-size="10" fill="{INK2}" text-anchor="end">'
                  "emulator/network.py build(), drawn by experiments/figures/diagrams.py</text>"]


def page(width, height, body):
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                      f'viewBox="0 0 {width} {height}" font-family="{FONT}">',
                      f'<rect width="{width}" height="{height}" fill="{SURF}"/>', *body, "</svg>"]) + "\n"


def combined():
    """the two topologies in one figure, side by side, with one legend"""
    row = []
    for k, t in enumerate(network.TOPOLOGIES):
        row += [f'<g transform="translate({W * k},0)">', *panel(t),
                f'<rect x="8" y="8" width="{W - 16}" height="{PANEL_H - 16}" rx="6" fill="none" '
                f'stroke="{GRID}"/>', "</g>"]
    return page(2 * W, PANEL_H + LEGEND_H, row + legend(PANEL_H + 20, 2 * W))
