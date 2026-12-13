"""The four topologies as src/emulator/network.py builds them, 32 nodes, 4 per access switch, as plain SVG:
src/analysis/figures.py writes them together to docs/figures/topologies.svg."""
import math

from emulator import network

N, LEAF, SPINES = 32, 4, 4
ACCESS = {"rate": "1gbit", "delay": "0.2ms", "jitter": "0ms", "loss": "0%"}
FABRIC = {"rate": "10gbit", "delay": "0.3ms", "jitter": "0ms", "loss": "0%"}
W, PANEL_H, LEGEND_H = 960, 670, 90
INK, MUTED, NODE, ACC_C = "#1f2328", "#59636e", "#9aa3ad", "#c4c9d0"
LEAF_C, TOP_C, FAB_C = "#2f6db5", "#1f3b63", "#2f6db5"
TITLES = {"star": "Star: one access switch", "tree": "Tree: 8 access switches under a core switch",
          "leaf-spine": "Leaf-spine: 8 access switches, each linked to every one of 4 spines",
          "ring": "Ring: 8 access switches, each linked to its two neighbours"}


def graph(topology):
    nodes = [{"id": i, "ns": f"n{i}"} for i in range(N)]
    g = network.build(topology, nodes, LEAF, SPINES, ACCESS, FABRIC, lambda ln: ln)
    return g, nodes


def fan(cx, cy, angle, count, radius, spread):
    """count points on an arc around (cx, cy), centred on angle (radians)"""
    return [(cx + radius * math.cos(a), cy + radius * math.sin(a))
            for a in (angle + spread * (k / (count - 1) - 0.5) for k in range(count))]


def layout(topology, g):
    """positions of switches and nodes"""
    pos = {}
    leaves = [s["name"] for s in g["switches"] if "subnet" in s]
    tops = [s["name"] for s in g["switches"] if "subnet" not in s]
    if topology == "star":
        pos[leaves[0]] = (W / 2, 365)
        for i in range(N):
            a = 2 * math.pi * i / N - math.pi / 2
            pos[f"n{i}"] = (W / 2 + 260 * math.cos(a), 365 + 260 * math.sin(a))
        return pos
    if topology == "ring":
        cx, cy = W / 2, 365
        for x, name in enumerate(leaves):
            a = 2 * math.pi * x / len(leaves) - math.pi / 2
            pos[name] = (cx + 150 * math.cos(a), cy + 150 * math.sin(a))
            for k, p in enumerate(fan(*pos[name], a, LEAF, 90, 0.7)):
                pos[f"n{x * LEAF + k}"] = p
        return pos
    xs = [W * (x + 0.5) / len(leaves) for x in range(len(leaves))]
    for x, name in enumerate(leaves):
        pos[name] = (xs[x], 400)
        for k in range(LEAF):           # a row under the switch
            pos[f"n{x * LEAF + k}"] = (xs[x] + 24 * (k - (LEAF - 1) / 2), 500)
    for k, name in enumerate(tops):
        pos[name] = (W * (k + 0.5) / len(tops) if len(tops) > 1 else W / 2, 190)
    return pos


def panel(topology):
    """one topology's title, links, nodes and switches, in a W x PANEL_H frame"""
    g, nodes = graph(topology)
    pos = layout(topology, g)
    sub = (f"{N} nodes on one switch; one-way delay between two nodes: 2 access links" if g["leaves"] == 1 else
           f"{N} nodes, {g['leaf_size']} per access switch; one-way delay between two nodes: 2 access links, "
           "plus the fabric links of the path")
    out = [f'<text x="24" y="38" font-size="20" font-weight="600" fill="{INK}">{TITLES[topology]}</text>',
           f'<text x="24" y="62" font-size="13" fill="{MUTED}">{sub}</text>']
    for ln in g["links"]:           # links under the boxes
        (x1, y1), (x2, y2) = (pos[e["ns"]] for e in ln["ends"])
        fab = ln["kind"] == "fabric"
        out.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                   f'stroke="{FAB_C if fab else ACC_C}" stroke-width="{2.5 if fab else 1}"/>')
    for n in nodes:
        x, y = pos[n["ns"]]
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{NODE}" stroke="#ffffff" stroke-width="1.5">'
                   f'<title>node {n["id"]} ({n["ns"]}) {n["ip"]}</title></circle>')
    for s in g["switches"]:
        x, y = pos[s["name"]]
        leaf = "subnet" in s
        w, h = (64, 26) if leaf else (76, 30)
        out.append(f'<rect x="{x - w / 2:.1f}" y="{y - h / 2:.1f}" width="{w}" height="{h}" rx="4" '
                   f'fill="{LEAF_C if leaf else TOP_C}" stroke="#ffffff" stroke-width="2">'
                   f'<title>{s["name"]}{" " + s["subnet"] if leaf else ""}</title></rect>')
        out.append(f'<text x="{x:.1f}" y="{y + 4.5:.1f}" font-size="12" fill="#ffffff" text-anchor="middle">'
                   f'{s["name"]}</text>')
    return out, len(g["switches"]) > g["leaves"], g["leaves"] > 1


def legend(y, width, tops, fabric):
    """the legend's two rows from y, and the provenance at the bottom right"""
    out = [f'<circle cx="34" cy="{y}" r="5" fill="{NODE}"/>',
           f'<text x="48" y="{y + 4}" font-size="12" fill="{INK}">node (Pi-class)</text>',
           f'<rect x="170" y="{y - 9}" width="30" height="18" rx="3" fill="{LEAF_C}"/>',
           f'<text x="208" y="{y + 4}" font-size="12" fill="{INK}">access switch (one L2 segment, its gateway)</text>',
           f'<line x1="24" y1="{y + 26}" x2="54" y2="{y + 26}" stroke="{ACC_C}" stroke-width="1"/>',
           f'<text x="62" y="{y + 30}" font-size="12" fill="{INK}">access link, 1 Gbit, 0.2 ms</text>']
    if tops:
        out += [f'<rect x="490" y="{y - 9}" width="30" height="18" rx="3" fill="{TOP_C}"/>',
                f'<text x="528" y="{y + 4}" font-size="12" fill="{INK}">core / spine switch (routes)</text>']
    if fabric:
        out += [f'<line x1="250" y1="{y + 26}" x2="280" y2="{y + 26}" stroke="{FAB_C}" stroke-width="2.5"/>',
                f'<text x="288" y="{y + 30}" font-size="12" fill="{INK}">fabric link, 10 Gbit, 0.3 ms (routed; '
                "ECMP where paths tie)</text>"]
    return out + [f'<text x="{width - 24}" y="{y + 56}" font-size="10" fill="{MUTED}" text-anchor="end">'
                  "src/emulator/network.py build(), drawn by src/analysis/topologies_figure.py, 2026-12-08</text>"]


def page(width, height, body):
    return "\n".join([f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                      f'viewBox="0 0 {width} {height}" font-family="Helvetica, Arial, sans-serif">',
                      f'<rect width="{width}" height="{height}" fill="#ffffff"/>', *body, "</svg>"]) + "\n"


def combined():
    """the four topologies in one figure, two by two, with one legend"""
    grid = []
    for k, t in enumerate(network.TOPOLOGIES):
        body = panel(t)[0]
        x, y = W * (k % 2), PANEL_H * (k // 2)
        grid += [f'<g transform="translate({x},{y})">', *body,
                 f'<rect x="8" y="8" width="{W - 16}" height="{PANEL_H - 16}" rx="6" fill="none" '
                 'stroke="#e3e6ea"/>', "</g>"]
    return page(2 * W, 2 * PANEL_H + LEGEND_H, grid + legend(2 * PANEL_H + 20, 2 * W, True, True))
