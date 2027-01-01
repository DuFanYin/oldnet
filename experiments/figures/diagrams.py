"""The diagrams, as plain SVG: the emulator's architecture (arch), the host as the emulator uses it (hardware), and the
network emulator/cluster/network.py builds (wan)."""

import math
from collections.abc import Iterable

from emulator.cluster import network
from emulator.cluster.names import WAN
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


def fig_architecture() -> None:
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
    g.text(560, 315, "the router (wan): a veth pair to each node", size=12, anchor="middle")

    g.save("arch")


def mbit(rate: str) -> str:
    return f"{network.rate_bps(rate) / 1e6:g}"


def fig_wan() -> None:
    """the network emulator/cluster/network.py builds, 32 nodes"""
    write_svg("wan", svg_document(W, PANEL_H + LEGEND_H, panel() + legend(PANEL_H + 20, W)))


# ---------------------------------------------------------------- the network

N = 32
W, PANEL_H, LEGEND_H = 960, 670, 90
NODE, LINK_C, WAN_C = INK2, AXIS, BLUE_DARK


def panel() -> list[str]:
    """the title, the links, the nodes on a circle and the router amid them, in a W x PANEL_H frame"""
    links = network.build(N)
    link = network.system_link()
    cx, cy = W / 2, 365
    pos: dict[str, tuple[float, float]] = {WAN: (cx, cy)}
    for i in range(N):
        a = 2 * math.pi * i / N - math.pi / 2
        pos[f"n{i}"] = (cx + 260 * math.cos(a), cy + 260 * math.sin(a))
    out = [
        f'<text x="24" y="38" font-size="20" font-weight="600" fill="{INK}">A wide-area network: every node on a '
        f"link of its own</text>",
        f'<text x="24" y="62" font-size="13" fill="{INK2}">{N} nodes; from one node to another: its link up, '
        f"{link.delay} across (and a jitter of {link.jitter} on average), the other's link down</text>",
    ]
    for ln in links:  # under the boxes
        (x1, y1), (x2, y2) = pos[ln.node.ns], pos[ln.router.ns]
        out.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{LINK_C}" stroke-width="1"/>'
        )
    for i, ln in enumerate(links):
        x, y = pos[ln.node.ns]
        out.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{NODE}" stroke="{SURF}" stroke-width="1.5">'
            f"<title>node {i} ({ln.node.ns}) {ln.node.ip}</title></circle>"
        )
    out.append(
        f'<rect x="{cx - 38:.1f}" y="{cy - 15:.1f}" width="76" height="30" rx="4" fill="{WAN_C}" '
        f'stroke="{SURF}" stroke-width="2"><title>{WAN}: the router</title></rect>'
    )
    out.append(f'<text x="{cx:.1f}" y="{cy + 4.5:.1f}" font-size="12" fill="{SURF}" text-anchor="middle">{WAN}</text>')
    return out + [f'<rect x="8" y="8" width="{W - 16}" height="{PANEL_H - 16}" rx="6" fill="none" stroke="{GRID}"/>']


def legend(y: float, width: float) -> list[str]:
    """the legend's two rows from y, and the provenance at the bottom right"""
    link = network.system_link()
    out = [
        f'<circle cx="34" cy="{y}" r="5" fill="{NODE}"/>',
        f'<text x="48" y="{y + 4}" font-size="12" fill="{INK}">node (its own namespace)</text>',
        f'<rect x="250" y="{y - 9}" width="30" height="18" rx="3" fill="{WAN_C}"/>',
        f'<text x="288" y="{y + 4}" font-size="12" fill="{INK}">the router: the network between the nodes</text>',
        f'<line x1="24" y1="{y + 26}" x2="54" y2="{y + 26}" stroke="{LINK_C}" stroke-width="1"/>',
        f'<text x="62" y="{y + 30}" font-size="12" fill="{INK}">a node\'s link, a veth pair: {link.up} up '
        f"(netem at the node: the delay, the jitter, the loss), {link.down} down (netem at the router)</text>",
    ]
    return out + [
        f'<text x="{width - 24}" y="{y + 56}" font-size="10" fill="{INK2}" text-anchor="end">'
        "emulator/cluster/network.py build(), drawn by experiments/figures/diagrams.py</text>"
    ]


def svg_document(width: float, height: float, body: Iterable[str]) -> str:
    return (
        "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
                f'viewBox="0 0 {width} {height}" font-family="{FONT}">',
                f'<rect width="{width}" height="{height}" fill="{SURF}"/>',
                *body,
                "</svg>",
            ]
        )
        + "\n"
    )
