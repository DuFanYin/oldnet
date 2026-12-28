"""The figures' one style: the palette, matplotlib's settings, and the parts every figure uses (a footer that names
the data, labels at line ends, a log2 axis, plain SVG drawings)."""
from xml.sax.saxutils import escape

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from common import ROOT

plt.switch_backend("svg")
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


def footer(fig, text):
    """Where the data came from, small at the bottom right."""
    fig.text(0.995, -0.01, text, ha="right", va="top", fontsize=7.5, color=INK2)


def save(fig, name):
    """a matplotlib figure, to OUT/<name>.svg"""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", pad_inches=0.15, metadata={"Date": None})
    plt.close(fig)
    print(f"wrote {OUT / name}.svg")


def write_svg(name, text):
    """a drawing in plain SVG, to OUT/<name>.svg"""
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.svg").write_text(text)
    print(f"wrote {OUT / name}.svg")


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


class SvgFigure:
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
        write_svg(name, head + "\n".join(self.items) + "</svg>\n")
