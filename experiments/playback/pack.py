"""The page and one timeline as a single HTML file: it opens from a disk, with no server and no network.

  uv run -m experiments.playback.pack run.timeline -o run.html

The page's style and scripts (page/) are written into the file in place of their links, and the timeline before
them, as text the page reads at its start (main.js: the element "packed")."""
import argparse
import re
from pathlib import Path

from experiments import playback

PAGE = Path(__file__).resolve().parent / "page"


def packed(timeline_text):
    """index.html with page.css, its scripts and the timeline's text in it."""
    playback.read(timeline_text.splitlines())           # it is a timeline, or ValueError
    html = (PAGE / "index.html").read_text()
    style = (PAGE / "page.css").read_text()
    html = html.replace('<link rel="stylesheet" href="page.css">', f"<style>\n{style}</style>")
    # "</" would end the element the text is in; "<\/" is the same string to JSON, and to a script
    data = timeline_text.replace("</", "<\\/")
    html = html.replace('<script src="timeline.js">', f'<script id="packed" type="text/plain">\n{data}</script>\n'
                        '<script src="timeline.js">', 1)
    return re.sub(r'<script src="([a-z]+\.js)"></script>',
                  lambda m: "<script>\n" + (PAGE / m[1]).read_text().replace("</", "<\\/") + "</script>", html)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("timeline", type=Path)
    p.add_argument("-o", "--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(packed(a.timeline.read_text()))
    print(f"{a.out}: {a.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
