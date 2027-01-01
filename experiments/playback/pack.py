"""The page and one timeline as a single HTML file: it opens from a disk, with no server and no network.

  uv run -m experiments.playback.pack run.timeline -o run.html

The page's style and scripts (page/) are written into the file in place of their links, and the timeline before
them, as text the page reads at its start (main.js: the element "packed"). Which scripts those are is index.html's
to say."""

import argparse
import re
from pathlib import Path

from experiments import playback
from experiments.playback import PAGE

STYLE = '<link rel="stylesheet" href="page.css">'
SCRIPT = r'<script src="([^"]+)"></script>'


def packed(timeline_text: str) -> str:
    """index.html with page.css, its scripts and the timeline's text in it. ValueError: the text is no timeline, or
    index.html has something else that the file would have to fetch."""
    playback.read(timeline_text.splitlines())  # it is a timeline, or ValueError
    html = (PAGE / "index.html").read_text()
    if fetched := re.search(r"\b(?:src|href)=\S*", re.sub(SCRIPT, "", html).replace(STYLE, "")):
        raise ValueError(f"index.html has {fetched[0]}, which a single file cannot have")
    html = html.replace(STYLE, f"<style>\n{(PAGE / 'page.css').read_text()}</style>")
    html = re.sub(
        SCRIPT,
        lambda link: "<script>\n" + (PAGE / link[1]).read_text().replace("</", "<\\/") + "</script>",
        html,
    )
    # "</" would end the element the text is in; "<\/" is the same string to JSON, and to a script
    data = timeline_text.replace("</", "<\\/")
    return html.replace("<script>", f'<script id="packed" type="text/plain">\n{data}</script>\n<script>', 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("timeline", type=Path)
    parser.add_argument("-o", "--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(packed(args.timeline.read_text()))
    print(f"{args.out}: {args.out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
