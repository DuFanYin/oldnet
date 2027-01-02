"""A run played back. Its timeline is what happened in it, an event a line (timeline.md).

  timeline      writes the timeline of a run's own output (experiments.record reads it): the events its processes
                wrote, in the order of their times
  request_text  writes a request's prompt and answer as text, for a timeline
  pack          writes the page that plays timelines (page/) with one of them, as one HTML file
  serve         serves the page with the runs a directory holds, and those that come to it while it is up
  site          writes the page with the runs it offers, of their own outputs, as a directory for a file server

Here: a timeline as a file, and where the page is."""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TextIO

from common import line

PAGE = Path(__file__).resolve().parent / "page"
VERSION = line.VERSION  # a timeline's events are the processes' own, and so is their version


def write(run: dict[str, Any], events: Iterable[dict[str, Any]], out: TextIO) -> None:
    """The timeline of run (its first line) and events, in the order given, to the text file out."""
    out.write(json.dumps({"timeline": VERSION, **run}, separators=(",", ":")) + "\n")
    for event in events:
        out.write(json.dumps(event, separators=(",", ":")) + "\n")


def read(lines: Iterable[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(run, events) of a timeline's lines; ValueError when it is not one of this version."""
    lines = [text for text in lines if text.strip()]
    if not lines:
        raise ValueError("an empty timeline")
    run = json.loads(lines[0])
    if run.get("timeline") != VERSION:
        raise ValueError(f"not a timeline of version {VERSION}: {lines[0][:80]}")
    return run, [json.loads(text) for text in lines[1:]]
