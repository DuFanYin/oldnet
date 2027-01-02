"""The page, served with the runs a directory holds: the playback as a service.

  uv run -m experiments.playback.serve [DIR] [--port 8000] [--bind ADDRESS] [--said request_text.json ...] \\
      [--model weights/<first file>.gguf]

DIR (runs/ unless given) is where runs write. The runs offered are the simulator's --events files (*.events) and the
timelines made before (*.timeline, *.timeline.gz) that lie in it, and the real runs' directories under its runtime/.
The page is at http://localhost:8000/. Each time the page asks which runs there are, DIR is looked through again, so a
run made while the service is up is among the choices when the page is loaded again, and no other command makes the
page.

A run's timeline is made when the run is first found and kept, compressed, under DIR/.playback/; it is made again when
the run's output is newer than it. An output that is no whole run (one that is still being written, say) is said on
stderr and left out until it changes. --said and --model are as experiments.playback.site has them, for the timelines
that are made; to have the kept ones made again, remove DIR/.playback. The page's own files are served as the source
has them (page/).

experiments.playback.site makes the same page as a directory for any file server, where no service can run."""

import argparse
import gzip
import json
import sys
import threading
from collections.abc import Sequence
from functools import partial
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast
from urllib.parse import unquote, urlsplit

from experiments.playback import PAGE
from experiments.playback.site import entry, make_run, name_of

KEPT = ".playback"


def found(directory: Path) -> list[Path]:
    """the outputs of the runs that directory holds, in the order of their names"""
    files = [file for pattern in ("*.events", "*.timeline", "*.timeline.gz") for file in directory.glob(pattern)]
    real = directory / "runtime"
    runs = [run for run in real.iterdir() if run.is_dir() and any(run.glob("node*.log"))] if real.is_dir() else []
    return sorted(files + runs, key=lambda output: (name_of(output), str(output)))


def written(output: Path) -> float:
    """when a run's output was last written: a file's own time, or the latest of a run directory's logs"""
    if output.is_dir():
        return max(log.stat().st_mtime for log in output.glob("*.log"))
    return output.stat().st_mtime


class Runs:
    """The runs of a directory as the page is told of them, and their timelines, which are kept under it."""

    def __init__(self, directory: Path, texts: Sequence[dict[str, Any]], model: str | None) -> None:
        self.directory, self.texts, self.model = directory, texts, model
        self.kept = directory / KEPT
        self.one_at_a_time = threading.Lock()
        # an output: when it was written as it was last looked at, and what runs.json says of it (None: left out)
        self.seen: dict[Path, tuple[float, dict[str, Any] | None]] = {}
        self.named_twice: set[Path] = set()  # the outputs said to have another run's name, each said once

    def listed(self) -> list[dict[str, Any]]:
        """What runs.json says, of the directory as it is now. The timelines that are not there, or are older than
        their runs, are made first. Of several runs of one name, the first is offered."""
        with self.one_at_a_time:
            self.kept.mkdir(exist_ok=True)
            entries: dict[str, dict[str, Any]] = {}
            for output in found(self.directory):
                name, when = name_of(output), written(output)
                if name in entries:
                    if output not in self.named_twice:
                        self.named_twice.add(output)
                        print(f"experiments.playback.serve: {output}: another run is named {name}", file=sys.stderr)
                    continue
                if self.seen.get(output, (None, None))[0] != when:
                    self.seen[output] = (when, self.looked_at(output, name, when))
                said = self.seen[output][1]
                if said is not None:
                    entries[name] = said
            return list(entries.values())

    def looked_at(self, output: Path, name: str, when: float) -> dict[str, Any] | None:
        """What runs.json says of one output, whose timeline is made if the kept one is not of it as it is now. None,
        and why on stderr: it is no whole run."""
        file = self.kept / f"{name}.timeline.gz"
        try:
            if file.is_file() and file.stat().st_mtime >= when:
                with gzip.open(file, "rt") as kept:
                    run = json.loads(kept.readline())
            else:
                print(f"experiments.playback.serve: the timeline of {output}", file=sys.stderr)
                new = file.with_name(file.name + ".new")
                run = make_run(output, new, None, self.texts, self.model)
                new.replace(file)
        except (ValueError, OSError) as e:
            print(f"experiments.playback.serve: {output}: {e}: left out", file=sys.stderr)
            return None
        return entry(f"runs/{file.name}", run)


class Service(ThreadingHTTPServer):
    """The service at an address (port 0: any free one, which server_address then says)."""

    def __init__(self, address: tuple[str, int], runs: Runs) -> None:
        self.runs = runs
        super().__init__(address, partial(Answer, directory=str(PAGE)))


class Answer(SimpleHTTPRequestHandler):
    """runs.json and the timelines are the directory's runs; every other path is a file of the page."""

    def do_GET(self) -> None:  # noqa: N802  (the name http.server calls)
        runs = cast(Service, self.server).runs
        path = unquote(urlsplit(self.path).path)
        if path == "/runs.json":
            self.give(json.dumps({"runs": runs.listed()}).encode(), "application/json")
        elif path.startswith("/runs/"):
            file = runs.kept / path.removeprefix("/runs/")
            if file.parent == runs.kept and file.name.endswith(".timeline.gz") and file.is_file():
                self.give(file.read_bytes(), "application/gzip")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        else:
            super().do_GET()

    def give(self, body: bytes, kind: str) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")  # the runs are asked for anew each time the page is loaded
        self.end_headers()
        self.wfile.write(body)

    def log_request(self, code: int | str = "-", size: int | str = "-") -> None:
        pass  # only what goes wrong is said (log_error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", nargs="?", type=Path, default=Path("runs"), help="where the runs are (runs/)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--bind", default="", help="the address to listen on (every one of the host's)")
    parser.add_argument("--said", nargs="+", type=Path, default=[], help="files of experiments.playback.request_text's")
    parser.add_argument("--model", help="of real runs' directories: the model's GGUF file that holds its metadata")
    args = parser.parse_args()
    if not args.directory.is_dir():
        raise SystemExit(f"experiments.playback.serve: {args.directory} is no directory")
    runs = Runs(args.directory, [json.loads(said.read_text()) for said in args.said], args.model)
    service = Service((args.bind, args.port), runs)
    offered = len(runs.listed())  # their timelines are made before the page is said to be there
    print(
        f"http://localhost:{service.server_address[1]}/: the page and the {offered} runs of {args.directory}",
        flush=True,  # said at once, to a terminal or not: it is what says the service is up
    )
    try:
        service.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
