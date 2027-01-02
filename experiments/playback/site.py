"""The page with the runs it offers, as a directory any file server serves (python -m http.server).

  uv run -m experiments.playback.site OUT a.events b.events runs/runtime/<run> c.timeline ... \\
      [--version COMMIT] [--said request_text.json ...] [--model weights/<first file>.gguf]

A run is given as its own output, of which its timeline is made here: the simulator's --events file, or a real run's
directory. Or it is given as a timeline made before (a name that ends in .timeline, or in .timeline.gz as a page's
directory has it), which is taken as it is. --version,
--said and --model are as experiments.playback.timeline has them, for all the runs whose timelines are made here: a run
gets the text of --said whose prompt is as long as its own, and with --model a real run's directory its own.

OUT gets the page's files (page/), the timelines under runs/, and runs.json: what each timeline is of (its first line),
which the page's choices are made of. A timeline there is compressed (gzip), as any file server gives it and the page
reads it: its events are alike, and it is many times smaller to fetch. OUT is replaced whole, in one move once all of
it is made, so a page that is being
served goes from the runs it had to these; an OUT that is there and is no such directory is left alone."""

import argparse
import gzip
import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from experiments import playback, record
from experiments.playback import PAGE
from experiments.playback.timeline import said_in, said_of, timeline_of


def make_run(output: Path, out: Path, version: str | None, texts: Sequence[dict[str, Any]], model: str | None) -> Any:
    """Writes the timeline of one run's output to the file out, compressed. Returns its first line."""
    if made_before(output):
        with (gzip.open if output.suffix == ".gz" else open)(output, "rt") as lines:
            run, events = playback.read(lines)
        with gzip.open(out, "wt") as to:
            playback.write(run, events, to)
        return run
    run, events = timeline_of(record.read(output).lines)
    if version:
        run["version"] = version
    said = said_in(output, model) if model and output.is_dir() else said_of(run, texts)
    run["prompt"] = said or run["prompt"]
    with gzip.open(out, "wt") as to:
        playback.write(run, events, to)
    return run


def entry(file: str, run: dict[str, Any]) -> dict[str, Any]:
    """What runs.json says of the run whose timeline is file: its first line, with how long the prompt is and not its
    text, which stays in the timeline (the choices need only its length)."""
    return {"file": file, **run, "prompt": {"tokens": run["prompt"]["tokens"]}}


def made_before(output: Path) -> bool:
    """output is a timeline, as it is or compressed, and not a run's own output"""
    return output.name.endswith((".timeline", ".timeline.gz"))


def name_of(output: Path) -> str:
    """the name a run's timeline has in the page's directory: its output's, without what says the kind of file it is"""
    name = output.resolve().name
    return name.removesuffix(".gz").removesuffix(".timeline") if made_before(output) else output.resolve().stem


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("outputs", nargs="+", type=Path, help="runs' outputs, or timelines")
    parser.add_argument("--version", help="the code's commit")
    parser.add_argument("--said", nargs="+", type=Path, default=[], help="files of experiments.playback.request_text's")
    parser.add_argument("--model", help="of real runs' directories: the model's GGUF file that holds its metadata")
    args = parser.parse_args()
    out: Path = args.out.resolve()
    if out.exists() and not (out / "runs.json").is_file():
        raise SystemExit(f"experiments.playback.site: {out} is there and has no runs.json: not a page's directory")
    names = [name_of(output) for output in args.outputs]
    if twice := sorted({name for name in names if names.count(name) > 1}):
        raise SystemExit(f"experiments.playback.site: several runs of one name: {', '.join(twice)}")
    texts = [json.loads(said.read_text()) for said in args.said]
    new, old = (out.with_name(out.name + suffix) for suffix in (".new", ".old"))
    shutil.rmtree(new, ignore_errors=True)
    shutil.copytree(PAGE, new)
    (new / "runs").mkdir()
    listed = []
    for name, output in zip(names, args.outputs, strict=True):
        file = f"runs/{name}.timeline.gz"
        try:
            run = make_run(output, new / file, args.version, texts, args.model)
        except ValueError as e:
            raise SystemExit(f"experiments.playback.site: {output}: {e}") from e
        listed.append(entry(file, run))
    with open(new / "runs.json", "w") as to:
        json.dump({"runs": listed}, to, indent=1)
    if out.exists():
        out.rename(old)
    new.rename(out)
    shutil.rmtree(old, ignore_errors=True)
    print(f"{out}: the page and {len(listed)} runs")


if __name__ == "__main__":
    main()
