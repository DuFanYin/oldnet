"""The page with the timelines it offers, as a directory any file server serves (python -m http.server).

  uv run -m experiments.playback.site OUT a.timeline b.timeline ...

OUT gets the page's files (page/), the timelines under runs/, and runs.json: what each timeline is of (its first
line), which the page's choices are made of."""

import argparse
import json
import shutil
from pathlib import Path

from experiments import playback
from experiments.playback import PAGE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("timelines", nargs="+", type=Path)
    args = parser.parse_args()
    runs = args.out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for f in PAGE.iterdir():
        shutil.copy(f, args.out / f.name)
    listed = []
    for f in args.timelines:
        with open(f) as lines:
            run, _ = playback.read(lines)
        shutil.copy(f, runs / f.name)
        listed.append({"file": f"runs/{f.name}", **run})
    with open(args.out / "runs.json", "w") as out:
        # a request's text stays in its timeline: the choices need how long its prompt is
        for run in listed:
            if "prompt" in run:
                run["prompt"] = {"tokens": run["prompt"]["tokens"]}
        json.dump({"runs": listed}, out, indent=1)
    print(f"{args.out}: the page and {len(listed)} timelines")


if __name__ == "__main__":
    main()
