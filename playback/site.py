"""The page with the timelines it offers, as a directory any file server serves (python -m http.server).

  uv run -m playback.site OUT a.timeline b.timeline ...  [--made-up [--said a.json[:tokens] ...]]

OUT gets the page's files (page/), the timelines under runs/, and runs.json: what each timeline is of (its first
line), which the page's choices are made of. --made-up adds a made-up timeline (made_up.py) for each layout,
share destroyed, number of blows and request (tokens in and out) of CHOICES in which the request could go on; with
--said the requests are those (said.py's), with their text, each with its whole answer or its first tokens."""
import argparse
import json
import shutil
from pathlib import Path

import playback
from playback import made_up

PAGE = Path(__file__).resolve().parent / "page"
CHOICES = {"replication": (1, 2, 3, 4, 5), "destroyed": (25, 50, 75, made_up.MAX), "blows": (1, 3),
           "request": ((18, 7), (18, 20), (18, 64), (1879, 64))}        # the page starts with the first request


def said(name):
    """A request's text from said.py's file; name:n, with the first n tokens of its answer."""
    path, _, tokens = name.partition(":")
    text = json.loads(Path(path).read_text())
    return {**text, "answer": text["answer"][:int(tokens) if tokens else None]}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("out", type=Path)
    p.add_argument("timelines", nargs="*", type=Path)
    p.add_argument("--made-up", action="store_true")
    p.add_argument("--said", nargs="*", default=[],
                   help="requests' texts for the made-up timelines, in place of the requests of CHOICES")
    a = p.parse_args()
    runs = a.out / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    for f in PAGE.iterdir():
        shutil.copy(f, a.out / f.name)
    listed = []
    for f in a.timelines:
        with open(f) as lines:
            run, _ = playback.read(lines)
        shutil.copy(f, runs / f.name)
        listed.append({"file": f"runs/{f.name}", **run})
    if a.made_up:
        requests = [{"said": said(f)} for f in a.said] or [{"prompt": i, "tokens": o} for i, o in CHOICES["request"]]
        for k in CHOICES["replication"]:
            for d in CHOICES["destroyed"]:
                for b in CHOICES["blows"]:
                    for request in requests:
                        made = made_up.timeline(replication=k, destroyed=d, blows=b, **request)
                        if made is None:
                            continue
                        run = made[0]
                        left = run["nodes"] - sum(e["e"] == "off" for e in made[1])
                        if d != made_up.MAX and left <= run["stages"] * run["shards_per_stage"]:
                            continue            # as many as max: that one is it
                        if left == run["nodes"] and b > 1:
                            continue            # none can be destroyed: one scene of it is enough
                        name = f"made-up-{run['nodes']}-{d}-{b}-{run['prompt']['tokens']}-{run['tokens']}.timeline"
                        with open(runs / name, "w") as out:
                            playback.write(*made, out)
                        listed.append({"file": f"runs/{name}", "timeline": playback.VERSION, **run})
    with open(a.out / "runs.json", "w") as out:
        # a request's text stays in its timeline: the choices need how long its prompt is
        for run in listed:
            if "prompt" in run:
                run["prompt"] = {"tokens": run["prompt"]["tokens"]}
        json.dump({"runs": listed}, out, indent=1)
    print(f"{a.out}: the page and {len(listed)} timelines")


if __name__ == "__main__":
    main()
