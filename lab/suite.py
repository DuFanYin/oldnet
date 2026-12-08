"""The regression runs (docs/lab.md, Regression): every scenario of configs/scenarios/<group>/ through
lab.run --scenario, one line of results each, the exit code 0 only if every run passes.

  docker exec swarm uv run -m lab.suite                    # basics, faults, chaos (node processes)
  docker exec swarm uv run -m lab.suite faults kill-copy   # groups and scenarios by name
  docker exec -u root swarm uv run -m lab.suite net        # emulated nodes, network faults

A scenario says what it needs ([run]), what goes wrong, and what it checks (description). The groups
are the directories: basics (no faults), faults (one at a time, on node processes), chaos (faults at
random for a minute), net (32 emulated nodes on CCD 0 and 1: root, nothing up before, and a
deliberate choice on a shared host). Each run's output stays in runs/engine/<run>/.
"""
import argparse
import os
import re
import subprocess
import sys
import time

from lab import scenario
from sim import ROOT

SCENARIOS = ROOT / "configs" / "scenarios"
DEFAULT = ("basics", "faults", "chaos")
TIMEOUT = {"basics": 300, "faults": 300, "chaos": 600, "net": 900}    # s per run

LONGEST = re.compile(r"between tokens: median [\d.]+ ms, longest ([\d.]+) ms")
DECODE = re.compile(r"client: .*then ([\d.]+) ms per token")
RECOVERIES = re.compile(r"recoveries: (.*)")
OUTPUT = re.compile(r"output in (\S+)")


def groups():
    """{group: [scenario files]}, the directories of configs/scenarios/ in order"""
    return {d.name: sorted(d.glob("*.toml")) for d in sorted(SCENARIOS.iterdir()) if d.is_dir()}


def chosen(names):
    """[(group, file)] in order: whole groups, or scenarios by name"""
    gs, out = groups(), []
    for x in names or DEFAULT:
        if x in gs:
            out += [(x, f) for f in gs[x]]
            continue
        hit = [(g, f) for g, fs in gs.items() for f in fs if f.stem == x]
        if not hit:
            sys.exit(f"lab.suite: no group or scenario {x} (groups: {' '.join(gs)})")
        out += hit
    return out


def summary(text):
    """what a run's output says, in a few words: the longest pause or the time per token, what the
    nodes did about the faults"""
    words = []
    if m := LONGEST.search(text):
        words.append(f"longest pause {float(m[1]) / 1000:.2f} s")
    elif m := DECODE.search(text):
        words.append(f"{m[1]} ms/token (wall)")
    if m := RECOVERIES.search(text):
        did = [kv for kv in m[1].split(", ") if not kv.endswith(" 0")]
        words.append(", ".join(did) if did else "no recoveries")
    return "; ".join(words)


def main():
    ap = argparse.ArgumentParser(prog="lab.suite", description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", help=f"groups (default {' '.join(DEFAULT)}) or scenarios by name")
    a = ap.parse_args()
    todo = chosen(a.runs)
    if any("nodes" in scenario.load(f).run for _, f in todo) and os.geteuid() != 0:
        sys.exit("lab.suite: emulated nodes need root (docker exec -u root swarm ...)")
    results = []
    for g, f in todo:
        t0 = time.monotonic()
        limit = TIMEOUT.get(g, 900)
        try:
            p = subprocess.run([sys.executable, "-m", "lab.run", "--scenario", str(f)], capture_output=True, text=True,
                               timeout=limit)
            ok, text = p.returncode == 0, p.stdout + p.stderr
        except subprocess.TimeoutExpired as e:
            ok, text = False, (e.stdout or b"").decode() + f"\ntimed out after {limit} s"
        out = OUTPUT.search(text)
        print(f"{g:7} {f.stem:12} {'PASS' if ok else 'FAIL'} {time.monotonic() - t0:5.0f} s  {summary(text)}"
              + (f"  ({out[1]})" if out else ""), flush=True)
        if not ok:
            print("        " + "\n        ".join(text.strip().splitlines()[-12:]), flush=True)
        results.append(ok)
    print(f"{sum(results)} of {len(results)} runs passed")
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
