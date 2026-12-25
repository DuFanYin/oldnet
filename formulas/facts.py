"""The facts the model's sections reckon from, each read where it is kept, none copied here.

  the layout's profile     simulator/profiles/qwen4-20x16.txt: by stage what a step reads and waits at, what a stage
                           hands on, a checkpoint's bytes, a shard's load, what a step's ops take, the protocol's work
                           an input (what simulate --profile takes)
  the model's data         simulator/profiles/qwen4-20x16-data.txt: what a node of the layout holds (the planning's)
  the device, the network  model-info --device duo256m (device/spec.h, device/network.h)
  the plan                 plan (planning/main.cpp): the settings, the datagram's sizes, a node's memory item by item,
                           the steps that fit, the numbers chosen against their conditions; of any number of nodes
  the survival odds        survival-odds (experiments/predict/survival_odds.cpp)

The programs are the build's: build/ at the repository's root, or $OLDNET_BUILD. They run where they were built (the
container).
"""

import functools
import math
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("OLDNET_BUILD", ROOT / "build"))
PROFILE = ROOT / "simulator/profiles/qwen4-20x16.txt"
DATA = ROOT / "simulator/profiles/qwen4-20x16-data.txt"
DEVICE = "duo256m"


def say(key, value, what=""):
    """One number an entry gives: its key, its value as the write-up cites it, and what it is."""
    print(f"{key} {value}" + (f"  # {what}" if what else ""))


def head(text):
    print(f"# {text}")


STORE = 5  # shards a node stores: the research's choice


@functools.cache
def layout():
    """The profile's layout as the model's data has it: (G, P, S)."""
    d = {}
    for line in DATA.read_text().splitlines():
        words = line.split()
        if len(words) == 2 and words[0] in ("P", "S"):
            d[words[0]] = int(words[1])
    return d["S"] // d["P"], d["P"], d["S"]


def program(name, *args, codes=(0,)):
    """A built program's output; its exit code one of codes."""
    r = subprocess.run([str(BUILD / name), *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode not in codes:
        raise RuntimeError(f"{name} {' '.join(map(str, args))}: exit {r.returncode}\n{r.stderr}")
    return r.stdout


# ---- the layout's profile


@functools.cache
def profile():
    """The profile's items: a number, or a list by stage (comma-separated); 'allreduce' by stage, (own, added) each."""
    p = {"allreduce": {}}
    for line in PROFILE.read_text().splitlines():
        line = line.split("#", 1)[0].split()
        if not line:
            continue
        if line[0] == "allreduce":
            p["allreduce"].setdefault(int(line[1]), []).append((int(line[2]), int(line[3])))
        elif "," in line[1]:
            p[line[0]] = [float(x) for x in line[1].split(",")]
        else:
            p[line[0]] = float(line[1])
    return p


# ---- the device and the network


@functools.cache
def device():
    """The compute node's facts as a run's plan has them: core (ns in, ns out, ps an instruction, instructions a
    message), storage_mbs, storage_ms, memory (MiB), link_* (the network's spec)."""
    d = {}
    for line in program("model-info", "--device", DEVICE).splitlines():
        key, *v = line.split()
        d[key] = [float(x) for x in v] if len(v) > 1 else float(v[0])
    return d


def protocol_core():
    """The device's core, a message taken in charged the protocol's work as the profile counted it (what a simulation of
    the layout charges): in, out, ps, instructions."""
    c = device()["core"]
    return (int(c[0]), int(c[1]), int(c[2]), int(profile()["work_message"]))


def core_ms(instructions):
    """The device's core on that many of the protocol's instructions, ms."""
    return instructions * device()["core"][2] / 1e9


# ---- the plan


class Plan:
    """What plan prints, parsed: settings, format, conditions (dicts of numbers); stages (a stage's items, MiB, each by
    the name the header gives its column: weights, kv_cache, ... running, loading, peak; the parts in brackets aside);
    in_flight, kept (the steps that fit); numbers (the lines' numbers by what they are)."""

    def __init__(self, text):
        self.text = text
        self.stages = []
        self.numbers = {}
        names = None
        for line in text.splitlines():
            words = line.split()
            if line.startswith("# stage "):
                names = [w.split("(")[0] for w in line[2:].split(";")[0].split() if not w.startswith(("(", "+"))]
            elif words[0] in ("settings:", "format:", "conditions:"):
                setattr(self, words[0][:-1], {k: float(v) for k, v in zip(words[1::2], words[2::2], strict=True)})
            elif words[0] == "stage":
                v = [w for w in words if not (w.startswith("(") or w.endswith(")"))]
                s = dict(zip(names, v[1:], strict=False))
                self.stages.append({k: float(x) for k, x in s.items() if k not in ("stage", "layers")})
            elif words[0] == "in" and words[1] == "flight:":
                self.in_flight = int(words[3].rstrip(":"))
            elif words[0] == "kept:":
                self.kept = int(words[2].rstrip(":"))
            elif words[0] == "numbers:":
                self.numbers.update(self._numbers(line))

    @staticmethod
    def _numbers(line):
        n = {}
        f = lambda pattern: [float(x) for x in re.search(pattern, line).groups()]  # noqa: E731
        if "failure_timeout_ms" in line:
            n["F_ms"], n["F_least_ms"], n["F_most_ms"], n["A_ms"] = f(
                r"failure_timeout_ms (\d+), of (\d+) to (\d+) "
                r"\(an answer has come by (\d+) ms"
            )
            n["asks_least"] = f(r"(\d+) asks unanswered")[0]
        elif "a cut of" in line:
            n["outage_s"], n["pause_s"], n["absent_odds"], n["polls_pct"] = f(
                r"a cut of ([\d.]+) s and a pause of ([\d.]+) s .* with ([\d.e+-]+) an ask .* take ([\d.]+)% of"
            )
        elif "poll_ms" in line:
            n["T_ms"], n["T_least_ms"], n["T_most_ms"], n["low_watermark_s"] = f(
                r"poll_ms (\d+), of (\d+) to (\d+); the low watermark ([\d.]+) s"
            )
        elif "steps_in_flight" in line:
            n["J"], n["J_fill"], n["K"], n["K_least"] = f(
                r"steps_in_flight (\d+), (\d+) fill .* retention_steps (\d+), "
                r"of (\d+) to"
            )
            m = re.search(r"of \d+ to (\d+|any)$", line).group(1)
            n["K_most"] = math.inf if m == "any" else float(m)
        elif "checkpoint_every" in line:
            n["E"], n["E_least"], n["E_most"], n["give_s"], n["complete_s"], n["recompute_step_s"] = f(
                r"checkpoint_every (\d+), of (\d+) to (\d+) \(its copies take a giver's link up ([\d.]+) s, it is "
                r"completed within ([\d.]+) s; a step computed again takes ([\d.]+) s"
            )
        elif "a shard lost is found" in line:
            n["find_s"], n["pause_least_s"], n["pull_more_s"] = f(
                r"found in ([\d.]+) s .* pauses ([\d.]+) to .* token, "
                r"([\d.]+) s more"
            )
        elif "a parity for every" in line:
            n["parity_run"], n["parity_from"] = f(
                r"every (\d+) pieces at most, none worth it for a run of fewer than "
                r"([\d.]+)"
            )
        return n

    def heaviest(self):
        return max(self.stages, key=lambda s: s["peak"])


@functools.cache
def plan(k=1, spares=1, store=STORE, sets=(), core=None, mem_mb=None):
    """The plan of the profile's layout, k nodes a shard and `spares` besides, each storing `store` shards; the
    settings' defaults but `sets` (NAME=VALUE); the device's core, or `core` (in, out, ps, instructions); its memory,
    or mem_mb."""
    args = [DATA, "--replication", k, "--spares", spares, "--store", store]
    for s in sets:
        args += ["--set", s]
    if core:
        args += ["--core", ",".join(map(str, core))]
    if mem_mb is not None:
        args += ["--mem-mb", mem_mb]
    return Plan(program("plan", *args, codes=(0, 1)))


# ---- the survival odds


def odds(N, C, K):
    """The probability that the requests finish with K of N nodes killed at once, each storing C shards."""
    out = program("survival-odds", "--odds", N, C, K)
    return float(out.split()[-1])


def most(N, C, p):
    """The most of N nodes that may be killed for the requests to finish with probability p."""
    out = program("survival-odds", "--most", N, C, p)
    return int(re.findall(r"(\d+)", out.strip().splitlines()[-1])[-1])
