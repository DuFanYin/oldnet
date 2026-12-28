"""The facts the model's sections reckon from, each read where it is kept, none copied here.

  the layout's profile     simulator/profiles/qwen4-20x16.txt: by stage what a step reads and waits at, a stage's
                           output, a shard's load, what a step's ops take, the protocol's work
                           an input (what simulate --profile takes)
  the model's data         simulator/profiles/qwen4-20x16-data.txt: what a node of the layout holds (the planning's);
                           qwen4-40x4-data.txt: ... of the other layout weighed, for its memory alone
  the device, the network  model-info --device duo256m (device/spec.h, device/network.h)
  the plan                 plan (planning/main.cpp): the settings, the datagram's sizes, a node's memory item by item,
                           the steps that fit, the numbers chosen against their conditions; of any number of nodes
  the survival odds        survival-odds (formulas/survival_odds.cpp)

The programs are the build's: build/ at the repository's root, or $OLDNET_BUILD. They run where they were built (the
container).
"""

import functools
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("OLDNET_BUILD", ROOT / "build"))
PROFILE = ROOT / "simulator/profiles/qwen4-20x16.txt"
DATA = ROOT / "simulator/profiles/qwen4-20x16-data.txt"
OTHER_DATA = ROOT / "simulator/profiles/qwen4-40x4-data.txt"  # (model-info --model-data, as the layout's)
DEVICE = "duo256m"


def say(key, value, what=""):
    """One number an entry gives: its key, its value as the write-up cites it, and what it is."""
    print(f"{key} {value}" + (f"  # {what}" if what else ""))


def print_heading(text):
    print(f"# {text}")


SHARDS_PER_NODE = 8  # shards a node stores: the research's choice


@functools.cache
def layout(data=DATA):
    """The profile's layout as the model's data has it, or the one of the data given: (G, P, S)."""
    d = {}
    for line in data.read_text().splitlines():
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
    tables_gib (by stage, the tables a storage holds of it); numbers (what follows of the numbers chosen, by name:
    planning::Numbers::figures)."""

    def __init__(self, text):
        self.text = text
        self.stages = []
        self.tables_gib = []
        self.numbers = {}
        names = None
        for line in text.splitlines():
            words = line.split()
            if line.startswith("# stage "):
                names = [w.split("(")[0] for w in line[2:].split(";")[0].split() if not w.startswith(("(", "+"))]
            elif words[0] in ("settings:", "format:", "conditions:", "figures:"):
                read = {k: float(v) for k, v in zip(words[1::2], words[2::2], strict=True)}
                setattr(self, "numbers" if words[0] == "figures:" else words[0][:-1], read)
            elif words[0] == "stage":
                self.tables_gib.append(float(words[-1]))
                v = [w for w in words if not (w.startswith("(") or w.endswith(")"))]
                s = dict(zip(names, v[1:], strict=False))
                self.stages.append({k: float(x) for k, x in s.items() if k not in ("stage", "layers")})

    def heaviest(self):
        return max(self.stages, key=lambda s: s["peak"])


@functools.cache
def plan(k=1, extra_nodes=0, shards_per_node=SHARDS_PER_NODE, sets=(), core=None, mem_mb=None, data=DATA):
    """The plan of the profile's layout (or of the one whose data is given), k nodes a shard and `extra_nodes` besides,
    each storing `shards_per_node` shards; the settings' defaults but `sets` (NAME=VALUE); the device's core, a message
    charged the protocol's work as the profile counts it (protocol_core), or `core` (in, out, ps, instructions); its
    memory, or mem_mb."""
    args = [data, "--replication", k, "--extra-nodes", extra_nodes, "--shards-per-node", shards_per_node]
    for s in sets:
        args += ["--set", s]
    args += ["--core", ",".join(map(str, core or protocol_core()))]
    if mem_mb is not None:
        args += ["--mem-mb", mem_mb]
    return Plan(program("plan", *args, codes=(0, 1)))


# ---- the survival odds


def odds(N, C, K):
    """The probability that the requests finish with K of N nodes killed at once, each storing C shards."""
    out = program("survival-odds", "--odds", N, C, K)
    return float(out.split()[-1])


def max_killed(N, C, p):
    """The most of N nodes that may be killed for the requests to finish with probability p."""
    out = program("survival-odds", "--most", N, C, p)
    return int(out.split()[-1])
