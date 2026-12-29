"""The facts the model's sections reckon from, each read where it is kept, none copied here.

  the layout's profile     simulator/profiles/qwen4-20x16.txt: by stage what a step reads and waits at, a stage's
                           output, a shard's load, what a step's ops take, the protocol's work
                           an input (what simulate --profile takes)
  the model's data         simulator/profiles/qwen4-20x16-data.txt: what a node of the layout holds (the planning's);
                           qwen4-40x4-data.txt: ... of the other layout weighed, for its memory alone
  the device, the network  device-info --device duo256m (device/spec.h, device/network.h)
  the plan                 plan (planning/main.cpp): the settings, the datagram's sizes, a node's memory item by item,
                           the steps that fit, the numbers chosen against their conditions; of any number of nodes
  the survival odds        survival-odds (formulas/survival_odds.cpp)

Those are the research's specification, RESEARCH: a model on a layout, a device, a network. The same sections reckon for
another (Spec) inside `with using(spec):`; what is kept from one call to the next is kept by specification (cached).
What was measured of the research's layout alone is said so where it is.

The programs are the build's: build/ at the repository's root, or $OLDNET_BUILD. They run where they were built (the
container).
"""

import contextlib
import functools
import os
import subprocess
from collections.abc import Callable, Collection, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BUILD = Path(os.environ.get("OLDNET_BUILD", ROOT / "build"))
OTHER_DATA = ROOT / "simulator/profiles/qwen4-40x4-data.txt"  # (model-info --model-data, as the layout's)
DEVICE = "duo256m"


@dataclass(frozen=True)
class Spec:
    """What the sections reckon for: a layout's profile and the model's data on it, files; the device and the network,
    as device-info names them, or their facts themselves, (name, value) each, as device() gives them."""

    profile: Path
    data: Path
    device: str | tuple[tuple[str, Any], ...] = DEVICE


RESEARCH = Spec(ROOT / "simulator/profiles/qwen4-20x16.txt", ROOT / "simulator/profiles/qwen4-20x16-data.txt")
_specs = [RESEARCH]  # the last is the one reckoned for


def spec() -> Spec:
    return _specs[-1]


@contextlib.contextmanager
def using(other: Spec) -> Iterator[None]:
    """The sections reckon for another specification inside."""
    _specs.append(other)
    try:
        yield
    finally:
        _specs.pop()


def cached[**P, T](f: Callable[P, T]) -> Callable[P, T]:
    """A function's values kept, those of each specification apart."""
    kept = functools.cache(lambda _, *args, **named: f(*args, **named))
    return functools.wraps(f)(lambda *args, **named: kept(spec(), *args, **named))


def say(key: str, value: object, what: str = "") -> None:
    """One number an entry gives: its key, its value as the write-up cites it, and what it is."""
    print(f"{key} {value}" + (f"  # {what}" if what else ""))


def print_heading(text: str) -> None:
    print(f"# {text}")


SHARDS_PER_NODE = 32  # shards a node stores: the research's choice


@cached
def layout(data: Path | None = None) -> tuple[int, int, int]:
    """The profile's layout as the model's data has it, or the one of the data given: (G, P, S)."""
    d = {}
    for line in (data or spec().data).read_text().splitlines():
        words = line.split()
        if len(words) == 2 and words[0] in ("P", "S"):
            d[words[0]] = int(words[1])
    return d["S"] // d["P"], d["P"], d["S"]


def program(name: str, *args: object, codes: Collection[int] = (0,)) -> str:
    """A built program's output; its exit code one of codes."""
    r = subprocess.run([str(BUILD / name), *map(str, args)], capture_output=True, text=True, cwd=ROOT)
    if r.returncode not in codes:
        raise RuntimeError(f"{name} {' '.join(map(str, args))}: exit {r.returncode}\n{r.stderr}")
    return r.stdout


# ---- the layout's profile


@cached
def profile() -> dict[str, Any]:
    """The profile's items: a number, or a list by stage (comma-separated); 'allreduce' by stage, (own, added) each."""
    p: dict[str, Any] = {"allreduce": {}}
    for line in spec().profile.read_text().splitlines():
        words = line.split("#", 1)[0].split()
        if not words:
            continue
        if words[0] == "allreduce":
            p["allreduce"].setdefault(int(words[1]), []).append((int(words[2]), int(words[3])))
        elif "," in words[1]:
            p[words[0]] = [float(x) for x in words[1].split(",")]
        else:
            p[words[0]] = float(words[1])
    return p


# ---- the device and the network


@cached
def device() -> dict[str, Any]:
    """The compute node's facts as a run's plan has them: core (ns in, ns out, ps an instruction, instructions a
    message), storage_mbs, storage_ms, memory (MiB), link_* (the network's spec)."""
    given = spec().device
    if not isinstance(given, str):
        return dict(given)
    d = {}
    for line in program("device-info", "--device", spec().device).splitlines():
        key, *v = line.split()
        d[key] = [float(x) for x in v] if len(v) > 1 else float(v[0])
    return d


def protocol_core() -> tuple[int, ...]:
    """The device's core, a message taken in charged the protocol's work as the profile counted it (what a simulation of
    the layout charges): in, out, ps, instructions."""
    c = device()["core"]
    return (int(c[0]), int(c[1]), int(c[2]), int(profile()["work_message"]))


def core_ms(instructions: float) -> float:
    """The device's core on that many of the protocol's instructions, ms."""
    return instructions * device()["core"][2] / 1e9


# ---- the plan


class Plan:
    """What plan prints for programs (planning/main.cpp), dicts of numbers by name: settings, format, conditions;
    numbers (its figures: what follows of the numbers chosen, planning::Numbers::figures); stages, one a stage (its
    items in bytes: weights, kv_cache, .. running, loading, peak; and tables, which a storage holds of it)."""

    def __init__(self, text: str) -> None:
        said: dict[str, list[dict[str, float]]] = {}
        for line in text.splitlines():
            name, _, rest = line.partition(": ")
            if name in ("settings", "format", "conditions", "figures", "stage_bytes"):
                words = rest.split()
                said.setdefault(name, []).append({k: float(v) for k, v in zip(words[::2], words[1::2], strict=True)})
        [self.settings], [self.format], [self.conditions] = said["settings"], said["format"], said["conditions"]
        [self.numbers], self.stages = said["figures"], said["stage_bytes"]

    def heaviest(self) -> dict[str, float]:
        return max(self.stages, key=lambda s: s["peak"])


@cached
def plan(
    k: int = 1,
    extra_nodes: int = 0,
    shards_per_node: int = SHARDS_PER_NODE,
    sets: Iterable[str] = (),
    core: Iterable[int] | None = None,
    mem_mb: float | None = None,
    data: Path | None = None,
) -> Plan:
    """The plan of the profile's layout (or of the one whose data is given), k nodes a shard and `extra_nodes` besides,
    each storing `shards_per_node` shards; the settings' defaults but `sets` (NAME=VALUE); the device's core, a message
    charged the protocol's work as the profile counts it (protocol_core), or `core` (in, out, ps, instructions); its
    memory, or mem_mb. The program knows one device and one network: of another specification's it is told the core, the
    memory and the link's rates; what it reckons of the others (a datagram's way, the storage) is the research's."""
    if spec() is not RESEARCH:
        d = device()
        mem_mb = mem_mb or d["memory"]
        sets = (*(f"{way}_mbit={d[f'link_{way}_mbit']:g}" for way in ("up", "down")), *sets)
    args = [data or spec().data, "--replication", k, "--extra-nodes", extra_nodes, "--shards-per-node", shards_per_node]
    for s in sets:
        args += ["--set", s]
    args += ["--core", ",".join(map(str, core or protocol_core()))]
    if mem_mb is not None:
        args += ["--mem-mb", mem_mb]
    return Plan(program("plan", *args, codes=(0, 1)))


# ---- the survival odds


def odds_of_each(N: int, C: int, killed: Iterable[int]) -> dict[int, float]:
    """{K: the probability that the requests finish with K of N nodes killed at once, each storing C shards}, for each K
    of `killed`."""
    lines = [line.split() for line in program("survival-odds", "--odds", N, C, *killed).splitlines()]
    return {int(K): float(p) for K, p in lines}


def odds(N: int, C: int, K: int) -> float:
    """The same for one K."""
    return odds_of_each(N, C, [K])[K]


def max_killed(N: int, C: int, p: float) -> int:
    """The most of N nodes that may be killed for the requests to finish with probability p."""
    out = program("survival-odds", "--most", N, C, p)
    return int(out.split()[-1])
