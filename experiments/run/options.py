"""What a run is asked to be: its options, read of a command line and checked against each other. Nothing of the host is
looked at here (host.py), and what the run works out of them (its CPUs, its budget, a node's storage) are other
values."""

import argparse
from dataclasses import dataclass
from pathlib import Path

import experiments.run as package
from emulator.cluster.network import BURST
from experiments import BUILD, MODEL, MODEL_FILE, MODELS_RAM
from experiments.run import MAX_EMULATED, MAX_NODES, PROG, faults, kinds
from experiments.run.device import device_of, message_instructions
from experiments.run.faults import Cut, Event


def refusal(why: str) -> SystemExit:
    return SystemExit(f"{PROG}: {why}")


@dataclass(frozen=True)
class LinkOptions:
    """A node's link; on the host only the rates count, which the runtime paces to"""

    up_mbit: float
    down_mbit: float
    delay_ms: float
    jitter_ms: float
    loss: str
    burst: float


@dataclass(frozen=True)
class Options:
    """P: the shards of a stage; N: the nodes. prompts: as they were said, a request each. start: by request (from 0)
    when it starts, the others at once. device: the emulated device's lines, or the host's (device.py). cpus None: to be
    chosen. node_mem None: the device's, or none on the host; node_mem_fits: the least the plan fits, to be found.
    node_storage None: by the requests' tokens. node_holds None: by the plan. graph_cap: MiB, or "none\""""

    stages: int
    P: int
    N: int
    shards_per_node: int
    division: str | None
    chunk_len: int
    prompts: tuple[str, ...]
    n_gen: int
    threads: int
    settings: tuple[str, ...]
    faults: tuple[Event, ...]
    cuts: tuple[Cut, ...]
    stops: bool
    start: dict[int, float]
    timeout: float
    dilation: float
    emulate: str
    kinds: tuple[kinds.Kind, ...]
    device: dict[str, str]
    cpus: str | None
    storage_mbs: float
    storage_ms: float
    node_storage: float | None
    node_holds: float | None
    node_mem: float | None
    node_mem_fits: bool
    graph_cap: str
    link: LinkOptions
    core: bool
    bin: Path
    model: Path
    name: str

    @property
    def S(self) -> int:
        return self.stages * self.P


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog=PROG, description=(package.__doc__ or "").split("\n")[0])
    ap.add_argument(
        "--stages",
        "-G",
        type=int,
        default=None,
        help="how many (to be said: with --shards-per-stage, of two shards at the least)",
    )
    ap.add_argument("--shards-per-stage", dest="P", type=int, default=1, help="shards a stage (default 1)")
    ap.add_argument("--replication", type=int, default=1, help="nodes of each shard (N = replication * G * P)")
    ap.add_argument("--nodes", type=int, default=0, help="N, instead of --replication (at least G * P)")
    ap.add_argument("--shards-per-node", type=int, default=1, help="shards a node stores at first")
    ap.add_argument(
        "--division",
        default=None,
        metavar="F1,..",
        help="the layers divided so: stages 1 to G - 1's first layers (default: the budget's division)",
    )
    ap.add_argument("--chunk-len", type=int, default=8, help="a prompt's chunks, tokens at most")
    ap.add_argument("--prompt", action="append", default=[], help="a request's prompt (repeat)")
    ap.add_argument("--n-gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1, help="compute threads a node")
    ap.add_argument("--set", action="append", default=[], help="a protocol setting: name=value (repeat)")
    ap.add_argument(
        "--fault",
        action="append",
        default=[],
        help="kill:I@T, restart:I@T[-U], wipe:I@T[-U] (started "
        "again, its storage emptied), stop:I@T-U; emulated: cut:A[|B]@T[-U], oneway:A|B@T[-U] (I: a node "
        "or a set, 0-3,7; A, B: requesters too, r or r0; experiments/run/faults.py)",
    )
    ap.add_argument(
        "--stops",
        action="store_true",
        help="the faults leave a shard no node can serve: every "
        "request must end at --timeout with the reference's first tokens",
    )
    ap.add_argument(
        "--start",
        action="append",
        default=[],
        metavar="K@T",
        help="request K (from 1) starts at T s, the others at 0 (repeat)",
    )
    ap.add_argument(
        "--storage-mbs",
        type=float,
        default=None,
        help="a node's storage, MB/s (default: the emulated device's, duo256m 20; else 0, none)",
    )
    ap.add_argument(
        "--storage-ms",
        type=float,
        default=None,
        help="a node's storage's latency: each read or write "
        "waits this long besides its bytes (default: the emulated device's, duo256m 0.5; else 0)",
    )
    ap.add_argument("--timeout", type=float, default=600, help="seconds the requesters have")
    ap.add_argument(
        "--dilation",
        type=float,
        default=1,
        metavar="D",
        help="emulated: the run D times slower than "
        "its devices: every node and requester keeps the device's clock, the links are D times slower, and "
        "every time given (--timeout, --fault, --start) and reported is the device's",
    )
    ap.add_argument(
        "--emulate",
        default="",
        metavar="DEVICE",
        help="every process on the emulator as DEVICE (device/spec.h: duo256m; host: the network only)",
    )
    ap.add_argument(
        "--kind",
        action="append",
        default=[],
        metavar="NAME:NODES:WHAT=X,..",
        help="emulated: these nodes (0-3,7) are another kind of device, named so: DEVICE but for what is "
        "said (repeat, a kind each): slow, how many times slower its CPU, memory and core are; "
        "mem-gbs, mem-mb, storage-mbs, storage-ms, storage-gb",
    )
    ap.add_argument(
        "--cpus",
        default=None,
        help="emulated: the hardware threads the processes share (default: one "
        "thread of each core of CCD 0-2 but the first)",
    )
    ap.add_argument(
        "--up-mbit",
        type=float,
        default=None,
        metavar="R",
        help="a node's link up, Mbit/s (default the network's, device/network.h: 20); on the host the "
        "runtime paces to it",
    )
    ap.add_argument(
        "--down-mbit",
        type=float,
        default=None,
        metavar="R",
        help="a node's link down, Mbit/s (default the network's, 100)",
    )
    ap.add_argument(
        "--delay-ms",
        type=float,
        default=None,
        metavar="MS",
        help="emulated: the network's delay one way between any two nodes (default the network's, 20)",
    )
    ap.add_argument(
        "--jitter-ms",
        type=float,
        default=None,
        metavar="MS",
        help="emulated: a packet's delay this much longer on average, from 0 to twice it (default the network's, 2)",
    )
    ap.add_argument(
        "--graph-cap",
        default=None,
        metavar="MIB",
        help="the most a node keeps of its steps' graphs, "
        "MiB or none (default: the emulated device's, duo256m 16; none on the host)",
    )
    ap.add_argument(
        "--node-mem",
        default=None,
        metavar="MIB",
        help="a node's memory, for its budget (emulated, "
        "its cgroup's too; default the device's, none on the host), or fits, the least the "
        "plan's heaviest node fits",
    )
    ap.add_argument(
        "--node-storage",
        type=float,
        default=None,
        metavar="MIB",
        help="emulated: a node's storage, a "
        "memory file system of this size at most (default: twice what its requests' logs can come to, "
        "storage_each())",
    )
    ap.add_argument(
        "--node-holds",
        type=float,
        default=None,
        metavar="MIB",
        help="emulated: what a node and its storage are taken to hold at the most when the run is weighed against "
        "the host's available memory, where runs of the layout were measured (default: its stage's planned peak and "
        "what its storage comes to hold, which a short run does not reach)",
    )
    ap.add_argument(
        "--loss",
        default=None,
        help="emulated: the packets every node's link up loses, e.g. 1%% (default 0.1%%, the network's)",
    )
    ap.add_argument(
        "--burst",
        type=float,
        default=None,
        metavar="B",
        help="emulated: the loss in runs of B packets on average (Gilbert's model; default 1: each on its own)",
    )
    # emulated: the device's core not charged, its protocol and kernel running free (to compare)
    ap.add_argument("--no-core", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument(
        "--bin",
        type=Path,
        default=BUILD,
        help="the directory of compute-node, requester, model-check, model-info, calibrate",
    )
    ap.add_argument("--name", default="")
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument(
        "--report",
        type=Path,
        metavar="RUN_DIR",
        help="run nothing: the summary's report again from "
        "RUN_DIR's files and seen.json, to RUN_DIR/summary-report.txt (no other option is looked at)",
    )
    ap.add_argument("--report-to", type=Path, metavar="FILE", help="with --report: the report to FILE instead")
    return ap


def read_start(given: list[str], requests: int) -> dict[int, float]:
    """--start's: {request (from 0): when}"""
    try:
        start = {int(k) - 1: float(t) for k, _, t in (x.partition("@") for x in given)}
    except ValueError:
        raise refusal("--start K@T") from None
    if any(not 0 <= k < requests for k in start):
        raise refusal("--start: no such request")
    return start


def read_node_mem(given: str | None) -> tuple[float | None, bool]:
    """--node-mem's: (MiB, None when it is not said or to be found; whether it is `fits`)"""
    if given is None or given == "fits":
        return None, given == "fits"
    try:
        mib = float(given)
    except ValueError:
        mib = -1.0
    if not 0 <= mib <= 1e9:
        raise refusal("--node-mem MIB, or fits")
    return mib or None, False


def read_graph_cap(given: str | None, device: dict[str, str], emulate: str) -> str:
    if given is None:
        return device["graph_cap"].split()[1] if emulate else "none"
    if given != "none":
        try:
            if float(given) < 0:
                raise ValueError
        except ValueError:
            raise refusal("--graph-cap MIB or none") from None
    return given


def read_link(given: argparse.Namespace, device: dict[str, str]) -> LinkOptions:
    def fact(name: str, said: float | None) -> float:
        return float(device[name].split()[1]) if said is None else said

    link = LinkOptions(
        up_mbit=fact("link_up_mbit", given.up_mbit),
        down_mbit=fact("link_down_mbit", given.down_mbit),
        delay_ms=fact("link_delay_ms", given.delay_ms),
        jitter_ms=fact("link_jitter_ms", given.jitter_ms),
        loss=given.loss or f"{fact('link_loss', None) * 100:g}%",
        burst=BURST if given.burst is None else given.burst,
    )
    if not (link.up_mbit > 0 and link.down_mbit > 0 and link.delay_ms >= 0 and link.jitter_ms >= 0 and link.burst >= 1):
        raise refusal("--up-mbit and --down-mbit more than 0, --delay-ms and --jitter-ms 0 or more, --burst 1 or more")
    return link


def read_device(given: argparse.Namespace, model: Path) -> dict[str, str]:
    try:
        return device_of(given.emulate, message_instructions(model, given.stages, given.P), core=not given.no_core)
    except ValueError as e:
        raise refusal(f"--emulate {given.emulate}: {str(e).partition(': ')[2]}") from None


def refuse_the_emulators(given: argparse.Namespace) -> None:
    """what only the emulator does, asked of a run on the host"""
    if any(x.startswith(("cut:", "oneway:")) for x in given.fault):
        raise refusal("--fault cut and oneway are the emulator's (--emulate)")
    if given.kind:
        raise refusal("--kind is the emulator's (--emulate)")
    if (
        given.loss
        or given.cpus
        or given.delay_ms is not None
        or given.jitter_ms is not None
        or given.burst is not None
        or given.dilation != 1
    ):
        raise refusal("--loss, --burst, --delay-ms, --jitter-ms, --cpus and --dilation are the emulator's (--emulate)")


def options_of(given: argparse.Namespace) -> Options:
    """The options of a command line; SystemExit with what is wrong"""
    if given.stages is None:
        raise refusal("--stages: the layout is to be said")
    prompts = tuple(given.prompt or ["p0"])
    start = read_start(given.start, len(prompts))
    S = given.stages * given.P
    N = given.nodes or given.replication * S
    if any(s.split("=")[0] == "chunk_len" for s in given.set):
        raise refusal("the chunks' length is --chunk-len (the reference is cut by it too)")
    if given.emulate and N + len(prompts) > MAX_EMULATED:
        raise refusal(
            f"{N} nodes and {len(prompts)} requesters: more than {MAX_EMULATED} processes, "
            f"beyond the largest run planned"
        )
    if not given.emulate and N > MAX_NODES:
        raise refusal(f"{N} node processes: more than {MAX_NODES}, beyond the largest run planned on the host")
    if N < S:
        raise refusal(f"{N} nodes for {S} shards: {S} at least, one a shard")
    try:
        events, cuts = faults.parse(given.fault, N, len(prompts))
    except ValueError as e:
        raise refusal(str(e)) from None
    try:
        others = kinds.parse(given.kind, N)
    except ValueError as e:
        raise refusal(f"--kind {e}") from None
    if not given.emulate:
        refuse_the_emulators(given)
    node_mem, node_mem_fits = read_node_mem(given.node_mem)
    if node_mem_fits and any("mem-mb" in k.has for k in others):
        raise refusal("--node-mem fits is every node's memory: no --kind has its own then")
    # emulated, the nodes read the model's file from memory, never from a disk shared with others
    model = given.model or (MODELS_RAM / MODEL_FILE if given.emulate else MODEL)
    device = read_device(given, model)
    if "pad" not in device and any(k.has.keys() & {"slow", "mem-gbs"} for k in others):
        raise refusal(f"--kind: slow and mem-gbs are of a CPU emulated, and --emulate {given.emulate} emulates none")

    def storage(name: str, said: float | None) -> float:
        return said if said is not None else float(device[name].split()[1]) if given.emulate else 0.0

    storage_mbs, storage_ms = storage("storage_mbs", given.storage_mbs), storage("storage_ms", given.storage_ms)
    graph_cap, link = read_graph_cap(given.graph_cap, device, given.emulate), read_link(given, device)
    if not given.dilation >= 1:
        raise refusal("--dilation 1 or more")
    if storage_mbs < 0 or storage_ms < 0:
        raise refusal("--storage-mbs and --storage-ms: 0 or more")
    return Options(
        stages=given.stages,
        P=given.P,
        N=N,
        shards_per_node=given.shards_per_node,
        division=given.division,
        chunk_len=given.chunk_len,
        prompts=prompts,
        n_gen=given.n_gen,
        threads=given.threads,
        settings=tuple(given.set),
        faults=tuple(events),
        cuts=tuple(cuts),
        stops=given.stops,
        start=start,
        timeout=given.timeout,
        dilation=given.dilation,
        emulate=given.emulate,
        kinds=tuple(others),
        device=device,
        cpus=given.cpus,
        storage_mbs=storage_mbs,
        storage_ms=storage_ms,
        node_storage=given.node_storage,
        node_holds=given.node_holds,
        node_mem=node_mem,
        node_mem_fits=node_mem_fits,
        graph_cap=graph_cap,
        link=link,
        core=not given.no_core,
        bin=given.bin,
        model=model,
        name=given.name,
    )


def parse(argv: list[str]) -> Options:
    return options_of(parser().parse_args(argv))
