"""Each part of the C++ includes only the parts under it, so that the folders are the system's layers (MAY, below,
is the list of them; protocol/README.md tells the protocol's). So does each part of the Python (PYTHON_MAY).

  tests/layers.py    exit 0 if every unit test is under tests/ and every #include "a/b.h" of the repository's C++ and
                     every import of its Python is an edge that MAY or PYTHON_MAY allows; else each one that does not
                     hold, and exit 1

A file is in the deepest layer of MAY it is under (a folder, or a file's path without its extension), and a layer
includes its own files. A folder whose files are in ORDER is a layer of layers too: a file includes its own header and
those of the files before it. An include that is not a file of the repository (ggml.h) is not looked at. The unit
tests are under tests/ (TEST), in the source's tree; one may include any file of the C++, and no other file includes
one. A file named as a test (TEST_NAME) anywhere else is a test out of place. The same holds of the Python: a package is
a layer, an import inside a function counts like any other, and tests/ may import anything.
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ("model", "model/step", "model/run")
# the protocol's parts, the lowest first: each includes those before it
PROTOCOL = (
    "protocol/base",
    "protocol/io",
    "protocol/transport",
    "protocol/membership",
    "protocol/serving",
    "protocol/exchange",
    "protocol/optimize",
    "protocol/requester",
    "protocol/node",
)
PLANNING = ("planning",)
RUNTIME = ("runtime", "runtime/node", "runtime/requester")
SIMULATOR = (
    "simulator/base",
    "simulator/model",
    "simulator/network",
    "simulator/node",
    "simulator/cluster",
    "simulator/oracle",
    "simulator/run",
    "simulator/scenarios",
)
TEST = re.compile(r"^tests/")
TEST_NAME = re.compile(r"(^|/)(test_\w+|\w+_tests?)\.(h|cpp|c|py)$")

# a layer (a folder, or a file without its extension) -> the layers it may include besides its own (a folder, or a
# file of one)
MAY = {
    # the lines a process writes for programs to read (common/line.h), the owner of a file descriptor, and the two
    # hashes (common/hash.h)
    "common": (),
    "device": ("common/file_descriptor",),
    "model": (),
    "model/step": ("model",),
    # (it knows no small device: a step is computed on what it is given, model/run/compute_device.h)
    "model/run": ("device/clock", "device/spec", "model", "model/step"),
    # the model's costs are the planning's data of it, in bytes: how long they take is the planning's to say
    "model/costs": MODEL + ("planning/model_data",),
    # the protocol, a directory a part: the world's facts (base); what it asks of the network, the compute side and the
    # storage, and what they answer (io); the datagram and a node's uplink (transport); what a node heard (membership);
    # where a node serves, the logs it keeps and the run it computes (serving); the values it takes and gives
    # (exchange); what only saves time, attached to it (optimize); the requester, which knows none of that; and over
    # them all the node (node). It takes of the device the network's facts (device/network.h): its datagram, the link's
    # rate
    "protocol/base": ("device/network",),
    "protocol/io": PROTOCOL[:1],
    "protocol/transport": ("device/network", "common/hash") + PROTOCOL[:2],
    "protocol/membership": ("common/hash",) + PROTOCOL[:3],
    "protocol/serving": PROTOCOL[:3],
    "protocol/exchange": PROTOCOL[:5],
    "protocol/optimize": PROTOCOL[:6],
    "protocol/requester": PROTOCOL[:6],
    "protocol/node": PROTOCOL[:7],
    # a deployment's plan, of data alone: no model, no process
    "planning": ("device",) + PROTOCOL,
    # the mathematical model's one program in C++, of a layout alone
    "formulas": ("protocol/base",),
    # the simulator, a directory a part, each on those below it: virtual time and the run's record, whose events are
    # lines as a device's process writes them (base, on common/line.h); the made-up model (model), its times by the
    # devices, and the network (network), neither on the other; a node (node); the cluster and its faults (cluster);
    # the oracle, which takes of the planning only how long a recovery may take; a run built, run and reported (run),
    # which takes the planning; what is run (scenarios)
    "simulator/base": ("common/line", "common/hash"),
    "simulator/model": ("device/devices", "simulator/base") + PROTOCOL[:3],
    "simulator/network": ("device/network", "simulator/base") + PROTOCOL[:1],
    "simulator/node": ("device",) + SIMULATOR[:3] + PROTOCOL,
    "simulator/cluster": ("device",) + SIMULATOR[:4] + PROTOCOL,
    "simulator/oracle": ("device",) + SIMULATOR[:5] + PROTOCOL + ("planning/recovery_bound",),
    "simulator/run": ("device",) + SIMULATOR[:6] + PROTOCOL + PLANNING,
    "simulator/scenarios": ("device",) + SIMULATOR[:7] + PROTOCOL + PLANNING,
    # the program, on what it runs
    "simulator/main": ("device",) + SIMULATOR + PROTOCOL + PLANNING,
    "runtime": ("device", "common") + PROTOCOL + ("planning",),
    "runtime/node": ("device", "common") + MODEL + ("model/costs",) + PROTOCOL + ("planning", "runtime"),
    # what makes a real process last as long as a small device: its core, its network and its compute, on the thread of
    # the node's storage, whose requests take the device's time
    "runtime/emulated": (
        "device",
        "common/line",
        "protocol/io",
        "model",
        "model/step/graph",
        "model/run/compute_device",
        "runtime",
        "runtime/node/storage_thread",
    ),
    # a node's program, which alone chooses whether the node stands for a small device
    "runtime/node/node": (
        "device",
        "common",
        "model",
        "model/run",
        "planning",
        "runtime",
        "runtime/node",
        "runtime/emulated",
    )
    + PROTOCOL,
    "runtime/requester": ("common/line", "common/options", "device/clock") + PROTOCOL + ("planning/sockets", "runtime"),
    # the instruments: the model checked, measured, and the runs
    "experiments": ("common/hash", "device")
    + MODEL
    + ("model/costs",)
    + PROTOCOL
    + PLANNING
    + RUNTIME
    + ("runtime/emulated",),
    "emulator": (),
}
# what common/ has for any code, whatever it is about: a vector and a grid found by ints, an array found by an
# enumeration's values, a number as another type, the preconditions, a map's entry
for part in (
    *("device", "model", "model/step", "model/run", "model/costs", *PROTOCOL, "planning", *SIMULATOR),
    *("runtime/emulated", "runtime/requester", "experiments", "formulas"),
):
    MAY[part] += (
        "common/indexed_vector",
        "common/grid",
        "common/enum_array",
        "common/time",
        "common/numbers",
        "common/parse_number",
        "common/expect",
        "common/find_in",
    )

# what reads a number of a command line, a plan or a file
for part in ("simulator/model", "simulator/cluster", "simulator/run"):
    MAY[part] += ("common/parse_number",)
# what reads its command line word by word
for part in ("experiments", "formulas", "planning", "simulator/run"):
    MAY[part] += ("common/arguments",)

# a folder whose files are layers too -> its files' stems (x.h and x.cpp), the lowest first
ORDER = {
    "device": ("clock", "core", "network", "spec", "devices", "kinds", "storage", "device_lines", "device_info"),
    "model": (
        "gguf_model",
        "tables",
        "tensor_table",
        "hparams",
        "shard",
        "tensor_part",
        "placing",
        "direct_read",
        "ggml_log",
        "weights",
        "model",
        "kv_cache",
    ),
    "model/step": ("stage_plan", "inputs", "unfused_kernels", "graph", "built", "subgraph"),
    "model/run": ("cpu_backend", "compute_device", "row_reader", "graph_cache", "runner"),
    "model/costs": ("splits", "graph_sizes", "layer_costs"),
    # the protocol's parts: the layout, the names, a request's steps, an all-reduce's arithmetic and what it puts on a
    # node, the settings, the value graph; the datagram and the uplink; what a node heard; the values a node holds,
    # takes and gives; where a node is, and the logs it keeps
    "protocol/base": (
        "memory",
        "layout",
        "names",
        "request_steps",
        "bytes",
        "formats",
        "cached",
        "change_list",
        "reduce",
        "allreduce_load",
        "settings",
        "graph",
        "env",
    ),
    "protocol/transport": ("datagram", "pieces", "uplink"),
    "protocol/membership": (
        "candidate_choice",
        "peer_records",
        "liveness",
        "placement",
        "roster",
        "membership",
        "vacant_shards",
    ),
    "protocol/serving": (
        "run_values",
        "stored_objects",
        "hosted_shard",
        "log",
        "request_headers",
        "request_reporter",
        "lane",
        "lane_steps",
        "lane_replay",
        "run_inputs",
        "on_demand_values",
    ),
    "protocol/exchange": (
        "reads_for_peers",
        "provider_slots",
        "fetch_table",
        "peer_log_progress",
        "holders",
        "catch_up",
        "missing_values",
        "local_values",
        "kept_ask_table",
        "hooks",
        "fetch_target",
        "provider",
        "fetcher",
    ),
    "protocol/optimize": ("kept_asks", "snapshots"),
    "protocol/requester": ("requester",),
    # the node: the most memory it may hold; its state as a value; its loop and what it holds; what it hears and says
    "protocol/node": ("memory", "state", "node", "messages"),
    # a small device: its core and its network; what computing takes it; all of it, for a node
    "runtime/emulated": (
        "shared_core",
        "core",
        "network",
        "device_cache",
        "host_costs",
        "host_meter",
        "measure_costs",
        "compute_device",
        "device",
    ),
    # the planning, and its program that prints a plan (main)
    "planning": (
        "speeds",
        "model_data",
        "stage",
        "sockets",
        "numbers",
        "step_time",
        "recovery_bound",
        "budget",
        "main",
    ),
    "simulator/base": ("rng", "number", "event_queue", "record"),
    "simulator/model": ("fake_model", "fake_values", "model_on_layout", "reference"),
    "simulator/network": ("network",),
    "simulator/node": ("environment", "work_meter", "device", "storage", "compute", "node"),
    "simulator/cluster": ("moments", "simulated_cluster", "faults"),
    "simulator/oracle": (
        "ground_truth",
        "recovery_rates",
        "recovery_facts",
        "recovery_part",
        "stage_logs",
        "resource_shares",
        "expected_step_time",
        "step_schedule",
        "expected_catch_up",
        "copy_pace",
        "step_pace",
        "core_pace",
        "recovery_pace",
        "oracle",
    ),
    "simulator/run": (
        "options",
        "run_facts",
        "run_rates",
        "build",
        "report",
        "account",
        "protocol_cost",
        "roster_convergence",
        "liveness_ages",
        "run",
    ),
    "simulator/scenarios": ("suite", "random"),
}


# the emulator's parts, the lowest first
EMULATOR = (
    "emulator",
    "emulator/host",
    "emulator/cluster",
    "emulator/state",
    "emulator/kernel",
    "emulator/guard",
    "emulator/measure",
    "emulator/lifecycle",
)

# the Python: a package, or a file of one without its extension -> what it may import besides its own
PYTHON_MAY = {
    # what every program shares: the files' places, the records, the signals, a process's lines, the devices' numbers,
    # a budget's text, lists written as ranges
    "common": (),
    # processes made to run as small devices. Its folders, each on those before it: the host as it is read (host); the
    # cluster, worked out with nothing touched (cluster); what is up, as files (state); its parts put into the kernel
    # and taken out (kernel); what guards the host (guard) and what a run is judged by (measure); the order of it all
    # (lifecycle); its command line; its checks (validate)
    "emulator": (),
    "emulator/host": ("common",),
    "emulator/cluster": ("common", "emulator/host"),
    "emulator/state": ("common", "emulator/cluster"),
    "emulator/kernel": ("common", "emulator/host", "emulator/cluster"),
    "emulator/guard": ("common", *EMULATOR[:5]),
    "emulator/measure": ("common", *EMULATOR[:5]),
    "emulator/lifecycle": ("common", *EMULATOR[:7]),
    "emulator/__main__": ("common", *EMULATOR),
    "emulator/validate": ("common", *EMULATOR),
    # the experiments: where their files are; then what is run, and what is made of it
    "experiments": ("common",),
    "experiments/llama": ("common", *EMULATOR, "experiments"),
    "experiments/record": ("common", "experiments"),
    "experiments/run": ("common", *EMULATOR, "experiments", "experiments/llama", "experiments/record"),
    "experiments/playback": ("common", "experiments", "experiments/record"),
    # (of the emulator, whose network and host one draws, and whose checks' outputs others do; of the mathematical
    # model, whose survival odds one draws)
    "experiments/figures": (
        "common",
        "emulator/host",
        "emulator/cluster",
        "emulator/validate",
        "experiments",
        "formulas",
    ),
    # the mathematical model: it takes the facts from what the programs print
    "formulas": (),
}


def layer(path, may=MAY):
    """The deepest layer of `may` that a path from the repository's root is in (None: none)."""
    stem = path.rsplit(".", 1)[0]
    if stem in may:
        return stem
    under = [f for f in may if path.startswith(f + "/")]
    return max(under, key=len) if under else None


def misplaced(src, mine, inc):
    """Why src, a file of folder mine with an ORDER, may not include inc, a file of the same folder ("" if it may)."""
    order = ORDER[mine]
    a, b = Path(src).stem, Path(inc).stem
    for s in (a, b):
        if s not in order:
            return f"{mine}/{s} is not in ORDER[{mine!r}]"
    if order.index(b) > order.index(a):
        return f"{inc} is above {src} in {mine}/"
    return ""


def module(parts):
    """the repository's file that is the module of these names (None: none is)"""
    stem = "/".join(parts)
    return next((f for f in (f"{stem}.py", f"{stem}/__init__.py") if (ROOT / f).is_file()), None)


def imported(path):
    """[(line, the file of the repository)] that a file of the Python imports, wherever in it, one for each name"""
    found = []
    for node in ast.walk(ast.parse((ROOT / path).read_text())):
        if isinstance(node, ast.Import):
            found += [(node.lineno, module(a.name.split("."))) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            at = [*(Path(path).parts[: -node.level] if node.level else ()), *(node.module or "").split(".")]
            at = [x for x in at if x]
            # (a name taken of a package may be a module of it)
            found += [(node.lineno, module([*at, a.name]) or module(at)) for a in node.names]
    return [(line, name) for line, name in found if name]


def python_across(files):
    """(what is wrong of the imports of these files of Python, how many imports there are)"""
    bad, n = [], 0
    for src in files:
        mine = layer(src, PYTHON_MAY)
        if mine is None and not TEST.search(src):
            bad.append(f"{src}: in no package of PYTHON_MAY")
        for k, name in imported(src):
            n += 1
            to = layer(name, PYTHON_MAY)
            if not TEST.search(src) and to != mine and to not in PYTHON_MAY.get(mine, ()):
                bad.append(f"{src}:{k}: {mine} imports {name} ({to or 'a unit test'})")
    return bad, n


def main():
    bad, n = [], 0
    for top in sorted({f.split("/")[0] for f in MAY}):
        for p in sorted((ROOT / top).rglob("*")):
            if p.suffix not in (".h", ".cpp", ".c") or not p.is_file():
                continue
            src = p.relative_to(ROOT).as_posix()
            test = TEST.search(src)
            mine = layer(src)
            if mine is None and not test:
                bad.append(f"{src}: in no layer of MAY")
                continue
            for k, line in enumerate(p.read_text(errors="replace").split("\n"), 1):
                m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
                if not m or not (ROOT / m.group(1)).is_file():
                    continue
                n += 1
                inc = m.group(1)
                if TEST.search(inc):
                    if not test:
                        bad.append(f"{src}:{k}: includes {inc}, a unit test's")
                    continue
                if test:
                    continue
                to = layer(inc)
                if to != mine and to not in MAY[mine] and inc.rsplit(".", 1)[0] not in MAY[mine]:
                    bad.append(f"{src}:{k}: {mine} includes {inc} ({to})")
                elif to == mine and mine in ORDER and (why := misplaced(src, mine, inc)):
                    bad.append(f"{src}:{k}: {why}")
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    files = [src for src in files if (ROOT / src).is_file()]
    for src in files:
        if TEST_NAME.search(src) and not TEST.search(src):
            bad.append(f"{src}: a unit test outside tests/")
    across, imports = python_across([src for src in files if src.endswith(".py")])
    bad += across
    for b in bad:
        print(b)
    print(
        f"layers: {n} includes and {imports} imports, "
        + (f"{len(bad)} across the layers" if bad else "each along the layers")
    )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
