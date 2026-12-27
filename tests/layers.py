"""Each part of the C++ includes only the parts under it, so that the folders are the system's layers (MAY, below,
is the list of them; protocol/README.md tells the protocol's).

  tests/layers.py    exit 0 if every unit test is under tests/ and every #include "a/b.h" of the repository's C++ is
                     an edge MAY allows; else each one that does not hold, and exit 1

A file is in the deepest layer of MAY it is under (a folder, or a file's path without its extension), and a layer
includes its own files. A folder whose files are in ORDER is a layer of layers too: a file includes its own header and
those of the files before it. An include that is not a file of the repository (ggml.h) is not looked at. The unit
tests are under tests/ (TEST), in the source's tree; one may include any file of the C++, and no other file includes
one. A file named as a test (TEST_NAME) anywhere else is a test out of place.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ("model", "model/step", "model/run")
# the protocol's parts, the lowest first: each includes those before it
PROTOCOL = ("protocol/base", "protocol/io", "protocol/transport", "protocol/membership", "protocol/serving",
            "protocol/exchange", "protocol/optimize", "protocol/requester", "protocol/node")
PLANNING = ("planning",)
RUNTIME = ("runtime", "runtime/node", "runtime/requester")
SIMULATOR = ("simulator/base", "simulator/model", "simulator/network", "simulator/node", "simulator/cluster",
             "simulator/oracle", "simulator/run", "simulator/scenarios")
TEST = re.compile(r"^tests/")
TEST_NAME = re.compile(r"(^|/)(test_\w+|\w+_tests?)\.(h|cpp|c|py)$")

# a layer (a folder, or a file without its extension) -> the layers it may include besides its own (a folder, or a
# file of one)
MAY = {
    # the lines a process writes for programs to read (common/line.h)
    "common": (),
    "device": (),
    "model": (),
    "model/step": ("model",),
    # (it knows no small device: a step is computed on what it is given, model/run/compute_device.h)
    "model/run": ("device/clock", "device/spec", "model", "model/step"),
    # the model's costs are the planning's data of it (planning/model_data.h), its times by the planning's speeds
    "model/costs": MODEL + ("planning/model_data", "planning/speeds"),
    # the protocol, a directory a part: the world's facts (base); what it asks of the network, the compute side and the
    # storage, and what they answer (io); the datagram and a node's link up (transport); what a node heard (membership);
    # where a node serves, the logs it keeps and the run it computes (serving); the values it takes and gives
    # (exchange); what only saves time, attached to it (optimize); the requester, which knows none of that; and over
    # them all the node (node). It takes of the device the network's facts (device/network.h): its datagram, the link's
    # rate
    "protocol/base": ("device/network",),
    "protocol/io": PROTOCOL[:1],
    "protocol/transport": ("device/network",) + PROTOCOL[:2],
    "protocol/membership": PROTOCOL[:3],
    "protocol/serving": PROTOCOL[:3],
    "protocol/exchange": PROTOCOL[:5],
    "protocol/optimize": PROTOCOL[:6],
    "protocol/requester": PROTOCOL[:6],
    "protocol/node": PROTOCOL[:7],
    # a deployment's plan, of data alone: no model, no process
    "planning": ("device",) + PROTOCOL,
    # ... but for the one program that reads the model: what it holds, and a real node's budget of it
    "planning/model_info": ("device",) + MODEL + ("model/costs", "planning", "protocol/base", "runtime/run_plan",
                                                  "runtime/node/budget"),
    # the mathematical model's one program in C++, of a layout alone
    "formulas": ("protocol/base",),
    # the simulator, a directory a part, each on those below it: virtual time and the run's record, whose events are
    # lines as a device's process writes them (base, on common/line.h); the made-up model (model), its times by the
    # devices, and the network (network), neither on the other; a node (node); the cluster and its faults (cluster);
    # the oracle; a run built, run and reported (run), which alone takes the planning; what is run (scenarios)
    "simulator/base": ("common/line",),
    "simulator/model": ("device/devices", "simulator/base") + PROTOCOL[:3],
    "simulator/network": ("device/network", "simulator/base") + PROTOCOL[:1],
    "simulator/node": ("device",) + SIMULATOR[:3] + PROTOCOL,
    "simulator/cluster": ("device",) + SIMULATOR[:4] + PROTOCOL,
    "simulator/oracle": ("device",) + SIMULATOR[:5] + PROTOCOL,
    "simulator/run": ("device",) + SIMULATOR[:6] + PROTOCOL + PLANNING,
    "simulator/scenarios": ("device",) + SIMULATOR[:7] + PROTOCOL + PLANNING,
    # the program, on what it runs
    "simulator/main": ("device",) + SIMULATOR + PROTOCOL + PLANNING,
    "runtime": ("device", "common") + PROTOCOL + ("planning",),
    "runtime/node": ("device", "common") + MODEL + ("model/costs",) + PROTOCOL + ("planning", "runtime"),
    # what makes a real process last as long as a small device: its core, its network and its compute, on the thread of
    # the node's storage, whose requests take the device's time
    "runtime/emulated": ("device", "common/line", "protocol/io", "model", "model/step/graph",
                         "model/run/compute_device", "runtime", "runtime/node/storage_thread"),
    # a node's program, which alone chooses whether the node stands for a small device
    "runtime/node/node": ("device", "common", "model", "model/run", "planning", "runtime", "runtime/node",
                          "runtime/emulated") + PROTOCOL,
    "runtime/requester": ("common/line", "device/clock") + PROTOCOL + ("planning/sockets", "runtime"),
    # the instruments: the model checked, measured, and the runs
    "experiments": ("device",) + MODEL + ("model/costs",) + PROTOCOL + PLANNING + RUNTIME + ("runtime/emulated",),
    "emulator": (),
}

# a folder whose files are layers too -> its files' stems (x.h and x.cpp), the lowest first
ORDER = {
    "device": ("clock", "core", "network", "spec", "devices", "kinds", "storage"),
    "model": ("gguf_model", "hparams", "weights", "shard", "tables", "model", "kv_cache"),
    "model/step": ("stage_plan", "inputs", "graph", "built", "subgraph"),
    "model/run": ("cpu_backend", "compute_device", "row_reader", "graph_cache", "runner"),
    "model/costs": ("splits", "graph_sizes", "layer_costs"),
    # the protocol's parts: the layout, the names, a request's steps, an all-reduce's arithmetic and what it puts on a
    # node, the settings, the value graph; the datagram and the link up; what a node heard; the values a node holds,
    # takes and gives; where a node is, and the logs it keeps
    "protocol/base": ("layout", "names", "request_steps", "bytes", "formats", "cached", "reduce", "allreduce_load",
                      "number", "settings", "graph", "env"),
    "protocol/transport": ("datagram", "pieces", "uplink"),
    "protocol/membership": ("candidate_choice", "peer_records", "liveness", "placement", "roster", "membership",
                            "vacant_shards"),
    "protocol/serving": ("run_values", "hosted_shard", "log", "request_headers", "request_reporter", "lane",
                         "lane_steps", "lane_replay", "run_inputs", "on_demand_values"),
    "protocol/exchange": ("reads_for_peers", "provider_slots", "fetch_table", "peer_log_progress", "holders",
                          "missing_values", "local_values", "kept_ask_table", "hooks",
                          "fetch_target", "provider", "fetcher"),
    "protocol/optimize": ("kept_asks",),
    "protocol/requester": ("requester",),
    # the node: the most memory it may hold; its state as a value; its loop and what it holds; what it hears and says
    "protocol/node": ("memory", "state", "node", "messages"),
    # a small device: its core and its network; what computing takes it; all of it, for a node
    "runtime/emulated": ("shared_core", "core", "network", "device_cache", "host_costs", "host_meter", "measure_costs",
                         "compute_device", "device"),
    # the planning, and its program that prints a plan (main)
    "planning": ("speeds", "model_data", "stage", "sockets", "numbers", "budget", "main"),
    "simulator/base": ("rng", "number", "event_queue", "record"),
    "simulator/model": ("fake_model", "fake_values", "model_on_layout", "reference"),
    "simulator/network": ("network",),
    "simulator/node": ("environment", "work_meter", "device", "storage", "compute", "node"),
    "simulator/cluster": ("moments", "simulated_cluster", "faults"),
    "simulator/oracle": ("ground_truth", "recovery_rates", "recovery_pace", "oracle"),
    "simulator/run": ("options", "build", "report", "account", "protocol_cost", "roster_convergence", "liveness_ages",
                      "run"),
    "simulator/scenarios": ("suite", "random"),
}


def layer(path):
    """The deepest layer of MAY that a path from the repository's root is in (None: none)."""
    stem = path.rsplit(".", 1)[0]
    if stem in MAY:
        return stem
    under = [f for f in MAY if path.startswith(f + "/")]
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
    for src in subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split():
        if TEST_NAME.search(src) and not TEST.search(src):
            bad.append(f"{src}: a unit test outside tests/")
    for b in bad:
        print(b)
    print(f"layers: {n} includes, " + (f"{len(bad)} across the layers" if bad else "each along the layers"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
