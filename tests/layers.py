"""Each part of the C++ includes only the parts under it, so that the folders are the system's layers.

  tests/layers.py    exit 0 if every unit test is under tests/, every #include "a/b.h" of the repository's C++ is an
                     edge MAY allows, and no file but protocol/msg.h's reads a header field whose meaning depends on
                     the message's kind (WIRE); else each one that does not hold, and exit 1

The layers: base/ under everything; model/ (the model on one node) and protocol/ (the rules of many nodes) know
nothing of each other; runtime/ (real processes) and simulator/ (one process) run them; the programs of layout/,
device/ and experiments/ use them. model/ is in three layers, each on those before it: its root holds the model,
model/step/ a step's mathematics, model/run/ the running of a step; and the files of each are layers in an order
(ORDER): a file includes its own header and those of the files before it in its folder.
layout/ (how the model is cut across the nodes) and device/ (the small computer a node stands for) are parts of the
system, not layers: each of their files is at the level of the parts it serves, and is a layer of its own (a file's
path without its extension). The layout's geometry is on nothing and under the protocol; what a node holds of the
model is on the model's hyper-parameters and weights and under the model's root; the device's spec and its core are
on nothing and under the model, the runtime and the simulator; the device's time charged is on a step's mathematics
and under the running of a step; what a layout's layers cost (the graphs' sizes, then the layers' costs) is on the
running of a step; a node's budget is on that, the runtime's root and the buffers of a node's fetching and rows, and
under the rest of a node's process.
In protocol/, its root holds what a run's nodes, clients and requesters share (the settings, the messages on the wire,
the order of succession, the tokens collected); protocol/node/ is a node, protocol/coordinator/ a request's client and
protocol/requester/ its requester, which talk only by messages: none includes another's files, and the shared ones
include none. protocol/device/ is what a device holds besides its node, the clients (ClientRoles): it is on
protocol/coordinator/, and a node asks it only through the root's ClientRoleHost. A node is in layers, a folder each, by
the model's concepts from the lowest: base/ (its clock and log), membership/ (the evidence: the directory, whom it
heard, the others' records), assignment/ (the shard it serves, how far it has loaded it, whether it may leave), values/
(a value's life: each value here or coming, the window, a dead end), kv_cache/ (the state chain: the state, where it
comes from, checkpoints, catching up, what a step waits for), step/ (computing a step), request/ (a request's client's
role this node takes over), delivery/ (getting there: the transport, pushing, serving and making pulls, the records
exchanged, and NodeRequest that holds a request's things of every layer); its root is the loop (Node, its node.h and
node_*.cpp), which no layer includes, and the checks that read it. The files of each folder, and a client's (its view of
the nodes, its two decisions, then the client itself), are layers in an order too.
runtime/ is alike: its root holds what every process of a run needs (sockets, the loop, the endpoint, the plan) and uses
only the protocol's shared files; runtime/node/ is a node's process (its device: the node and the clients it holds), on
the model and a node's protocol, runtime/requester/ a requester's, which knows nothing of the model nor of a node.
simulator/ is in four layers: simulator/world/ the world (the hosts, their devices, the network), simulator/judge/ the
judge of a run, which reads a world, simulator/ itself the program that builds runs and judges them,
simulator/scenarios/ what it runs; the files of each are layers in an order too.
A file is in the deepest layer of MAY it is under (a folder, or a file's path without its extension); a layer
includes its own files; an include that is not a file of the repository (ggml.h) is not looked at. The unit tests
are apart from the code, under tests/ (TEST), in the source's tree; one may include any file of the C++, and no other
file includes one. A file named as a test (TEST_NAME: test_*, *_test, *_tests) anywhere else is a test out of place.

The wire's layout is protocol/msg.h's too: a header field that means one thing in one kind of message and another in
another (aux, aux2, pos, to, step, flags, T) is read and written by the encode and decode of its kind's type in msg.h
(ValueHeader, RecordMsg, PollMsg, RelayHeader, ...), never by name elsewhere in the layout, the protocol, the runtime
and the simulator. The tests may: they check the layout and make headers no node would send.
"""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ("model", "model/step", "model/run")
NODE = tuple("protocol/node/" + f for f in ("base", "membership", "assignment", "values", "kv_cache", "step",
                                             "request", "delivery")) + ("protocol/node",)
PROTOCOL = ("protocol",) + NODE + ("protocol/coordinator", "protocol/requester", "protocol/device")
RUNTIME = ("runtime", "runtime/node", "runtime/requester")
SIMULATOR = ("simulator/world", "simulator/judge", "simulator", "simulator/scenarios")
DEVICE = ("device/core", "device/device")      # the device's spec and its one core
LAYOUT = ("layout/layout", "layout/model_shard", "layout/graph_sizes", "layout/layer_costs", "layout/node_budget")
TEST = re.compile(r"^tests/")
TEST_NAME = re.compile(r"(^|/)(test_\w+|\w+_tests?)\.(h|cpp|c|py)$")

# where the header's fields of many meanings are read through msg.h's types alone, and the files that define them
WIRE = ("layout", "protocol", "runtime", "simulator")
WIRE_OWN = ("protocol/msg.h", "protocol/msg.cpp", "protocol/wire.h")
WIRE_FIELD = re.compile(r"\.h\.(aux2?|pos|to|step|flags|T)\b")

# a layer (a folder, or a file of layout/ or device/ without its extension) -> the layers it may include besides its
# own (a folder, or a file of one)
MAY = {
    "base": (),
    "device/core": (),
    "device/device": ("device/core",),
    "layout/layout": (),
    "model": ("base", "layout/model_shard"),
    "layout/model_shard": ("base", "model/hparams", "model/weights"),
    "model/step": ("base", "model"),
    "device/pad": ("base", "model", "model/step") + DEVICE,
    "model/run": ("base", "model", "model/step", "device/pad"),
    "layout/graph_sizes": ("base",) + MODEL,
    "layout/layer_costs": ("base", "layout/graph_sizes") + MODEL,
    "protocol": ("base", "layout/layout"),
    # a node's layers, each on those before it, the loop at its root on them all
    "protocol/node/base": ("base", "protocol", "layout/layout"),
    "protocol/node/membership": ("base", "protocol", "layout/layout") + NODE[:1],
    "protocol/node/assignment": ("base", "protocol", "layout/layout") + NODE[:2],
    "protocol/node/values": ("base", "protocol", "layout/layout") + NODE[:3],
    "protocol/node/kv_cache": ("base", "protocol", "layout/layout") + NODE[:4],
    "protocol/node/step": ("base", "protocol", "layout/layout") + NODE[:5],
    "protocol/node/request": ("base", "protocol", "layout/layout") + NODE[:6],
    "protocol/node/delivery": ("base", "protocol", "layout/layout") + NODE[:7],
    "protocol/node": ("base", "protocol", "layout/layout") + NODE[:8],
    "protocol/coordinator": ("base", "protocol", "layout/layout"),
    "protocol/requester": ("base", "protocol", "layout/layout"),
    "protocol/device": ("base", "protocol", "protocol/coordinator", "layout/layout"),
    "simulator/world": ("base", "layout/layout") + DEVICE + PROTOCOL,
    "simulator/judge": ("base", "layout/layout", "simulator/world") + PROTOCOL,
    "simulator": ("base", "layout/layout", "simulator/world", "simulator/judge") + PROTOCOL,
    "simulator/scenarios": ("base", "layout/layout", "simulator/world", "simulator/judge", "simulator") + PROTOCOL,
    "runtime": ("base", "protocol", "layout/layout") + DEVICE,
    "layout/node_budget": ("base",) + MODEL + DEVICE + ("layout/layout", "layout/graph_sizes", "layout/layer_costs",
                                                       "protocol", "runtime", "runtime/node/fetch",
                                                       "runtime/node/rows"),
    "runtime/node": ("base",) + MODEL + DEVICE + ("layout/layout", "layout/node_budget", "protocol", "protocol/node",
                                                   "protocol/coordinator", "protocol/device", "runtime"),
    "runtime/requester": ("base", "protocol", "protocol/requester", "layout/layout", "runtime"),
    # the programs that check and measure the model
    "layout/model_info": ("base",) + MODEL + DEVICE + ("device/pad",) + LAYOUT + PROTOCOL + RUNTIME + SIMULATOR,
    "device/pad_bench": ("base",) + MODEL + DEVICE + ("device/pad",) + LAYOUT + PROTOCOL + RUNTIME + SIMULATOR,
    "experiments": ("base",) + MODEL + DEVICE + ("device/pad",) + LAYOUT + PROTOCOL + RUNTIME + SIMULATOR,
    "emulator": (),
}

# a folder whose files are layers too -> its files' stems (x.h and x.cpp), the lowest first
ORDER = {
    "model": ("gguf_model", "hparams", "weights", "tables", "model"),
    "model/step": ("stage_plan", "inputs", "graph", "built", "subgraph"),
    "model/run": ("cpu_backend", "row_reader", "graph_cache", "runner"),
    # a node's layers (NODE): its clock and log; the evidence; the shard it serves; a value's life; the state chain;
    # computing a step; the client's role it takes over; getting there's things, the request whole, and getting there's
    # rules; the loop
    "protocol/node/base": ("node_clock", "node_log"),
    "protocol/node/membership": ("directory", "contacts", "node_facts", "peer_records", "peer_arrivals",
                                 "request_clients"),
    "protocol/node/assignment": ("membership",),
    "protocol/node/values": ("value_store", "dead_end"),
    "protocol/node/kv_cache": ("stored_checkpoints", "value_wait", "shard_state", "state_recovery", "state_chain",
                               "state_transfer"),
    "protocol/node/step": ("step_computation", "computing"),
    "protocol/node/request": ("client_role",),
    "protocol/node/delivery": ("transport", "late_receivers", "asked_peers", "checkpoint_replication", "node_request",
                               "pushers", "own_record", "pushing", "pull_serving", "bulk_pulling", "pull_timing",
                               "pulling", "record_exchange"),
    "protocol/node": ("prompt_admission", "node", "node_records", "node_values", "node_compute", "node_states",
                      "node_checks"),
    "protocol/coordinator": ("node_view", "decisions", "client"),
    "simulator/world": ("scheduler", "rng", "fake_model", "fake_network", "world_environment", "fake_storage",
                        "fake_compute", "world"),
    "simulator/judge": ("facts", "judge", "invariants"),
    "simulator": ("simulate", "options", "run", "main"),
    "simulator/scenarios": ("faults", "suite", "random", "odds", "net_check", "judge_check"),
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
    raw = wire_fields()
    for b in bad + raw:
        print(b)
    print(f"layers: {n} includes, {len(bad)} across the layers; {len(raw)} header fields read past msg.h"
          if bad or raw else f"layers: {n} includes, each along the layers; the header's fields read through msg.h")
    return 1 if bad or raw else 0


def wire_fields():
    """Each line of WIRE's C++ outside WIRE_OWN and the tests that reads or writes a header field of many meanings by
    name."""
    out = []
    for top in WIRE:
        for p in sorted((ROOT / top).rglob("*")):
            src = p.relative_to(ROOT).as_posix()
            if p.suffix not in (".h", ".cpp") or not p.is_file() or src in WIRE_OWN or TEST.search(src):
                continue
            for k, line in enumerate(p.read_text(errors="replace").split("\n"), 1):
                if m := WIRE_FIELD.search(line):
                    out.append(f"{src}:{k}: the header's {m.group(1)} by name (protocol/msg.h's types read it)")
    return out


if __name__ == "__main__":
    sys.exit(main())
