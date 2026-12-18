"""Each part of the C++ includes only the parts under it, so that the folders are the system's layers.

  tests/layers.py    exit 0 if every #include "a/b.h" of the repository's C++ is an edge MAY allows, and no file
                     but protocol/msg.h's reads a header field whose meaning depends on the message's kind (WIRE);
                     else each one that does not hold, and exit 1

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
In protocol/, its root holds what a run's nodes, clients and requesters share (the settings, the messages on the
wire, the order of succession, the tokens collected); protocol/node/ is a node, protocol/client/ a request's client
and protocol/requester/ its requester, which talk only by messages: none includes another's files, and the shared ones
include none. protocol/device/ is what a device holds besides its node, the clients (ClientRoles): it is on
protocol/client/, and a node asks it only through the root's ClientRoleHost. The files of each are layers in an
order: a node's own things under a request's (its things, each group reading those before it, and NodeRequest that
holds them), then the node's things that read every request, the rules (Pushing, PullServing, Pulling) and the core
(Node, its node.h and node_*.cpp), which no rule includes; a client's view of the nodes, its two decisions, then the
client itself. runtime/ is alike: its root holds what every process of a run needs (sockets, the loop, the endpoint,
the plan) and uses only the protocol's shared files; runtime/node/ is a node's process (its device: the node and the
clients it holds), on the model and a node's protocol, runtime/requester/ a requester's, which knows nothing of the
model nor of a node. simulator/ is in four layers: simulator/world/ the world (the hosts, their devices, the
network), simulator/judge/ the judge of a run, which reads a world, simulator/ itself the program that builds runs
and judges them, simulator/scenarios/ what it runs; the files of each are layers in an order too.
A file is in the deepest layer of MAY it is under (a folder, or a file's path without its extension); a layer
includes its own files; an include that is not a file of the repository (ggml.h) is not looked at. A unit test
(TEST: test_*.h and test_*.cpp, *_test.cpp, *_tests.cpp), beside what it tests, may include any file of the C++, and
no other file includes one.

The wire's layout is protocol/msg.h's too: a header field that means one thing in one kind of message and another in
another (aux, aux2, pos, to, step, flags, T) is read and written through msg.h's views (value_name, value_step, why_of,
poll_of, relay_to, ...), never by name elsewhere in the layout, the protocol, the runtime and the simulator. The tests
may: they check the layout and make headers no node would send.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ("model", "model/step", "model/run")
PROTOCOL = ("protocol", "protocol/node", "protocol/client", "protocol/requester", "protocol/device")
RUNTIME = ("runtime", "runtime/node", "runtime/requester")
SIMULATOR = ("simulator/world", "simulator/judge", "simulator", "simulator/scenarios")
DEVICE = ("device/core", "device/device")      # the device's spec and its one core
LAYOUT = ("layout/layout", "layout/model_shard", "layout/graph_sizes", "layout/layer_costs", "layout/node_budget")
TEST = re.compile(r"(^|/)(test_\w+|\w+_tests?)\.(h|cpp)$")

# where the header's fields of many meanings are read through msg.h's views alone, and the files that define them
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
    "protocol/node": ("base", "protocol", "layout/layout"),
    "protocol/client": ("base", "protocol", "layout/layout"),
    "protocol/requester": ("base", "protocol", "layout/layout"),
    "protocol/device": ("base", "protocol", "protocol/client", "layout/layout"),
    "simulator/world": ("base", "layout/layout") + DEVICE + PROTOCOL,
    "simulator/judge": ("base", "layout/layout", "simulator/world") + PROTOCOL,
    "simulator": ("base", "layout/layout", "simulator/world", "simulator/judge") + PROTOCOL,
    "simulator/scenarios": ("base", "layout/layout", "simulator/world", "simulator/judge", "simulator") + PROTOCOL,
    "runtime": ("base", "protocol", "layout/layout") + DEVICE,
    "layout/node_budget": ("base",) + MODEL + DEVICE + ("layout/layout", "layout/graph_sizes", "layout/layer_costs",
                                                       "protocol", "runtime", "runtime/node/fetch",
                                                       "runtime/node/rows"),
    "runtime/node": ("base",) + MODEL + DEVICE + ("layout/layout", "layout/node_budget", "protocol", "protocol/node",
                                                   "protocol/client", "protocol/device", "runtime"),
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
    # a node, by the seven things the protocol does (docs/protocol.md, "What is on a node, and on a client")
    "protocol/node": (
        # names: who makes, pushes and takes each value; the node's clock and log
        "value_roles", "node_clock", "node_log",
        # evidence: the others' records, whom it heard; getting there: a message on its way
        "directory", "contacts", "transport",
        # a value's life: the checkpoints its storage holds
        "stored_checkpoints",
        # where the node is, and the node as the rest read it
        "node_facts", "membership",
        # a request's things: a value's life (waited for, how far the others are, kept), the state chain, its clients
        "value_wait", "peer_arrivals", "peer_records", "kept_values", "step_computation", "state_recovery",
        "request_clients", "node_request",
        # what reads every part of a request: getting there (who pushes), evidence (the node's own record)
        "pushers", "own_record", "prompt_admission",
        # the rules: getting there (pushing), a value's life (serving pulls, pulling)
        "pushing", "pull_serving", "bulk_pulling", "pulling",
        # the core, by the kind of event, and the checks that read it
        "node", "node_records", "node_values", "node_compute", "node_states",
        "node_checks"),
    "protocol/client": ("node_view", "decisions", "client"),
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
                    out.append(f"{src}:{k}: the header's {m.group(1)} by name (protocol/msg.h has its views)")
    return out


if __name__ == "__main__":
    sys.exit(main())
