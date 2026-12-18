"""Each part of the C++ includes only the parts under it, so that the folders are the system's layers
(docs/system.md tells each part's).

  tests/layers.py    exit 0 if every unit test is under tests/, every #include "a/b.h" of the repository's C++ is an
                     edge MAY allows, and no file but protocol/msg.h's reads a header field whose meaning depends on
                     the message's kind (WIRE); else each one that does not hold, and exit 1

A file is in the deepest layer of MAY it is under (a folder, or a file's path without its extension), and a layer
includes its own files. A folder whose files are in ORDER is a layer of layers too: a file includes its own header and
those of the files before it. An include that is not a file of the repository (ggml.h) is not looked at. The unit
tests are under tests/ (TEST), in the source's tree; one may include any file of the C++, and no other file includes
one. A file named as a test (TEST_NAME) anywhere else is a test out of place.

A header field that means one key in one kind of message and another in another (aux, aux2, pos, to, step, flags, T)
is read and written only by the encode and decode of its kind's type in protocol/msg.h, never by name elsewhere in the
protocol, the runtime and the simulator. The tests may: they check the layout and make headers no node would send.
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
SIMULATOR = ("simulator/cluster", "simulator/oracle", "simulator", "simulator/scenarios")
TEST = re.compile(r"^tests/")
TEST_NAME = re.compile(r"(^|/)(test_\w+|\w+_tests?)\.(h|cpp|c|py)$")

# where the header's fields of many meanings are read through msg.h's types alone, and the files that define them
WIRE = ("protocol", "runtime", "simulator")
WIRE_OWN = ("protocol/msg.h", "protocol/msg.cpp", "protocol/wire.h")
WIRE_FIELD = re.compile(r"\.h\.(aux2?|pos|to|step|flags|T)\b")

# a layer (a folder, or a file without its extension) -> the layers it may include besides its own (a folder, or a
# file of one)
MAY = {
    "device": (),
    "model": (),
    "model/step": ("model",),
    "model/run": ("device", "model", "model/step"),
    "model/costs": ("device",) + MODEL,
    # the protocol's estimates of its node's core (protocol/link.h) are the only thing it takes of the device
    "protocol": ("device/core",),
    # a node's layers, each on those before it, the loop at its root on them all
    "protocol/node/base": ("protocol",),
    "protocol/node/membership": ("protocol",) + NODE[:1],
    "protocol/node/assignment": ("protocol",) + NODE[:2],
    "protocol/node/values": ("protocol",) + NODE[:3],
    "protocol/node/kv_cache": ("protocol",) + NODE[:4],
    "protocol/node/step": ("protocol",) + NODE[:5],
    "protocol/node/request": ("protocol",) + NODE[:6],
    "protocol/node/delivery": ("protocol",) + NODE[:7],
    "protocol/node": ("protocol",) + NODE[:8],
    "protocol/coordinator": ("protocol",),
    "protocol/requester": ("protocol",),
    "protocol/device": ("protocol", "protocol/coordinator"),
    "simulator/cluster": ("device",) + PROTOCOL,
    "simulator/oracle": ("device", "simulator/cluster") + PROTOCOL,
    "simulator": ("device", "simulator/cluster", "simulator/oracle") + PROTOCOL,
    "simulator/scenarios": ("device", "simulator/cluster", "simulator/oracle", "simulator") + PROTOCOL,
    # the program, on what it runs
    "simulator/main": ("device",) + SIMULATOR + PROTOCOL,
    "runtime": ("device", "protocol"),
    "runtime/node": ("device",) + MODEL + ("model/costs", "protocol", "protocol/node", "protocol/coordinator",
                                          "protocol/device", "runtime"),
    "runtime/requester": ("device/clock", "protocol", "protocol/requester", "runtime"),
    # the instruments: the model checked, measured, and the runs
    "experiments": ("device",) + MODEL + ("model/costs",) + PROTOCOL + RUNTIME + SIMULATOR,
    "emulator": (),
}

# a folder whose files are layers too -> its files' stems (x.h and x.cpp), the lowest first
ORDER = {
    "device": ("clock", "core", "spec", "memory", "storage", "shared_device"),
    "model": ("gguf_model", "hparams", "weights", "shard", "tables", "model", "kv_cache"),
    "model/step": ("stage_plan", "inputs", "graph", "built", "subgraph"),
    "model/run": ("cpu_backend", "host_costs", "pad", "row_reader", "graph_cache", "runner"),
    "model/costs": ("graph_sizes", "layer_costs"),
    # a node's layers (NODE): its clock and log; the evidence; the shard it serves; a value's life; the KV cache chain;
    # computing a step; the coordinator's role it takes over; getting there's things, the request whole, and getting
    # there's rules; the loop
    "protocol/node/base": ("node_clock", "node_log"),
    "protocol/node/membership": ("directory", "contacts", "node_context", "peer_records", "peer_arrivals",
                                 "request_coordinators"),
    "protocol/node/assignment": ("assignment",),
    "protocol/node/values": ("value_store", "lost"),
    "protocol/node/kv_cache": ("stored_checkpoints", "value_wait", "kv_cache_state", "kv_cache_source",
                               "kv_cache_chain", "kv_cache_transfer"),
    "protocol/node/step": ("step_computation", "computing"),
    "protocol/node/request": ("coordinator_role",),
    "protocol/node/delivery": ("transport", "late_receivers", "asked_peers", "checkpoint_replication", "node_request",
                               "pushing_nodes", "own_record", "pushing", "pull_serving", "bulk_pulling", "pull_timing",
                               "pulling", "record_exchange"),
    "protocol/node": ("prompt_admission", "node", "node_records", "node_values", "node_compute", "node_states",
                      "node_checks"),
    "protocol/coordinator": ("node_view", "decisions", "coordinator"),
    "simulator/cluster": ("scheduler", "rng", "fake_model", "fake_network", "simulation_environment", "machine",
                          "fake_storage", "fake_compute", "simulated_cluster", "faults"),
    "simulator/oracle": ("ground_truth", "oracle", "invariants"),
    "simulator": ("options", "run"),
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
