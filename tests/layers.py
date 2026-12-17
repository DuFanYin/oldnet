"""Each folder of the C++ includes only the folders under it, so that the folders are the system's layers.

  tests/layers.py    exit 0 if every #include "a/b.h" of the repository's C++ is an edge MAY allows; else each one
                     that is not, and exit 1

The layers: base/ under everything; model/ (the model on one node) and protocol/ (the rules of many nodes) know
nothing of each other; runtime/ (real processes) and simulator/ (one process) run them; tools/ and tests/ use them.
model/ is in four layers, each on those before it: its root holds the model and what a node holds of it, model/graph/
a step's mathematics, model/run/ the running of a step, model/cost/ what it costs; and the files of each are layers in
an order (ORDER): a file includes its own header and those of the files before it in its folder.
In protocol/, its root holds what a run's nodes, clients and requesters share (the layout, the settings, the messages
on the wire, the order of succession, the tokens collected); protocol/node/ is a node, protocol/client/ a request's
client and protocol/requester/ its requester, which talk only by messages: none includes another's files, and the
shared ones include none. protocol/device/ is what a device holds besides its node, the clients (ClientRoles): it is
on protocol/client/, and a node asks it only through the root's ClientRoleHost. The files of each are layers in an
order: a node's own things under a request's (its things, each group reading those before it, and NodeRequest that
holds them), then the node's things that read every request, the rules (Pushing, PullServing, Pulling) and the core
(Node, its node.h and node_*.cpp), which no rule includes; a client's view of the nodes, its two decisions, then the
client itself. runtime/ is alike: its root holds what every process of a run needs (sockets, the loop, the endpoint,
the plan) and uses only the protocol's shared files; runtime/node/ is a node's process (its device: the node and the
clients it holds), on the model and a node's protocol, runtime/requester/ a requester's, which knows nothing of the
model nor of a node. simulator/ is in three layers: its root the world (the hosts, their devices,
the network), simulator/judge/ the judge of a run, which reads a world, simulator/runs/ what builds and runs them;
the files of each are layers in an order too. A file is in the deepest folder of MAY it is under;
a folder includes its own files; an include that is not a file of the repository (ggml.h) is not looked at.
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = ("model", "model/graph", "model/run", "model/cost")
PROTOCOL = ("protocol", "protocol/node", "protocol/client", "protocol/requester", "protocol/device")
RUNTIME = ("runtime", "runtime/node", "runtime/requester")
SIMULATOR = ("simulator", "simulator/judge", "simulator/runs")

# a folder -> the folders it may include besides its own
MAY = {
    "base": (),
    "model": ("base",),
    "model/graph": ("base", "model"),
    "model/run": ("base", "model", "model/graph"),
    "model/cost": ("base", "model", "model/graph", "model/run"),
    "protocol": ("base",),
    "protocol/node": ("base", "protocol"),
    "protocol/client": ("base", "protocol"),
    "protocol/requester": ("base", "protocol"),
    "protocol/device": ("base", "protocol", "protocol/client"),
    "simulator": ("base",) + PROTOCOL,
    "simulator/judge": ("base", "simulator") + PROTOCOL,
    "simulator/runs": ("base", "simulator", "simulator/judge") + PROTOCOL,
    "runtime": ("base", "protocol"),
    "runtime/node": ("base",) + MODEL + ("protocol", "protocol/node", "protocol/client", "protocol/device", "runtime"),
    "runtime/requester": ("base", "protocol", "protocol/requester", "runtime"),
    "tools": ("base",) + MODEL + PROTOCOL + RUNTIME + SIMULATOR,
    "tests": ("base", "tools") + MODEL + PROTOCOL + RUNTIME + SIMULATOR,
    "src/emulator": (),
}

# a folder whose files are layers too -> its files' stems (x.h and x.cpp), the lowest first
ORDER = {
    "model": ("gguf_model", "hparams", "weights", "model_shard", "tables", "model", "stage_plan"),
    "model/graph": ("inputs", "graph", "built", "subgraph"),
    "model/run": ("cpu_backend", "pad", "row_reader", "graph_cache", "runner"),
    "model/cost": ("graph_sizes", "budget"),
    "protocol/node": ("value_roles", "node_clock", "node_log", "directory", "transport", "stored_checkpoints",
                      "node_facts",
                      "value_wait", "peer_progress", "kept_values", "step_computation", "state_recovery",
                      "request_clients", "node_request", "membership", "prompt_admission",
                      "pushing", "pull_serving", "bulk_pulling", "pulling",
                      "node", "node_records", "node_values", "node_compute", "node_states"),
    "protocol/client": ("node_view", "decisions", "client"),
    "simulator": ("scheduler", "rng", "fake_model", "fake_network", "world_environment", "fake_storage",
                  "fake_compute", "world"),
    "simulator/judge": ("facts", "judge", "invariants"),
    "simulator/runs": ("simulate", "options", "faults", "run", "suite", "random", "odds", "net_check", "judge_check",
                       "main"),
}


def folder(path):
    """The deepest folder of MAY that a path from the repository's root is under (None: none)."""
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
    tops = sorted({f.split("/")[0] if f != "src/emulator" else f for f in MAY})
    for top in tops:
        for p in sorted((ROOT / top).rglob("*")):
            if p.suffix not in (".h", ".cpp", ".c") or not p.is_file():
                continue
            src = p.relative_to(ROOT).as_posix()
            mine = folder(src)
            for k, line in enumerate(p.read_text(errors="replace").split("\n"), 1):
                m = re.match(r'\s*#\s*include\s+"([^"]+)"', line)
                if not m or not (ROOT / m.group(1)).is_file():
                    continue
                n += 1
                to = folder(m.group(1))
                if to != mine and to not in MAY[mine]:
                    bad.append(f"{src}:{k}: {mine}/ includes {m.group(1)} ({to}/)")
                elif to == mine and mine in ORDER and (why := misplaced(src, mine, m.group(1))):
                    bad.append(f"{src}:{k}: {why}")
    for b in bad:
        print(b)
    print(f"layers: {n} includes; {len(bad)} across the layers" if bad else
          f"layers: {n} includes, each along the layers")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
