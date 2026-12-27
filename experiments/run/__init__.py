"""A run of real node processes (runtime/), checked bit for bit against the same split in one process
(docs/experiments.md).

  docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --prompt p0 \\
      --prompt long0:150
  docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --shards-per-stage 16 \\
      --shards-per-node 8 --nodes 640
  docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # the summary again, nothing run

Faults (faults.py), in the device's seconds after the requesters start: a node killed, started again at once or later
with its storage kept or emptied, stopped for a while; emulated, paths between nodes cut both ways or one way. Prompts:
p0-p3, long0:M (the first M tokens of the first long one), or a file of token ids. A run passes when every request got
the reference's tokens, no check failed at a node, none ended by itself, every fault happened; with --stops (the faults
leave a shard no node can serve: survival-odds --draw ... --want
infeasible), when every request ends at --timeout with fewer tokens, each the reference's.

Emulated, every node is the device --emulate names, or some of them another kind (--kind, kinds.py):

  --emulate duo256m --kind old:3,7:slow=2,mem-mb=190 --kind card:5:storage-mbs=80

The modules: cli (the options, the references, the plan; main), placement (where the processes run on the threads),
faults (what --fault says), kinds (what --kind says), procs (the processes and the run), measure (memory, the nodes'
log lines), report (the summary). What a process writes for a program, its events and its counts, has one form
(device/line.h), read and, for what the run itself does, written by experiments.line.
"""
from experiments import ROOT

PROG = "experiments.run"
RUN_REF = ROOT / "runs" / "ref" / "runtime"    # the runs' references (cli.references())
RUNS = ROOT / "runs" / "runtime"
BASE_PORT = 7100
# The ports, by endpoint: node i at BASE_PORT + i (the plan's node lines); requester k at BASE_PORT +
# REQUESTER_PORT_OFFSET + k
REQUESTER_PORT_OFFSET = 4000
MAX_NODES = 32
MAX_EMULATED = 1124      # processes: nodes and requesters (1120 nodes: the largest run planned)
MIB = 1 << 20


def stage_of(i, stages, P):
    """the stage of node i's home shard (node i's is shard i mod S, S = stages * P)"""
    return (i % (stages * P)) // P
