"""A run of real node processes (runtime/), checked bit for bit against the same split in one process
(docs/experiments.md).

  docker exec oldnet uv run -m experiments.run --stages 2 --P 2 --replication 2 --prompt p0 --prompt long0:150
  docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --P 16 --store 5 --nodes 641
  docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # the summary again, nothing run

Faults, in the device's seconds after the requesters start, of a node I or a set (0-3,7): kill:I@T, restart:I@T (its
storage kept, its memory empty), stop:I@T1-T2. Prompts: p0-p3, long0:M (the first M tokens of the first long one), or
a file of token ids. A run passes when every request got the reference's tokens, no node logged WRONG or ended by
itself, every fault happened and every node kept to its budget's chunks in flight; with --stops (the faults leave a
shard no node can serve: survival-odds --draw ... --want infeasible), when every request ends at --timeout with fewer
tokens, each the reference's.

The modules: cli (the options, the references, the plan; main), placement (where the processes run on the threads),
procs (the processes and the run), measure (memory, the nodes' log lines), report (the summary).
"""
from experiments import ROOT

PROG = "experiments.run"
RUN_REF = ROOT / "runs" / "ref" / "runtime"    # the runs' references (cli.references())
RUNS = ROOT / "runs" / "runtime"
BASE_PORT = 7100
# The ports, by endpoint: node i at BASE_PORT + i; its device's coordinator endpoint at that + COORDINATOR_PORT_OFFSET
# (the plan's node and coordinator lines); requester k at BASE_PORT + REQUESTER_PORT_OFFSET + k
COORDINATOR_PORT_OFFSET = 3000
REQUESTER_PORT_OFFSET = 4000
MAX_NODES = 32
MAX_EMULATED = 1124      # processes: nodes and requesters (1120 nodes: the largest run planned)
MIB = 1 << 20


def stage_of(i, stages, P):
    """the stage of node i's home shard (node i's is shard i mod S, S = stages * P)"""
    return (i % (stages * P)) // P
