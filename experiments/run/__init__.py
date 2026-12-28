"""A run of real node processes (runtime/), checked bit for bit against the same split in one process
(model-check --gen).

  docker exec oldnet uv run -m experiments.run --stages 2 --shards-per-stage 2 --replication 2 --prompt p0 \\
      --prompt long0:150
  docker exec -u root oldnet uv run -m experiments.run --emulate duo256m --stages 20 --shards-per-stage 16 \\
      --shards-per-node 32 --nodes 640
  docker exec oldnet uv run -m experiments.run --report runs/runtime/<run>      # the summary again, nothing run

Faults (faults.py), in the device's seconds after the requesters start: a node killed, restarted at once or later
with its storage kept or wiped, stopped for a while; emulated, paths between nodes cut both ways or one way. Prompts:
p0-p3, long0:M (the first M tokens of the first long one), or a file of token ids. A run passes when every request got
the reference's tokens, no check failed at a node, none ended by itself, every fault happened, and the nodes let go of
the requests; with --stops (the faults leave a shard no node can serve, as survival-odds --draw N C K SEED --want
infeasible draws them), when every request ends at --timeout with fewer tokens, each the reference's.

Emulated, every node is the device --emulate names, or some of them another kind (--kind, kinds.py):

  --emulate duo256m --kind old:3,7:slow=2,mem-mb=190 --kind card:5:storage-mbs=80

The modules, in the order a run goes through them (cli, main): what it is asked to be, options (faults and kinds: what
--fault and --kind say; device: the device's lines); what it takes of this host, host (placement: where the processes
run on the threads); what its processes read, plan_file; what the planning says of that, budget; what it is held to,
references; where its processes run, launchers (calibration: the device's costs on this host); the run itself, run, and
what is watched meanwhile, memory and readings (logs: the processes' logs, written and read); what it saw, seen; and the
summary made of that, report. What a process writes for a program, its events and its counts, has one form
(common/line.h), read and, for what the run itself does, written by common.line.
"""
from experiments import ROOT

PROG = "experiments.run"
RUN_REF = ROOT / "runs" / "ref" / "runtime"    # the runs' references (references.py)
RUNS = ROOT / "runs" / "runtime"
BASE_PORT = 7100
# The ports, by endpoint: node i at BASE_PORT + i (the plan's node lines); requester k at BASE_PORT +
# REQUESTER_PORT_OFFSET + k
REQUESTER_PORT_OFFSET = 4000
MAX_NODES = 32
MAX_EMULATED = 1604      # processes: nodes and requesters (1600 nodes: the largest run planned)
MIB = 1 << 20


def stage_of(i: int, stages: int, P: int) -> int:
    """the stage of node i's home shard (node i's is shard i mod S, S = stages * P)"""
    return (i % (stages * P)) // P
