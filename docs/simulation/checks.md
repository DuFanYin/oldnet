# When a run passes

A run passes when all of these hold (`Oracle::verify`, `simulator/oracle/`):

- every request is done: its requester has every token, and they are the reference's, the request computed in one place (`simulator/cluster/reference.h`); so is every token a node holds of it;
- nothing logged `WRONG`: the compute side (`simulator/cluster/compute.cpp`) checks that the protocol keeps to the contract of `ComputeSide` (`protocol/io.h`): a step asked of it at its KV cache's position, partial sums and slices that add up, a KV cache restored of the bytes it was packed into, and every KV cache the reference's, bit for bit;
- no node went over its memory (`--mem-mb`; looked at every 100 ms of virtual time, and the node goes off);
- the three properties of the integrated model the oracle watches, and what it judges by the facts of the cluster, below;
- with `--protocol-cost PCT`, the protocol's own work within its bounds ([running.md](running.md#what-a-run-prints)).

## The oracle

The oracle watches the run after each input of a node's process (`Watcher::after`) and once a second (`Watcher::second`), and judges what the run left at its end. It reads the cluster and never writes it: a run is the same with it and without. Three of the integrated model's properties (`spec/integrated/Integrated.tla`) are its checks:

- **NoMove** (`Oracle::moved`). No node leaves its shard, for another shard or for the coordinator's role, with a KV cache of the request ahead of what it leaves behind: the farthest KV cache of the same attempt on another node of the shard, or a checkpoint of the shard in the storage of a node that is up. It counts only while every node believed on the shard is up: one off or stopped for less than a failure timeout is believed on it, and the move is not judged.
- **AtMostOneRecomputeAfterLastFault** (`Oracle::again`). After the last fault, a request is recomputed once at most. A recomputation is an attempt begun, counted once whichever coordinator begins it first. The faults are the run's (`SimulatedCluster::last_fault`: one began or ended) and the judgements the model counts as faults, as the coordinator that begins the attempt makes them: a node it takes as absent, from a failure timeout after it asked it (`DeclareFailed`, or `Misjudge` when the node is up), and a node taking the role over while another holds it (`EarlyTakeOver`).
- **NothingLeft** (`Oracle::let_go`). Once a request is done, every node that takes part (on, and not cut off from every other endpoint for good) keeps nothing of it: not its run, not a KV cache on its compute side, not a checkpoint in its storage. It is checked two failure timeouts and four poll periods after the run ends: the coordinator's polls tell every node.

### By the facts

The rest is judged by what is true of the cluster (`GroundTruth`, `simulator/oracle/ground_truth.h`): which nodes run and compute on which shard, how far each KV cache is on its compute side, which values a node's memory has, which checkpoints the storages have, who reaches whom. It takes none of the protocol's judgments. What follows from the facts is how far a request can get (`GroundTruth::reach`): a node with the KV cache after step i − 1 makes step i if it can have the step's input and, for each all-reduce, its sum or every shard's part, held by a node it reaches or made by one that makes the step with it; what it makes is there for the others from then on; a KV cache is taken from a checkpoint within reach. Repeated until nothing is new, it says for each shard the farthest step, whether the last stage gets to the last one, and if not, the value that no node of the first shard to stop can have.

- **Needless** (`Oracle::needless`). As a recomputation begins, the attempt it ends could have gone on to its last step, a node given to each shard that has none. It is a problem unless a fault began or ended within a failure timeout and two poll periods: what the coordinator had heard may be of before it. The result line counts every one (`needless`).
- **Stuck** (`Oracle::stuck`), looked at every second: a request that cannot go on and is not computed again, nor given the node it lacks, for longer than finding, pulling and loading a shard take (`GroundTruth::repaired_by`); one that can go on and no node of which goes a step further for longer than finding a node gone, asking again at the longest wait, a KV cache's way and a step take (`GroundTruth::going_by`): the oracle says which node can make which step, and what that node waits for; one that waits while a lane is free. Not on a layout of more than 64 shards.
- **Untrue** (`Oracle::untrue`). Every decision is made of what the nodes' records say they hold (`Graph::holds`). After each input that changes a node's record, each value the record says it holds is looked for in its memory, each checkpoint in its storage.
- **Idle** (`Oracle::idle`), every second: a node whose memory has its next step's input, which may compute it, and does not.

It judges itself too (`Oracle::disagree`): a recomputation of a run's only request is judged a second time by the run made again from its start, where that recomputation and any after are not begun (`attempts_most`) and no fault comes after it: the request is done, or stops. The two must agree.

## When a run ends

A run ends once every requester has every token (looked at every tick), or at its time limit: `--seconds`, or by default the longest a run may take, generous, from the run's facts (`longest`, `simulator/run.cpp`). That is each request's steps six times over, a step taking its compute on every stage, a trip for each all-reduce it waits at and one for each handoff (the link's delay, its jitter twice, an ask again and two ticks), and the head's; and for each fault, two failure timeouts, a shard loaded (read, and pulled at a fifth of the slower link) and a checkpoint's steps again; counted from the last fault.

A run that ends with a request not done is a problem ("no progress"), and the run says where each request waits (`Oracle::waiting`): its requester's tokens; its coordinators, with the attempt, the low watermark and the completed checkpoint they know of; each shard's nodes with their KV caches; and what the nodes furthest behind, and the coordinators, wait for (`Node::waits`).

`simulator-tests` are the simulator's unit tests (`tests/simulator/`): what the oracle takes for true, on a run stopped in its midst, whole and with a shard's nodes gone; the simulated network on datagrams sent by hand, with no protocol running (the links' queues, each piece of a value at its own time and lost on its own, at random or in runs, cuts one way and both ways and who reaches whom following them), and the made-up model's digests, which the reference works out without making the bytes, the same as the bytes the compute side makes.
