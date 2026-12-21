# When a run passes

A run passes when all of these hold (`Oracle::verify`, `simulator/oracle/`):

- every request is done: its requester has every token, and they are the reference's, the request computed in one place (`simulator/cluster/reference.h`); so is every token a node holds of it;
- nothing logged `WRONG`: the compute side (`simulator/cluster/compute.cpp`) checks that the protocol keeps to the contract of `ComputeSide` (`protocol/io.h`): a step asked of it at its KV cache's position, partial sums and slices that add up, a KV cache restored of the bytes it was packed into, and every KV cache the reference's, bit for bit;
- no node went over its memory (`--mem-mb`; looked at every 100 ms of virtual time, and the node goes off);
- the three properties of the integrated model the oracle watches, below;
- with `--protocol-cost PCT`, the protocol's own work within its bounds ([running.md](running.md#what-a-run-prints)).

## The oracle

The oracle watches the run after each input of a node's process (`Watcher::after`) and judges what the run left at its end. It reads the cluster and never writes it, and it shares no code with the protocol's decisions: it reads what each node says of itself (its record, what it was told), the machines' power and the storages. Three of the integrated model's properties (`spec/integrated/Integrated.tla`) are its checks:

- **NoMove** (`Oracle::moved`). No node leaves its shard, for another shard or for the coordinator's role, with a KV cache of the request ahead of what it leaves behind: the farthest KV cache of the same attempt on another node of the shard, or a checkpoint of the shard in the storage of a node that is up. It counts only while every node believed on the shard is up: one off or stopped for less than a failure timeout is believed on it, and the move is not judged.
- **AtMostOneRecomputeAfterLastFault** (`Oracle::again`). After the last fault, a request is recomputed once at most. A recomputation is an attempt begun, counted once whichever coordinator begins it first. The faults are the run's (`SimulatedCluster::last_fault`: one began or ended) and the judgements the model counts as faults, as the coordinator that begins the attempt makes them: a node it takes as absent, from a failure timeout after it asked it (`DeclareFailed`, or `Misjudge` when the node is up), and a node taking the role over while another holds it (`EarlyTakeOver`).
- **NothingLeft** (`Oracle::let_go`). Once a request is done, every node that takes part (on, and not cut off from every other endpoint for good) keeps nothing of it: not the coordinator's role, not a KV cache on its compute side, not a checkpoint in its storage. It is checked two failure timeouts and four poll periods after the run ends: the coordinator holds its role until every node it believes has echoed the request done, and then lets it go.

## When a run ends

A run ends once every requester has every token (looked at every tick), or at its time limit: `--seconds`, or by default the longest a run may take, generous, from the run's facts (`longest`, `simulator/run.cpp`). That is each request's steps six times over, a step taking its compute on every stage, a trip for each all-reduce it waits at and one for each handoff (the link's delay, its jitter twice, an ask again and two ticks), and the head's; and for each fault, two failure timeouts, a shard loaded (read, and pulled at a fifth of the slower link) and a checkpoint's steps again; counted from the last fault.

A run that ends with a request not done is a problem ("no progress"), and the run says where each request waits (`Oracle::waiting`): its requester's tokens; its coordinators, with the attempt, the low watermark and the completed checkpoint they know of; each shard's nodes with their KV caches; and what the nodes furthest behind, and the coordinators, wait for (`Node::waits`).

`simulator-tests` are the simulator's unit tests (`tests/simulator/`): the simulated network on datagrams sent by hand, with no protocol running (the links' queues, each piece of a value at its own time and lost on its own, at random or in runs, cuts one way and both ways and who reaches whom following them), and the made-up model's digests, which the reference works out without making the bytes, the same as the bytes the compute side makes.
