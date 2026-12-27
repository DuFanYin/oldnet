# protocol/

Every rule of the distributed system, and nothing else. It knows nothing of the model, does no input or output and
reads no clock: the time is a parameter, and the interfaces in `io/` are its only way out. A node writes no line of
its own: whoever runs it reads its state after each input, as one value (`Node::state`), and what happened is the
difference of two. The simulator and the runtime run the same code, each behind its own network, compute side and
storage.

There are two endpoints. A **node** serves one shard of the model and computes requests on it. A **requester** submits
one request and collects its tokens.

## How a node runs

A node has four inputs: a datagram, a tick, an answer of the compute side, an answer of the storage. Each is handled
the same way:

1. The input goes to the one unit that keeps what it tells (each field of a datagram too).
2. The node goes over its state once and does what it can do now, the decisions in a fixed order (`Node::settle`).
3. It asks for what it still lacks.

Nothing remembers "after this arrives, do that". A datagram may be lost, repeated or late, so what a node does next
follows from its state alone, and a lost word is said again.

## The one rule

The boundaries are not chosen from the code. A node keeps a fixed list of state (where it serves, its weights, its
logs, the requests' headers, what it heard of each other node, what it keeps for others), and each item has exactly one
owner.

| Kind | What it is |
|---|---|
| **state** | owns one item of that list, or a few that change together, with whatever can be done by reading it alone. Only its own methods write its fields; others change it by calling one |
| **rule** | reads several units and concludes one thing. A pure function: its parameters are what it reads, all `const`, and it stores nothing |
| **part** | turns conclusions into actions: the asking side, the giving side, the node's loop |
| **value** | a name, a datagram, an ask. No state of the protocol: anyone may make one |
| **cached result** | computed from state and kept only to bound the work of one input (one mechanism, below) |

Two consequences:

- Where a thing belongs follows from what it reads. Computed from one unit, it is that unit's method or cache; from
  several, it is a rule, in the last folder among those it reads.
- No class only holds references. A class has state of its own, or it is a rule, which is a function. A unit may keep a
  reference to a unit that comes before it, `const` when it only reads.

## Folders, the lowest first

`base` ← `io` ← `transport` ← `evidence`, `serving` ← `exchange` ← `requester`, `node`

A folder includes only those before it; `evidence` and `serving` do not know each other. Within a folder the units are
listed the lowest first.

| Folder | Unit | Kind | What it keeps or concludes |
|---|---|---|---|
| `base/` | names, layout, settings, request_steps, reduce, bytes | value | a request's id and the names of its values; shards and nodes; the times and sizes all nodes go by; how tokens are divided into steps; the all-reduce's arithmetic |
| | graph | rule | of a request's values: who makes one, which shards may hold it, what a step takes and gives, what a node holds by its record. From the layout alone |
| | formats | value | the bytes of the three values whose content the protocol reads: a stage's output, a token, a request |
| | cached | mechanism | cached results |
| | env | value | what stays the same as long as a node lives, built once and read by reference |
| `io/` | network, compute, storage, request_marks | interface | what the protocol asks of each and what each answers |
| `transport/` | datagram | value | the two datagrams and their bytes; whether what one says is within the layout |
| | pieces | value | reassembly of bytes that arrive in pieces, with one parity |
| | uplink | state | the pieces a node has queued to send, in three classes |
| `evidence/` | choice | rule | picking one among candidates that are alike |
| | evidence | state | per endpoint: its stamp and echo, what it said of itself and of its lane, the asks it has not answered. This endpoint's own stamp |
| | hearsay | state | when each node was last known alive; which nodes are gone |
| | placement | cache | who is on which shard, each asker's counterpart, the order candidates are tried in |
| | roster | state | where each node is said to be and what its storage holds |
| | vacancies | rule | which spare node goes to a shard with no node on it; whether this node should leave |
| | peers | part | owns the five above; whose turn it is to be met |
| `serving/` | residence | state | the shard, whether its weights are loaded, the weights and tables in storage |
| | log | state | per request and stage, the values its steps took and made, in storage; from which step on it is not filled |
| | headers | state | per requester, its latest request and the tokens made of it; which request to compute |
| | told | state | which requests this node speaks of, and to whom |
| | values | state | the values a run holds whole in memory |
| | run | state | the lane, the run, the KV cache, the step computed from it, nested by lifetime; replay from the logs |
| | needs | rule + cache | the names a step lacks, and since when each holds it up |
| | jobs | state | what a run makes for others when asked: partial sums of the head, table rows |
| `exchange/` | fetch | state | each lacked name and how far its asking is; pieces half arrived |
| | give | state | what others asked for and is not held yet |
| | reads | state | what is read from storage for others |
| | candidates | rule + cache | who holds a value, who is to make it; how far each node's log is |
| | of_run | cache | what is heard of the others about the request a run computes |
| | wants | rule + cache | what the weights, the headers, the logs and a run lack, as one list of asks |
| | whom | rule | of whom a lacked value is asked now |
| | holdings | rule | where a named value is on this node; where an arrived value goes |
| | asking | part | sends each ask that is due; takes each arriving piece |
| | giving | part | answers each ask; queues its value on the uplink |
| `requester/` | requester | state + rule | one request: its number, the tokens received, when it ends |
| `node/` | state | value | a node's state as whoever runs it reads it, and the events between two such states |
| | node | part | one class in two files: the loop and its decisions (`node.cpp`), what it hears and says (`talk.cpp`). Also what its units hold in memory, added up, and what whoever runs or judges it reads of it |

What each unit reads and writes of the others, down to the method, is in `tests/units.tsv`.

**Exchange is over serving.** Its work is matching what this node holds and lacks, which `serving/` knows, with who
else holds it, which `evidence/` knows. So it reads both and neither knows it. It writes into `serving/` in three ways
only, each through one function there:

- a value that has come whole is put where its name says: the run's memory, a header, the storage;
- a value made only when asked for is noted as a job;
- a value in the storage is marked to be read for who asks.

What changes with a run (the asks of the request being computed, what is cached of other nodes' logs for it) is made
and let go of in the same place of the node as the run itself.

## Decisions

A decision is one function that judges. What it does that nothing takes back is done in one place, and the node's pass
over its state calls the decisions in a fixed order.

| Decision | Judged by | Done only in |
|---|---|---|
| leave to fill an empty shard | vacancies | `Residence::moves_to`, called by `Node::leave` and `Node::start` |
| which request to compute | headers | `Lane::tell` |
| drop the KV cache | run | `Lane::drop_kv_cache` |
| drop a log | headers | `Logs::over`, then `Log::drop` |
| drop a header | headers | `Headers::drop_stored` |
| start over after a storage failure | node | `Node::storage_failed` |
| take a number, take a token as received, end | requester | requester |

## Cached results

One input does bounded work, whatever the number of nodes or the length of the request. So what is computed from state
is kept, and repaired only where the state changed. There are two forms and no other (`base/cached.h`):

- **Recomputed whole.** Kept under a key, the versions of the units it reads (`OnChange`). Same key: nothing is redone.
- **Repaired in part.** The rule is a pure function. What is kept is an index with one way in: *these changed*.

There is one list of changes (`Changes`): which peers' words changed, which names came to be held or not, which names'
pieces began or stopped coming, which values were put into a run's memory or read from storage. Whoever changes state
notes it there. When each kind is taken, and by which index, is written once, in `Node::settle`.

With `Settings::verify` on, every keyed result is recomputed and compared each time, and every index is recomputed by
its rule where it was just repaired. A difference is written to standard error and stops the process. The rule is
given by the unit; the comparing and the stopping are the mechanism's alone (`Verifier`).

## Optimizations

The core ends every request with the reference's tokens with every optimization off. An optimization only saves time:
it may change an order, whom to ask first, when a word is said or spared, and one more piece sent. It may not change a
value, who holds what, a "have" or "have not", or a decision.

Two have a switch a node sets for itself (`Switches`): an ask kept by the node that will make the value (said again
once a period only, and the value looked for at other nodes meanwhile), and a parity piece after a run of pieces.
Slicing an all-reduce (`Terms::allreduce_slices`) is the group's: it changes which values exist, so all nodes decide it
alike, and it belongs to the graph's recipes; it is set only where asks are kept as well.

## Where a new thing goes

| To add | Where |
|---|---|
| a state | the unit that owns that item of the node's state |
| a word said between nodes | a field of the datagram; said and heard in the unit that owns the state; one line each way in `node/talk.cpp` |
| a wait | needs, or wants |
| a decision | a function that judges; one call in `Node::settle`; its row in the table above and in `tests/units.tsv` |
| something computed from state and kept | a pure function for the rule and one of the two cache forms; in the unit, if it reads only that unit |
| an optimization | a switch of its own, off meaning the core's rule |

## The checks

- `tests/units.py` reads from the syntax tree which fields of which class each function touches, however deep the
  chain, and holds it against `tests/units.tsv`: every class is a unit's; a state's fields are written by its own
  methods; a function touches of another unit only what its row allows; no class only holds references; each action
  nothing takes back is in its one place. What the code does not meet is listed there as owed, and that list only
  shrinks.
- `tests/layers.py` holds every include to the order of the folders.
- `tests/protocol/` has a folder for each folder here.

## Not as the rule has it yet

- The optimizations are inside the asking and the giving code and in whom, each behind its switch. They are to be one
  file each in a folder of their own, attached through hooks whose default is the core's rule, so that the core reads
  no switch. `tests/units.tsv` already has the row of those hooks; the file does not exist.
- The asking side moves on from where a lane's log is not yet filled (`Lane::fill_on`): a write into `serving/` that is
  none of the three above. It is the one line the units check has as owed.
- The asking side sends through two calls the node hands it (`Asker::Voice`). Through them, by way of the node, it
  changes what was told of the requests, the evidence, the roster and the uplink.
- The two sides of the exchange read `serving/` and `evidence/` directly, wider than the rules above them would need.
  The members are listed in their rows.
- `wants.h` keeps two states beside its rules (`WeightsWanted`, `HeadersWanted`), and the asking side writes them.
- The fetch has functions that only set a field of an ask. The rule that decides the value is in `Asker::ask_for`,
  which is one long function.
- The rules of whom to ask take long lists of parameters: what they read together is a unit that has no name yet.
- needs and jobs reach where the node serves through the lane's public reference, not as a parameter; jobs writes the
  run (`Jobs::asked`).
- The fields of `Asked`, `Fetch`, `Give`, `Lane` and `Residence` are public: that only their own unit writes them is
  held by the units check, not by the language.
