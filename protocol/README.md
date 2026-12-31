# protocol/

The protocol is called Yith, and this folder is all of it: every rule of the distributed system, and nothing else.

It knows nothing of the model, does no input or output and reads no clock. The time is a parameter, and the interfaces
in `io/` are its only way out. The simulator and the runtime run this same code, each with its own network, compute side
and storage. A node logs nothing itself. Whoever runs it reads its state after each input, as one value (`Node::state`),
and compares two such values to learn what happened (`events_between`).

What the rules are and why they are so is told in [`docs/`](../docs/README.md). This is about how the code is divided, and
where a thing belongs.

There are two kinds of endpoint. A **node** serves one shard of the model and computes requests on it. A **requester**
submits one request and collects its tokens.

## How a node runs

A node has four inputs: a datagram, a wakeup, an answer of the compute side, an answer of the storage. It handles each
in the same way:

1. The input goes to the one unit that keeps what it says. A datagram is split up, and each field goes to its unit.
2. The node goes over its state once and does everything it can do now. It makes its decisions in a fixed order
   (`Node::reconcile`).
3. It asks for what it still lacks.

Nothing remembers "after this arrives, do that". A datagram may be lost, repeated or late, so what a node does next
follows from its state alone, and a lost message is said again.

## The one rule

A node keeps a fixed list of state: the shard it is on and its weights, the logs, the request headers, what it heard of
each other node, what it keeps for others, and so on. Each item has exactly one owner. The units follow from that list.

| Kind | What it is |
|---|---|
| **state** | Owns one item of the list, or a few that change together, and does whatever can be done by reading them alone. Only its own methods write its fields. Others change it by calling one |
| **rule** | Reads several units and concludes one thing. It is a pure function: its parameters are what it reads, all `const`, and it stores nothing |
| **part** | Turns conclusions into actions: the asking side, the providing side, the node's loop |
| **optimization** | Only saves time. It has state and limits of its own and reads the core. The core knows it only as a hook that may be attached |
| **value** | A name, a datagram, an ask. It is no state of the protocol, and anyone may make one |
| **cached result** | Computed from state, and kept only to bound the work of one input (see below) |

Two things follow:

- What a thing reads decides where it belongs. If it is computed from one unit, it is a method or a cache of that unit.
  If it is computed from several, it is a rule, in the last folder among those it reads.
- No class only holds references. A class has state of its own, or else it is a rule, and a rule is a function. A unit
  may keep a reference to a unit that comes before it, `const` if it only reads.

## Folders, the lowest first

`base` ← `io` ← `transport` ← `membership`, `serving` ← `exchange` ← `optimize`, `requester` ← `node`

A folder includes only those before it. `membership` and `serving` do not know each other, `optimize` and `requester` do
not either, and `node` does not include `requester`.

| Folder | Unit | Kind | What it keeps or concludes |
|---|---|---|---|
| `base/` | layout, names, request_steps, bytes, memory, overloaded, reduce, allreduce_load, settings | value | shards and nodes; a request's id and the names of its values; how tokens are divided into steps; shared bytes, and what containers take of the memory; the arithmetic of an all-reduce and what it puts on a node; the times and sizes all nodes go by |
| | formats | value | the bytes of the three values whose content the protocol reads: a stage output, a token, a request |
| | cached | mechanism | cached results |
| | change_list | mechanism | what changed since the node last reconciled its state, a list for each kind of thing |
| | graph | rule | about a request's values, from the layout and the group config alone: who produces one, which shards may hold it, what a step takes and gives, what a node holds by its record |
| | env | value | what stays the same as long as a node lives; built once and read by reference |
| `io/` | network, compute, storage, request_marks | interface | what the protocol asks of each, and what each answers |
| `transport/` | datagram | value | the two kinds of datagram and their bytes; whether what one says is within the layout |
| | pieces | value | how a value is cut into pieces and put together again, with a parity |
| | uplink | state | the pieces a node has queued to send, a queue for each priority |
| `membership/` | candidate_choice | rule | picks one of several candidates that are alike |
| | peer_records | state | for each endpoint: its stamp and echo, what it said of itself and of its lane, the asks it has not answered. Also this endpoint's own incarnation and stamp |
| | liveness | state | when each node was last known alive, and which nodes are failed |
| | placement | cache | who is on which shard, each asker's counterpart, the order in which candidates are tried |
| | roster | state | where each node is said to be, and what its storage holds |
| | membership | part | owns the four above; which node to gossip with next |
| | vacant_shards | state + rule | which spare node goes to a shard with no node on it, and whether this node should leave its own; its match, and the other nodes on its shard as last looked at |
| `serving/` | run_values | state | the values a run holds whole in memory |
| | stored_objects | state | what the storage holds whole and gives in ranges: weights, tables, snapshots of KV caches; and what is being pulled into it |
| | hosted_shard | state | the shard the node is on, and which weights are loaded; which weights and tables its storage is to hold |
| | log | state | for each request and stage, the values its steps took and produced, in the storage |
| | request_headers | state | for each requester, its latest request and the tokens made of it; which request to compute |
| | request_reporter | state | which requests this node reports on, and to whom |
| | lane | state | the lane, its run, the KV cache and the step computed from it, nested by lifetime; replay from the logs. In three files: `lane`, `lane_steps`, `lane_replay` |
| | run_inputs | rule + cache | the names a step lacks, and since when each blocks it |
| | on_demand_values | state | what a run does for others only when asked: it produces partial sums of the head, and gets the tokens that table rows lack |
| `exchange/` | reads_for_peers | state | what is read from storage for others |
| | provider_slots | state | which nodes are asked for background values and extra copies, never more at once than the downlink takes |
| | fetch_table | state | each missing value and how far fetching it is, with the pieces that have arrived |
| | peer_log_progress | cache | how far each node's log of the request is |
| | holders | rule + cache | who holds a value, who will produce it, and whom to ask for it |
| | catch_up | state | while the node is behind with its request: whether the request waits for it, and whom it asks how far they are |
| | missing_values | rule + cache | what the weights, the headers, the logs and the run lack, as one list of values to ask for |
| | local_values | part | where a named value is on this node, and how it is got for a node that asks |
| | kept_ask_table | state | the asks of others whose values are not in memory yet |
| | hooks | interface | what the core asks an optimization, and what it tells it |
| | fetch_target | rule | which node a missing value is asked of now |
| | provider | part | answers each ask, and queues the value on the uplink |
| | fetcher | part | sends each ask that is due, and takes each piece that arrives |
| `optimize/` | kept_asks | optimization | an ask waits at the node that will produce the value: the asks this node leaves with others, and those they leave with it |
| | snapshots | optimization | after which steps a snapshot of a KV cache is taken, which stay in the storage, which one the node pulls and what it asks for to get it |
| `requester/` | requester | state + rule | one request: its number, the tokens received, when it ends |
| `node/` | memory | rule | the most memory the protocol may use on a node: the bounds its units state, added up |
| | state | value | a node's state as whoever runs it reads it, and the events between two such states |
| | node | part | one class in two files: its loop and its decisions (`node.cpp`), what it hears and says (`messages.cpp`) |

`tests/units.tsv` lists what each unit reads and writes of the others, down to the method.

**`exchange/` is above `serving/` and `membership/`.** It matches what this node holds and lacks, which `serving/`
knows, with who else holds it, which `membership/` knows. So it reads both, and neither knows it. It writes into
`serving/` in three ways only:

- a value that has arrived whole is put where its name says: the run's memory, a request header, the storage;
- a value that is produced only when asked for, or table rows that lack a token, are noted as a job
  (`OnDemandValues::record_ask`);
- a value in a log or a header is marked as being read for the node that asks (`start_read`).

What belongs to a run in these units (the asks for the request being computed, the cached progress of other nodes' logs)
is made and dropped together with the run, in one place (`Node::update_request`).

## Decisions

One function judges each decision. The step that cannot be taken back happens in one place only.

| Decision | Judged by | Done only in |
|---|---|---|
| leave to fill a vacant shard | vacant_shards | `HostedShard::move_to_shard`, called by `Node::move_to_shard`, which `Node::start` calls for the first shard |
| which request to compute | request_headers | `Lane::switch_request` |
| drop the KV cache | lane, node | `Lane::drop_kv_cache` |
| make the KV cache from a snapshot | lane | `RequestRun::install_snapshot` |
| take a snapshot | snapshots | `ComputeSide::save_kv_cache`, called by `Snapshots::take_after` |
| drop a snapshot | snapshots | `StoredObjects::drop`, called by `Snapshots::drop_unneeded` |
| drop a request's logs | request_headers | `Logs::drop_logs_through`, through `Log::drop` |
| drop a header | request_headers | `RequestHeaders::drop_header` |
| start over after a storage failure | node | `NodeStorage::wipe_and_restart`, called by `Node::take`, which takes an answer of the storage or the compute side |
| take a number, count a request as accepted, end it | requester | `Requester` |

## Cached results

The work for one input is bounded, whatever the number of nodes or the length of the request. So a result computed from
state is kept, and repaired only where the state changed. There are two forms (`base/cached.h`):

- **Recomputed whole.** The result is kept under a key made of the versions of the units it reads (`CacheKey`). As long
  as the key is the same, nothing is computed again.
- **Repaired in part.** The rule is a pure function, and what is kept is an index. The index changes in one way only: it
  is told *these changed*.

One result is kept in another way: where the search for the first step that a log lacks last ended
(`RequestRun::first_incomplete_step`). It is kept under a key, as in the first form, but the search goes on from there
instead of starting again: a step that it passed stays written while the key is the same.

A node has one list of changes (`ChangeList`, `base/change_list.h`): which nodes' records changed, which values came
into memory or left it, which values began or stopped arriving, which were read from storage. Whoever changes state
notes it there. `Node::reconcile` is the one place that takes the list, each kind at a fixed point.

With `Settings::verify` on, every result kept under a key is computed again and compared each time, and every index is
compared with its rule right after a repair. A difference is written to standard error and stops the process. The unit
gives the rule. Only the mechanism compares and stops (`Verifier`).

## Optimizations

With every optimization off, the core still ends every request with the same tokens as the reference. An optimization
only saves time. It may change an order, which node is asked first, when something is said or left unsaid, and whether
one more piece is sent. It may not change a value, who holds what, an answer that a value is held or not, or a decision.

Each node switches two of them for itself (`Optimizations`):

- **Kept asks.** The node that will produce a value keeps the ask for it. The asker repeats the ask only once per
  refresh interval, and meanwhile looks for the value at other nodes. This decides for the core by a forecast, so it is
  in `optimize/`, behind the two hooks of `exchange/hooks.h`.
- **Parity.** A parity piece follows a group of pieces. This decides nothing. It is a number the uplink is given when
  the node is built: how many pieces one parity covers (0: none is sent). To the core, a piece rebuilt from a parity is
  a piece that arrived late.

A third one, **slicing an all-reduce** (`GroupConfig::allreduce_slices`), is the group's. It changes which values exist,
so all nodes must decide it alike, and it is part of what the graph says a step takes and gives. It is on only if asks
are kept too.

A fourth, **snapshots of the KV cache** (`GroupConfig::snapshot_every`, 0: none), is the group's too: it says which
values exist. After every so many steps the nodes on a shard have their compute side save the KV cache as a named value
in the storage. Every node that the layout has store the shard's weights pulls the latest one with all that installing
it takes: what all nodes of the shard's stage log alike, and the shard's partial sums of the handoff up to it, which go
into its log of that stage. A node that comes to a shard, or comes back,
makes its KV cache from the latest snapshot that its log is whole up to, and replays only the steps after it. One thing
of it is the core's and no optimization: a snapshot is installed only where the stage's log is whole up to its step, in
the values that every node of the stage logs and in the shard's own partial sums, and at the last stage only where the
request's header has the tokens up to it (`RequestRun::install_snapshot`). Without that a node would hold a KV cache
past steps whose values, or tokens, it can neither read nor compute again. All the rest only saves the replay, and is
in `optimize/snapshots`: which steps a snapshot is kept of, when one is taken, who pulls it and when, and when it is
dropped. It is behind no hook. The node calls it where it acts: when a step is done, and in `Node::reconcile` to drop
what is not to stay, to choose the one to pull, and to give the fetcher the values to ask for it. In a group that takes
none, each of these does nothing.

## Where a new thing goes

| To add | Where |
|---|---|
| a state | the unit that owns that item of the node's state |
| something nodes tell each other | a field of the datagram. The unit that owns the state says it and hears it, with one line each way in `node/messages.cpp` |
| a wait | run_inputs or missing_values |
| a decision | a function that judges, one call in `Node::reconcile`, and a row in the table above and in `tests/units.tsv` |
| something computed from state and kept | a pure function for the rule, and one of the two cache forms; inside the unit, if it reads only that unit |
| an optimization | a file in `optimize/`. One node's own is attached to a hook (`exchange/hooks.h`) in the node's constructor, by a switch of its own: off means that nothing is attached and the core's rule holds. The group's is called by the node and keeps the core's state to read only: what it changes, the node hands it at the call |

## The checks

- `tests/units.py` reads from the syntax tree which fields of which class each function touches, and compares that with
  `tests/units.tsv`. Every class belongs to a unit. Only a state's own methods write its fields. A function touches of
  another unit only what its row allows. No class only holds references. Each step that cannot be taken back is in its
  one place. Code that breaks a rule must be listed there as owed, and that list may only shrink.
- `tests/layers.py` checks every include against the order of the folders, and of the units within a folder.
- `tests/scale_bounds.py` checks that the work for a message, an ask or a tick does not grow with the layout.
- `tests/protocol/` has a folder of unit tests for each folder here.
