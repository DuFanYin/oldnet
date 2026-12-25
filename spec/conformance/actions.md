# The spec's actions in the code

Each action of `../2-decisions/integrated/Integrated.tla` is one function of each party that takes it. The table below is made of
`code.tsv` (`tests/spec_names.py --table` writes it; the check fails when the two differ).

<!-- the spec's actions, made of spec/conformance/code.tsv: tests/spec_names.py --table -->
| action | what it does | where |
|---|---|---|
| `Answer` | a node that is asked answers with what it says of itself, said after it heard the ask: who asked goes by that, and by nothing it said before | `Node::answer` (`protocol/node.cpp`) |
| `SAnswer` | a node the coordinator asked as it saw a stall answers what its storage holds: the new attempt's start is chosen by that | `Node::answer` (`protocol/node.cpp`) |
| `HearLife` | a node hears another's later life: what that one said in a life before stands no longer | `heard` (`protocol/evidence/evidence.h`) |
| `MakePart` | a node makes its part of an all-reduce of a step: of its input and the sums before it | `Lane::partial_out` (`protocol/serving/run.cpp`) |
| `Finish` | a node finishes a step: its own parts and each all-reduce's sum (held, or added up of the other shards' parts) | `Lane::done` (`protocol/serving/run.cpp`) |
| `Follow` | a node hears of a greater attempt and follows it: it drops its KV cache and its values but the tokens | `Lane::follow` (`protocol/serving/run.cpp`) |
| `TakeStart` | a node of the attempt with no KV cache takes the attempt's start (from storage, another node, or the empty KV cache) | `Lane::take_kv_cache` (`protocol/serving/run_checkpoints.cpp`) |
| `CatchUp` | a node the low watermark left behind takes its shard's KV cache farther on: a checkpoint in its storage, else the KV cache of a node of its shard as that one has it | `Lane::take_kv_cache` (`protocol/serving/run_checkpoints.cpp`) |
| `Save` | a checkpoint is written to a node's storage | `Lane::save` (`protocol/serving/run_checkpoints.cpp`) |
| `CollectToken` | the requester collects a step's token, and every node is told how many it has | `Requester::collect` (`protocol/requester/requester.cpp`) |
| `Advance` | the coordinator raises the completed checkpoint: every shard's is in storage, and its step's token collected | `Coordinator::decide_on` (`protocol/coordinator/coordinator.cpp`) |
| `Recompute` | a shard is stalled: the coordinator starts a new attempt, from the completed checkpoint or the empty KV cache | `Coordinator::decide_on` (`protocol/coordinator/coordinator.cpp`) |
| `Assign` | the coordinator wishes a node that can be spared onto a shard no node serves, and the node goes once it may leave | `Coordinator::assign` (`protocol/coordinator/coordinator.cpp`), `Node::next` (`protocol/node.cpp`) |
| `TakeOver` | a node takes the coordinator's role over, no coordinator heard of | `take_over_ok` (`protocol/evidence/peers.h`), `Node::next` (`protocol/node.cpp`) |
| `EarlyTakeOver` | a misjudged silence: a node takes the role over while a coordinator is up | `take_over_ok` (`protocol/evidence/peers.h`), `Node::next` (`protocol/node.cpp`) |
| `LeaveKept` | a coordinator drops the KV cache it kept as it took the role over, once it may leave its shard | `Node::next` (`protocol/node.cpp`) |
| `StepDown` | a coordinator steps down for one before it in the order | `Node::next` (`protocol/node.cpp`) |
| `PullRequest` | a node that lacks the request pulls it | `Sources::wants` (`protocol/exchange/sources.cpp`) |
<!-- end of the spec's actions -->
