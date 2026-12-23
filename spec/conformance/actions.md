# The spec's actions in the code

Each action of `../2-decisions/integrated/Integrated.tla` is one function of each party that takes it. The table below is made of
`code.tsv` (`tests/spec_names.py --table` writes it; the check fails when the two differ).

<!-- the spec's actions, made of spec/conformance/code.tsv: tests/spec_names.py --table -->
| action | what it does | where |
|---|---|---|
| `MakePart` | a node makes its part of an all-reduce of a step: of its input and the sums before it | `Node::partial_out` (`protocol/node_run.cpp`) |
| `Finish` | a node finishes a step: its own parts and each all-reduce's sum (held, or added up of the other shards' parts) | `Node::done` (`protocol/node_run.cpp`) |
| `Follow` | a node hears of a greater attempt and follows it: it drops its KV cache and its values but the tokens | `Node::follow` (`protocol/node_run.cpp`) |
| `TakeStart` | a node of the attempt with no KV cache takes the attempt's start (from storage, another node, or the empty KV cache) | `Node::take_kv_cache` (`protocol/node_checkpoints.cpp`) |
| `CatchUp` | a node the low watermark left behind takes its shard's KV cache farther on: a checkpoint in its storage, else the KV cache of a node of its shard as that one has it | `Node::take_kv_cache` (`protocol/node_checkpoints.cpp`) |
| `Save` | a checkpoint is written to a node's storage | `Node::save` (`protocol/node_checkpoints.cpp`) |
| `CollectToken` | the requester collects a step's token, and every node is told how many it has | `Requester::collect` (`protocol/requester.cpp`) |
| `Advance` | the coordinator raises the completed checkpoint: every shard's is in storage, and its step's token collected | `Role::decide_on` (`protocol/role.cpp`) |
| `Recompute` | a shard is stalled: the coordinator starts a new attempt, from the completed checkpoint or the empty KV cache | `Role::decide_on` (`protocol/role.cpp`) |
| `Assign` | the coordinator wishes a node that can be spared onto a shard no node serves, and the node goes once it may leave | `Role::assign` (`protocol/role.cpp`), `Node::next` (`protocol/node.cpp`) |
| `TakeOver` | a node takes the coordinator's role over, no coordinator heard of | `Node::take_over_ok` (`protocol/node.cpp`), `Node::next` (`protocol/node.cpp`) |
| `EarlyTakeOver` | a misjudged silence: a node takes the role over while a coordinator is up | `Node::take_over_ok` (`protocol/node.cpp`), `Node::next` (`protocol/node.cpp`) |
| `LeaveKept` | a coordinator drops the KV cache it kept as it took the role over, once it may leave its shard | `Node::next` (`protocol/node.cpp`) |
| `StepDown` | a coordinator steps down for one before it in the order | `Node::next` (`protocol/node.cpp`) |
| `PullRequest` | a node that lacks the request pulls it | `Node::wants` (`protocol/node_fetch.cpp`) |
<!-- end of the spec's actions -->
