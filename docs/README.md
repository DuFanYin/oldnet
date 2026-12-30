# The design

A language model is far larger than any one node, so it is cut into shards and spread over many. The nodes may be destroyed at any time, most of them at once. The request that is being computed must still complete, with the tokens it would have had if nothing had failed, and as fast as the nodes that are left allow.

Everything in the design follows from one fact and one rule.

- **The fact: a value is fixed by its name.** The computation is deterministic, so the name of a value (which request, which step, which stage or shard) determines every bit of it, whichever node computes it. Any copy serves, computing a value twice does no harm, and there is nothing for nodes to agree on.
- **The rule: a node acts on what it holds.** What it hears of others only tells it whom to ask. That another node has failed is a guess, and a node acts on it only to repair, where a wrong guess costs time and changes no result.

So no node is needed for its role. What a request needs is one copy of each shard's weights in the storage of some surviving node, and as many surviving nodes as there are shards. Every other node is a spare, and any spare can take over any shard.

These documents say how the program does that, for a reader of the code. They give the rules and the reasons. The exact conditions stand in the headers they name, beside the code that applies them. What was measured is not given here. The repository's [`README.md`](../README.md) names the commands that print it.

| document | the question it answers |
|---|---|
| [`model.md`](model.md) | What is computed, what is a value, and why does the request survive when most of the nodes are destroyed? |
| [`values.md`](values.md) | How does a node get a value it lacks from nodes that may be gone, slow or behind? |
| [`membership.md`](membership.md) | How does a node know who is there and where, and how does a shard with no node get one? |
| [`requests.md`](requests.md) | How does a request come in, get its tokens out, and end, with no node in charge of it? |
| [`recovery.md`](recovery.md) | What happens between a failure and the next token, and what does each part of that time consist of? |
| [`optimizations.md`](optimizations.md) | Which plain rule does each optimization replace, and what holds when it is off or wrong? |
| [`experiments.md`](experiments.md) | What do the specifications, the simulation and the emulation each show, and what holds them together? |
| [`code.md`](code.md) | Where in the code is each part of the design? |

Read `model.md` first. The five after it can be read in any order, but `recovery.md` uses the words of the three before it.
