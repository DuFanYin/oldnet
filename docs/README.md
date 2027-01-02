# The documents

A language model is far larger than any one node, so it is cut into shards and spread over many. Any of the nodes may be destroyed at any time, many of them at once. The request that is being computed must still complete, with the tokens it would have had if nothing had failed.

Everything in the design follows from one fact and one rule.

- **The fact: a value is fixed by its name.** The computation is deterministic, so the name of a value (which request, which step, which stage or shard) determines every bit of it, whichever node computes it. Any copy serves, computing a value twice does no harm, and there is nothing for nodes to agree on.
- **The rule: a node acts on what it holds.** What it hears of others only tells it whom to ask. That another node has failed is a guess, and a node acts on it only to repair, where a wrong guess costs time and changes no result.

So no node is needed for its role. What a request needs is one copy of each shard's weights in the storage of some surviving node, and as many surviving nodes as there are shards. Every other node is a spare, and any spare can take over any shard.

The documents give the rules and the reasons. The exact conditions stand in the code they name. What was measured is not written in them: each number comes out of a command, and [`running.md`](running.md) says which. The one exception is the article, [`articles/oldnet.md`](articles/oldnet.md) (in Chinese, [`articles/oldnet.zh.md`](articles/oldnet.zh.md)), which tells the whole of it in one piece and gives the numbers as they were when it was written.

## What to read

Read `protocol/model.md` first. The rest of `protocol/` can be read in any order, but `recovery.md` uses the words of `values.md`, `membership.md` and `requests.md`. In `verification/`, begin with `overview.md`. `design/` holds the argument behind the protocol and is read in the order of the table: the claim, the choices, the rules, the proof.

| document | the question it answers |
|---|---|
| **`protocol/`: Yith, its rules and the reasons for them** | |
| [`model.md`](protocol/model.md) | What is computed, what is a value, and why does a request survive the loss of every spare? |
| [`values.md`](protocol/values.md) | How does a node get a value it lacks from nodes that may be gone, slow or behind? |
| [`membership.md`](protocol/membership.md) | How does a node know who is there and where, and how does a shard with no node get one? |
| [`requests.md`](protocol/requests.md) | How does a request come in, get its tokens out, and end, with no node in charge of it? |
| [`recovery.md`](protocol/recovery.md) | What happens between a failure and the next token, and what does each part of that time consist of? |
| [`optimizations.md`](protocol/optimizations.md) | Which plain rule does each optimization replace, and what holds when it is off or wrong? |
| **`verification/`: how it is known to work** | |
| [`overview.md`](verification/overview.md) | What does each of the four ways of checking show, what can it not show, and what ties them together? |
| [`simulator.md`](verification/simulator.md) | How is a whole network run in one process, what in it is made up, and how is a run judged? |
| [`emulator.md`](verification/emulator.md) | How is one host made into many small machines, and what does a run of real processes show? |
| [`playback.md`](verification/playback.md) | What does a run write, what reads it, and what does the page that plays it back show? |
| **`design/`: what is claimed, and why the design is this one** | |
| [`thesis.md`](design/thesis.md) | What exactly is claimed, under which premises, and what is not claimed? |
| [`choices.md`](design/choices.md) | Which nine choices give the design its shape, and what does each cost? |
| [`rules.md`](design/rules.md) | What must the protocol do: the principle, what a node may conclude about others, who decides what, and what is guaranteed? |
| [`proof.md`](design/proof.md) | Why is the bound necessary, why does a feasible world complete the request, and what is left unproved? |
| [`formulas.md`](design/formulas.md) | What should survival, time, memory and recovery come to, worked out before anything is run, and what has each formula been checked against? |
| **To use it, and to read the code** | |
| [`running.md`](running.md) | How is it set up and run, and which command prints which number? |
| [`code.md`](code.md) | Where in the code is each part of the design? |

Three more stand beside the code they are about.

| document | what it has |
|---|---|
| [`protocol/README.md`](../protocol/README.md) | how the protocol's code is divided: every unit, where each decision is made, and where a new thing belongs |
| [`spec/README.md`](../spec/README.md) | the TLA+ models: what each checks, what it takes for granted, what checking them found, and how to run them |
| [`experiments/playback/timeline.md`](../experiments/playback/timeline.md) | the file that the playback page reads, and how the page folds events into the state of a run |
