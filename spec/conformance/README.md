# spec/conformance/

What checks the code against the integrated model (`../2-decisions/integrated/Integrated.tla`): a table of where each of
its names is in the code, and a run's trace checked against it.

## Where its names are in the code

`code.tsv` gives, for every top-level name of `Integrated.tla`, what it is (an action of the protocol, a
definition the protocol draws, the world's, or the spec's own), where the code has it (a file and a
function, one for each participant that draws it: a node's, a coordinator's) and the transition log's
action it writes. `tests/spec_names.py --logs` checks it as part of `tests/check.sh`: every name of the spec is
in the table and nothing else is, every function it gives is defined where it says, the protocol writes each log
action it gives, and the line of a spec action is written in the functions the table gives for it and nowhere
else. `actions.md` is the table of the actions alone, made of `code.tsv` (`tests/spec_names.py --table`); the same
check says when the two differ.

## Checking a trace

`Trace.tla` checks a run against `Integrated`. Its events are the code's transitions (the transition log's
actions, and the faults the simulator writes), and each must be a step `Integrated` allows from the state the
events before it left, or leave that state as it is. The code is finer than `Integrated` in four ways, and
the trace takes each in the one way that keeps `Integrated`'s rules (the module's head says how):

- a node takes a value, a KV cache or a checkpoint at one moment and uses it later: the read is checked when it
  is taken, and the copy counts as there for the node that took it;
- a step has several all-reduces, and the head's across stages: `Part(q, i)` is made with the step's first
  all-reduce; `Output(g, i)` is the last stage's token and, to the stage's own nodes, any of the step's sums;
  before the last stage, `Handed(g, i)` is what the stage hands on besides the handoff, whose shards' parts
  `HandPart(q, i)` add up to `HandSum(g, i)`;
- a node of a stage before the last hands on, and gives its part of the handoff, as soon as it made them, before
  the step's end: what it hands on is checked as taken after that step;
- judgements are each observer's: `Integrated`'s `status` follows those that act, the coordinator's of a
  node and a node's of the coordinator.

The code also keeps a prompt's chunks for a retention of their own (`retention_chunks`); the trace's retention,
which stands for `Integrated`'s, takes it for the chunks.

`trace.py run TRACE` reads a simulation's trace (`simulator --trace`): its head gives the constants (the
layout, retention, the checkpoint steps, each request's steps), and each request is checked with the
faults while it runs. `trace.py check LOG CFG` checks a log of events with the constants of a world
(`../2-decisions/integrated/worlds/`).
`trace.py gen CFG DEPTH SEED [WANT]` tests the mapping itself: `TraceGen.tla` writes each step of
`Integrated` as the code's events (the values taken before a step, a snapshot before a KV cache is taken, the
judgement that declares a node failed), and TLC's simulation of it gives behaviours, optionally ones that take
the action `WANT`, which `check` must accept; a behaviour with one event changed must be rejected at that
event.
