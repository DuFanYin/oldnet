# A run's record, and its playback

**A node does not report. Its state is a value. Whoever runs the node reads that value after every input, and what changed between two readings is the run's events.**

The simulator and the real processes write these events as lines of one form. Everything that is asked of a run afterwards is answered from the lines: whether it passed, how long each pause and recovery took, and the page that plays the run back. What one process writes is its output, and all the outputs of a run together are the run's record.

This has two consequences. The protocol has no code for being watched, so nothing in it can depend on that. And a simulation and a run of real processes are read by the same programs, so the two can be laid side by side.

## A line

    12.345 node 3: ready shard=5
    13.002 node 3: step_done step=4
    20.000 run: off node=3

A line is a time, who says it, a kind, and what it carries by name. The time is in seconds since the run's origin, which is one for all its processes, so their lines can be put in one order. The form has one writer in C++ (`common/line.h`), and one module that writes and reads it in Python (`common/line.py`). What the kinds and names mean has a version, `events_version`, now 2, which the run's first event carries. The playback refuses a run of another version.

There are three kinds of line. An **event** says that something happened at a time. A **count**, whose kind begins with `counts`, says how much there is or has been so far. Both have this form, and programs read them. Any other line is a sentence for people, and a reader skips it.

## The events

| who writes | events |
|---|---|
| **a node's state changed.** The simulator and the real process derive these by the same function, `events_between`, from two states of the node (`protocol/node/state.h`) | `assigned` (it is on another shard), `pulled` (how many parts of a shard's weights have come into its storage: at the start, at each tenth, at the end), `storage` (which shards' weights and which stages' tables its storage holds), `ready` (its shard's weights are loaded), `request_started` (it computes another request, or none), `dropped` (its KV cache is gone), `step_started`, `step_done`, `installed` (its KV cache was made from a snapshot, in place of a `step_done`), `allreduce_started`, `allreduce_done` |
| **whoever runs the node** | `start` (its process starts, with so many logs and values in its storage), `core` (which step the core turns to, or that it is idle), `restarts` (it wipes its storage and starts again, because the storage failed), `wrong` (a check failed). Real processes only: `loaded` (a shard's weights, their bytes and how long the load took), `kv_cache_lost` (a step could not be done, and the compute side gave up the KV cache) |
| **whoever runs the experiment**: the simulator, or `experiments.run` | First, what the run is: `run` (the layout, the request, the command), `expected` (the tokens that each request must give), `bound` (the longest each part of a recovery may take). Then what is done to it: `off`, `on`, `stop`, `cont`, `cut`, `heal`; in the simulator also `corrupt`, `hang`, `forget`, `unreadable`. Last, how it ended: `problem` (one thing found wrong), `end`; in the simulator also `part` (a part of a recovery, how long it took and was due to take) and `unjudged` (how many parts were not judged, and why) |
| **a requester** | `request` (it begins to ask), `token` (with its value), `done` |

The events that one input made carry one time and come in a fixed order. That is how a reader tells what belongs together: a KV cache dropped by a move, for instance, from one dropped for no reason of the node's own.

A process that starts is compared with the state of no process. So its first events say everything it has, and a reader resets a node at its `start`.

The counts that both write are `counts protocol` (datagrams, pieces, bytes), `counts held` (the requests and KV caches held at that moment), `counts memory` (the most it held), `counts core`, `counts storage` and `counts steps`. A real process adds its loop's and its sockets' (`counts loop`, `counts net`), and has a `counts core` only if it stands for a small device. A node writes its counts every 10 seconds and once more as it ends. A real process that is killed cannot write that last one. What accumulates counts from the start of the process.

## Reading a record

| the run | where its lines are |
|---|---|
| a simulation | the file given with `--events` |
| real processes | the run's directory: `run.log`, which is the experiment's, and a file for each node and each requester |

| the question | the program |
|---|---|
| Did the run pass? Eight rules, a line each | `experiments.record.verdict` |
| The run in one row: the first token, the time of a token, from a fault to the next token, the moves | `experiments.record.table` |
| When did each recovery begin, how long was each of its three parts, and how long from then to the next token? | `experiments.record.recoveries` |
| Where does a step's time go? | `experiments.record.steps` |
| Over a batch of simulations: how many times its due did each part of a recovery take? | `experiments.record.parts` |
| The timeline for the page | `experiments.playback.timeline` |

`parts` takes a directory of events files. Each of the others takes either kind of record, a file of events or a run's directory.

The verdict is a second judge, beside the oracle that watches a simulation from inside ([`simulator.md`](simulator.md)). It knows only what the record says, so it can judge a run of real processes as well, and a rule for which the record lacks something is said to be unknown, not passed.

## The timeline

`experiments.playback.timeline` puts the events of a record in the order of their times. It leaves out the counts, the sentences, and the events that the page does not draw: what a core does from one millisecond to the next, and what a run says of itself for its judges.

Its first line is the run: what the `run` event carries, and what the events come to, which is the kind of run it is (undisturbed, nodes destroyed and nothing else, or other faults and which) and its recoveries, with how long the request stood in each and the longest the run's bound lets it. These are worked out by the same code that `experiments.record.recoveries` and the verdict run, so the page, the table and the judge cannot tell them differently. The text of the prompt and of the answer is added when it is given. The answer is known before the run, because a fault changes when a token comes and never which token.

`experiments.playback.serve` is the playback as a service: it serves the page with the runs that a directory holds, makes each run's timeline when the run is first found, and looks through the directory again whenever the page asks which runs there are, so a run made while it is up is among the choices. `experiments.playback.pack` writes the page and one timeline as a single file, which opens with no server and no network. `experiments.playback.site` writes a directory for any file server: the page, the timelines of many runs, and the list of them from which the page's choices are made.

[`experiments/playback/timeline.md`](../../experiments/playback/timeline.md) has the form of the file, and how the page folds events into the state of the run at a time.

## The page

The page reads a timeline and plays the run again. **It is a playback and not a live view.** Every mark on it follows from the events of a run: nothing is synthetic, and nothing is estimated. Simulations and runs of real processes play in the same page.

It is an instrument for looking at a run, any run, also one that got stuck. It can be paused and dragged back, and every node is drawn. It is plain HTML, CSS and JavaScript, drawn on a canvas (`experiments/playback/page/`), with no framework and no build step, and it fetches nothing but the timelines that lie beside it and their list.

### What is where

| place | what is there |
|---|---|
| top | the clock: play and pause, the run's time, the time it takes to watch at this speed, and the speed. A run opens standing still as its first request is made. At the speed it starts with, FIT, a token goes round the ring in half a second |
| left | the choice of the run, an option at a time: what the run is of (no fault, nodes destroyed, another fault and which); the stages and shards; the prompt's length; the nodes; the percent destroyed, where MAX is the greatest share that leaves a node for each shard; in how many blows; and whether the data is a simulation's or an emulation's. The choices are written in the page and not taken from the runs there are, so every option is always there and can be taken. Where there is no run of what is chosen, the page shows the nearest there is, the simulator's in place of the real processes' first, and says over the request in which choices it differs |
| centre, above | the request: a lamp for the one state it is in (PREFILL, at its prompt; DECODE, at its answer; STALLED; DONE), the prompt, and the answer. The whole answer is there from the start, dim, and a piece lights as the requester gets its token. Without the text, each token is a blank that lights. Under them a line says the run's state in words: what the request does, the part a recovery is in with its numbers, and what else holds |
| centre | the figure. A blow is said beside it as it falls: how many nodes, and what share of them |
| right | the same moment in numbers. The request: its tokens, the time since the last one, the longest pause, where it is, the shards it waits for. A recovery: its three parts (no node on its way, getting weights, catching up), how long the request has stood, and the longest the run's bound lets it stand. The nodes and the shards, each count beside the mark it has in the figure, so the counts are the figure's legend. Last, how many nodes store the shard that the fewest store: at 0, no node could serve it again |
| below | the time axis: over its line a bar for each token, under it the shards that have no node, then each recovery as a band with a color for each part and a line as long as the bound; on it the blows, the other faults by name, and how long each pause was. It can be dragged. Space plays and pauses, and the arrow keys go to the mark before and after |

### The figure

The layout is a ring. A stage is a sector, and the stages go round clockwise in the order a token does: the last stage's token is the first stage's next input. The requester is outside, where the ring closes.

Every mark is a node, and a node is drawn twice. In the **outer ring** it is in its own place, which never changes, beside the nodes that started on the same shard. In the **inner ring** it is in the shard that it serves now. A cell there is a shard, with room for as many nodes as it started with, so what a shard has left can be counted. When a node has gone to serve another shard, its room is an outline and a line joins its two marks. The circle inside the rings is lit while a token is chosen, which takes a part of every shard.

A mark shows three things of a node, and they do not depend on each other.

| what | how it is shown |
|---|---|
| its process | a filled mark: it runs. Dark: it does not. A broken edge: it is stopped for a while |
| its weights | grey. A grey frame while it gets them, filled as far as its storage has them; brighter once they are loaded |
| its steps | green, and green stands for nothing else. It is at a step, and paler the longer the step waits for a sum. A green frame while it catches up, filled as far as it has the steps that its stage is through |

**Rose is what is lacking**: a shard that no node serves, of which only the edge is left once a node is on its way, or while the request waits for the nodes there to catch up; the stage at which the request is stalled; the broken frame of a node whose path is cut; and the frame of a node that the run damaged.

What lights does so at once, and what goes out fades for a short time, except that a process that ends is dark at once. Nothing moves but by the run's events. While the page stands still, the figure is the state at that moment and nothing else.

Pointing at a node or a shard dims the rest. Of a node the page then says what it is doing and which shards it stores, and of a shard how many nodes serve it and how many store its weights. Pressing it holds it: the right column becomes its card, with its own part of the run's whole time as a strip and, of a node, the last things it said.

The address of the page is the shot: which run, from where to where, at what speed, and whether the columns are there (`view=film` leaves the request, the figure and the axis). [`timeline.md`](../../experiments/playback/timeline.md) has its form.

### What the page does not show

- What a node believes of the others. The figure is what is so: a process that ended is dark at once, though the nodes that run act on it only once they have judged it gone.
- Datagrams: who asks whom, and what goes between the shards.
- Whether a node's core computes or waits. A node at a step is green throughout.
- More than one request. When several are under way, the page follows the first that was asked and is not answered.
- Whether the run passed. The verdict says that.
- Anything the events do not say. Where a run did not record something, the page says so in its place.
