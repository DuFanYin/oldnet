# A run played back

A run's timeline is nothing of its own: it is the events the run's processes wrote, put together in the order of
their times. The page (`page/`) folds them into the run's state at a time and draws that state.

What an event is, and the form of the line a process writes it as, is said where it is written: `common/line.h` (the
form: a time, whose it is, its kind, what it carries by name), `protocol/node/state.h` (a node's events, which are
what changed between two states of it), `simulator/cluster/simulated_cluster.h` and `runtime/` (the events of whoever
runs a node, a requester or the experiment). The simulator and the real processes write the same events of the same
run, by the same code where it is the node's.

## The file

    simulate $ARGS --events run.events && uv run -m experiments.playback.timeline run.events > run.timeline
    uv run -m experiments.playback.timeline runs/runtime/<run> --model weights/<model>.gguf > run.timeline

`experiments.playback.timeline` reads one output or several (the simulator's `--events` file, or what it printed with
`--verbose`; a real run's directory, which is its `run.log` and every process's log), takes the events and leaves the
counts and the sentences, and writes them in the order of their times. Text, UTF-8, a JSON object a line.

The first line is the run: `timeline` (the events' version, `events_version`: 2), and what the run's `run`
event carries: `source` (`simulator` or `processes`), `stages`, `shards_per_stage` (shard q is of stage q /
shards_per_stage), `nodes` (numbered from 0; the requesters' endpoints follow), `shards_per_node` (the most shards a
storage holds at the start), `requests`, `tokens` (a request asks for so many), `chunk` (so many tokens of a prompt are a
step), `command`. To these the program adds:

| key | |
|---|---|
| `prompt` | the request's prompt: how many `tokens` it is and, when given (`--said`, a file of `experiments.playback.request_text`'s; `--model`, of a real run's own prompt and reference), its `text` (of a prompt in the model's chat format, what the user's turn says) and its `answer`, the answer's tokens as text, a piece each. The answer is known before the run (a fault changes when a token comes, never which), so the page shows it all, dim, and lights a piece as the requester has its token |
| `allreduces` | the numbers of the all-reduces that are not a stage's own: the `handoff`, of the stage before, and the `head`, of every shard, which chooses the token |
| `scene` | what the run is of, for the page's choices, worked out of its events: its `name` (`destroyed`: nodes' processes ended and nothing else done to it; `undisturbed`; `faults`: anything else). For `destroyed` the percent of the nodes, `destroyed`, in how many `blows` (processes that end within half a second of a blow's first are of that blow); for `faults` each kind of fault that was done, `faults`, by the simulator's names for them (`restart`, `wipe`, `stop`, `freeze`, `cut`, `oneway`, `unread`, `corrupt`, `hang`, `forget`) and `requester` for anything done to a requester |
| `recoveries` | the run's recoveries, as `experiments.record.recoveries` tells them of the run's record: each a list of `[t, part]`, the part it is in from `t` on (0: a shard has no node and none is on its way to one that has none; 1: a node is on its way, pulling or loading the weights; 2: every shard has a node, and some catch up with their stage), the last with part -1 if the recovery ended |
| `stalls` | of each recovery, in the same order, its stalls one after another: `[since, until, limit]`, from when the request lost something or last went on until it next went on (`null`: the record ends first), and the longest the run's bound lets it stand there, as `experiments.record.verdict` holds the run to it (`null`: no bound holds, as while a path is cut or a process stopped, or the run gives none) |
| `title`, `version` | a line for the page's head, and the code's commit, when given |

Every line after it is an event: `t`, its time in seconds since the run's origin; `e`, its kind; `node`, when a node
said it of itself; and what it carries, under the names the process wrote.

Whether the run passed is not the timeline's to say: `uv run -m experiments.record.verdict` holds the run's record to
its rules, and `uv run -m experiments.record.recoveries` says each recovery in a line.

## The fold

`page/timeline.js` folds the events into the state of the run at a time, for the page to draw. It works nothing out
that the events do not say, and the run's recoveries it takes as the first line gives them.

A node, from its events:

| event | the node |
|---|---|
| `start` | its process runs, and has nothing of one before: no shard, an empty storage, no request. Every event of its after this is a change from that state, so a process that starts with an empty storage says no `storage` |
| `off` (the experiment's, of the node) | its process has ended |
| `corrupt`, `hang`, `forget`, `unreadable` (the experiment's, of the node) | the run damaged it: its mark says so until its process starts again |
| `assigned` | it is on that shard, and not ready |
| `ready` | it has the shard's weights loaded |
| `storage` | its storage holds these shards' weights |
| `pulled` | it has so many of so many parts of that shard's weights in its storage |
| `request_started` | its lane computes that requester's request |
| `step_started`, `step_done` | it is at that step from `step_started` until `step_done` (or until `dropped`, another `request_started`, `assigned`, `off`: the step was cut short); its KV cache includes the step from `step_done` on |
| `allreduce_started`, `allreduce_done` | the step has given its partial sum of that all-reduce, and waits until it has the sum, or is over |
| `installed` | its KV cache was made from a snapshot, and includes the steps up to this one |
| `dropped` | it has no KV cache of the request that it still computes |
| `stop`, `cont` (the experiment's) | its process is stopped, and serves nobody until it goes on; with `frozen`, its kernel is stopped with it |

The timeline leaves out what the page does not draw: what a node's core does, a millisecond at a time (`core`), and what
the run says of itself for whoever judges it (`expected`, `bound`, `problem`, `part`, `unjudged`).

The experiment's `on` is a mark of what was done; the node's own `start` is what the fold takes. `cut` and `heal`
are the cuts of the network that hold now. `request`, `token` and `done` are a requester's, and an `off`, `stop` or
`cont` that names a requester is of its process.

What follows from these is not in a timeline; the fold derives it:

- a node serves its shard when it runs, is ready and is not stopped; a shard with none has no node;
- a stage is through a step once each of its shards has a node whose KV cache includes it, for the request told of (the
  first asked and not answered, or the last when all are);
- a node catches up when it began on its shard with no KV cache after its stage had gone on, until it is level with
  the stage: it has so many of the steps the stage is through;
- the request is at the earliest of its steps that has come to a stage and that the stage is not through. There it needs
  something of some shards: of the stage's own, that they are through the step before; of the stage before, when all
  the step's nodes wait for its handoff; of every shard, when they wait for the token to be chosen. The request is
  stalled while one of those shards has no node, or none that is so far; else it is at its prompt (`prefill`) until its
  first token, and then at its answer (`decode`), until it is `done`. No time says which: a late stage is no stall.

A timeline of another version is refused: it is made again of the run's record.

Going back in time folds again from a state kept every 4,096 events, not from the start.

`page/view.js` makes of that state the one moment that every part of the page reads: what each node is (one kind of
thing at a moment: not running, stopped, getting its weights, catching up, at a step, waiting for a sum, serving), how
many there are of each, the part a recovery is in and the stall the request is in. The parts draw the view and decide
nothing themselves, so the figure, the numbers and the words cannot say different things of one moment.

`tests/experiments/playback/page_test.js` tests the fold, the view, the words and the choices with node, and runs the
whole page over a timeline with nothing to draw on; `tests/experiments/playback/test_page.py` gives it a simulated
run's.

## The page

Plain HTML, CSS and JavaScript, drawn on a canvas; no framework, no build, nothing fetched from outside.

    uv run -m experiments.playback.serve runs/
    uv run -m experiments.playback.pack run.timeline -o run.html
    uv run -m experiments.playback.site out/ run.events runs/runtime/<run> run.timeline ...

`pack` writes the page and a timeline as one HTML file that opens with no server and no network. `site` writes a
directory for a file server: the page, the runs' timelines, compressed (`.timeline.gz`: the page reads either), and
the list of them the page's choices are made of (a run is chosen by what it is of, an option at a time). To put other runs in place of those a page offers is the same
command again, on the same directory, with the runs' own outputs: it makes their timelines, and replaces the directory
whole.

    uv run -m experiments.playback.site out/ --version $(git rev-parse HEAD) --said request_text.json \
        --model weights/<model>.gguf -- *.events runs/runtime/<run> ...

The page has a file for each part, and `page/main.js` puts them together: every frame it makes the moment's view and gives
it to each part.

| file | the part |
|---|---|
| `timeline.js`, `view.js` | the fold, and the moment as the parts read it |
| `figure.js` | the ring |
| `telling.js`, `words.js` | the request over the ring (its lamp, its prompt, its answer as it comes), and under it the line that says the run's state in words |
| `numbers.js` | the same moment in numbers, on the right: the ring's legend |
| `card.js` | a node or a shard looked at alone: what the pointer is on, and the card of what was pressed |
| `axis.js` | the run's whole time |
| `catalog.js`, `choices.js` | what can be chosen and which run is shown for it, and the column that shows it |
| `clock.js` | what plays the run: its time, PLAY, the speed |
| `dom.js`, `page.css` | what the parts draw with, and every color |

`figure.js` draws the layout as a ring, a stage a sector, in the order a token goes round; every mark in it is a
node, drawn twice and the same both times: outside in its place, which never changes, and inside in the shard it is
on now, a cell a shard, with a line between the two when it went to serve another. What a mark shows is said at the top
of that file: a node's process by its fill and its edge, its weights in grey, its steps in green, what is lacking in
rose. What lights does so at once, and what goes out fades for one short time; nothing moves but by the run's events,
and a figure that stands is the state at that moment alone. The requester is outside, where the ring closes, on the
right.

`catalog.js` has the choices written in it: a run with nothing done to it, nodes destroyed, or another fault and
which; the prompt's length; how many nodes a shard has; the share destroyed and in how many blows; a simulation or the
real processes. Every choice and every option is on the page whatever runs the directory offers, and every option can
be taken: what is chosen is what a run is to be of, a value for each choice, not a run. The page shows the run of
that. Where there is none it shows the nearest there is, and says over the request in which choices that run is not
what was chosen. Nearest keeps the earlier choices before the later ones, and whose data it is comes last: so the real
processes' run is shown when there is one, else the simulator's of the same thing, else a run of something else. An
option there is no run of is drawn paler. The greatest share destroyed, MAX, leaves a node for each shard, by the
layout. Every run given can be come to by the choices.

`words.js` says the moment in a line: what the request does, the part a recovery is in with its numbers, and what
else holds. It says what the view has and nothing of why. A blow is in the line until a node moves or a token comes.

The address is the shot. `#run=<file>&t=<seconds>` opens that run at that time; `to=` stops it there, `x=` sets the
speed, `play=1` plays at once, and `view=film` leaves the request, the figure and the axis with nothing to choose. The
page writes its own address as it is changed. For filming a frame at a time the page has `Playback.frame(t, dt)`,
which draws the run's moment `t` as `dt` seconds after the frame before.

Every color is in `page.css`.
