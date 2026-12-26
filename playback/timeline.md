# A run's timeline

What a run says for the page that plays it back (`page/`): the things that happened in it, one a line, in the
order of their times. The simulator and the real processes are to say the same timeline of the same run, so it
holds only what both can say:

- what the experiment did to a node: stopped it, started it again;
- what a node said of itself: the lines the protocol logs, which are the same code in both;
- what the requester got: its tokens.

What only an observer of the whole run knows (a value no node holds any more, whether the nodes left can still
answer) is not in it. And what follows from these is not said either: that a shard has no node is the page's to
work out from the nodes' events, so the two sources cannot differ in it.

The quantities are the protocol's own (a node runs or not, the shard it is on, who holds the coordinator's role,
a request's lane, its tokens), not the code's variables: a change of how the protocol recovers changes the events
tokens), not the code's variables.

## The file

Text, UTF-8, a JSON object a line. The first line is the run; each line after it is an event, with `t`, its time
in seconds since the run's origin, and `e`, its kind; the times do not go down.

### The run

| key | |
|---|---|
| `timeline` | the format's version: 1 |
| `source` | `simulator`, `processes`, or `made-up` (no run's: `made_up.py`) |
| `stages`, `shards_per_stage` | the layout: shard q is of stage q / shards_per_stage |
| `nodes` | how many nodes there are; they are numbered from 0 |
| `tokens` | how many tokens a request asks for, when the run says (else absent) |
| `command`, `version` | the run's arguments and the code's commit, when known |
| `store`, `chunk` | how many shards a node stores at most and how many tokens of a prompt go at once, when known; else the page takes them of `command` (`--store`, `chunk_len`), and with neither says nothing of what is stored, and takes the protocol's 8 for the other |
| `scene` | what the run is of, for the page's choices: its `name` (`destroyed`: one request while nodes are destroyed and nothing else; `undisturbed`; `faults`: any other), and for `destroyed` the percent of the nodes, `destroyed`, in how many `blows`, and `max` when it is as many as the request can go on after: of a run, the most with which the request is still answered in 99 of 100 choices of which nodes are destroyed (the one who makes the run says so, `--most`); of a made-up one, a node left for each shard |
| `prompt` | the request's prompt: how many `tokens` it is and, when the run gives them, its `text` and its `answer`, the answer's tokens as text, a piece each. The answer is known before the run (a fault changes when a token comes, never which), so the page shows it all, dim, and lights a piece as the requester has its token |
| `title` | a line for the page's head (optional) |

### The events

| `e` | with | what happened | whose |
|---|---|---|---|
| `off` | `node` | the node's process stops | the experiment's |
| `on` | `node`, `wiped` | it starts again on its home shard (node n's is n mod the shards), nothing in memory; `wiped`: nothing in its storage either | the experiment's |
| `ready` | `node`, `shard` | the node has the shard's weights loaded and computes on it | the node's |
| `assigned` | `node`, `shard`, `was` | the node leaves its shard, `was`, for one that no node is on, and is on that one from then; it loads the weights, and first pulls them of other nodes when its storage lacks them | the node's |
| `coordinator` | `node` | the node takes the coordinator's role over | the node's |
| `steps_down` | `node`, `for` | it gives the role up for another | the node's |
| `request` | `requester`, `request` | the requester sends a request | the experiment's |
| `admitted` | `by`, `request`, `lane` | the request goes into a lane | the coordinator's |
| `token` | `n` | the requester has `n` tokens of its request | the requester's |
| `done` | | the requester has them all | the requester's |
| `replay` | `node`, `steps` | the node, new on its shard, computes again the steps the shard was through, from the values in the logs | no run says it yet |
| `replayed` | `node` | it is through with them | no run says it yet |
| `stage` | `stage`, `token` | the stage has handed on its part of token `token` (they count from 1; 0: of a piece of the prompt before the one that gives the first token) | no run says it yet |
| `wrong` | `text` | a check of the protocol's own failed: its line | the node's |
| `end` | `result` | the run is over; `result` is the run's own summary, to check the timeline against | the experiment's |

A request is named `<requester>/<number>`, as the protocol's lines name it.

## What the sources lack today

- The simulator says a token came but not whose: with more requests than one, `token` and `done` are of no request
  in particular, and `n` counts the tokens of them all.
- What the nodes say is read of the protocol's lines (the only thing the protocol says them by), so a line said
  otherwise is an event lost; the simulator's tests count a run's events against what the nodes counted.
- The simulator's model is made up (it has a token's cost, not its text): a simulator run's timeline has its
  prompt's length, and its text only when that of a prompt as long is given to it from a run of the real model.
- No source says `stage`: the page works out what the stages did from the tokens' times and from which shards had a
  node ready, by what the protocol has a stage do (`page/timeline.js`, `estimate`), and says that it did. Against the
  nodes' own logs of a run of 320 processes, undisturbed, it is within a stage's time (0.34 s) of when each stage was
  through with a step; so it is, in a simulated run with half the nodes destroyed, of the token that stood at a stage whose
  nodes had just come. Of the token under way at the blow it has the time lost right and not where: 2 s off, there.
- No source says how far a node's KV cache is (`replay`): that a node which came to a shard computes the steps again is
  seen only where the request stands for it.
- No source says when a storage that was wiped holds its shards again, nor how much of a shard a node has pulled: its
  mark fills evenly. Of ten nodes that pulled one in real runs, eight were within a tenth of that; the other two had
  waited for a node that gave to others first.
- The simulator says how many shards a node stores only by its arguments, so a run that takes the default does not say.
- A process stopped for a while and started again where it was (SIGSTOP), and a cut of the network, are no event yet: a
  real run's are counted among what `from_run` leaves out.

## The programs

    simulate $ARGS --timeline run.timeline
    uv run -m playback.from_simulator out.txt --command "$ARGS" --check > run.timeline
    uv run -m playback.from_run runs/runtime/<run> --model models/<model>.gguf --check > run.timeline
    uv run -m playback.said runs/ref/<run>/tokens.txt models/<model>.gguf > said.json
    uv run -m playback.made_up > made-up.timeline
    uv run -m playback.pack run.timeline -o run.html
    uv run -m playback.site out/ run.timeline ... --made-up --said said.json said.json:20 ...

`simulate --timeline` writes a run's timeline as the run goes (`simulator/base/timeline.h`), with no `--verbose`: its
first line has the run's layout, its request's length and its scene of its faults, and its arguments as `command`;
the events after `end` are of the while the run goes on to see that the nodes let the request go.
`from_simulator` reads what `simulate ... --verbose --moments` printed, the same timeline of a run printed so; with it a timeline's first line has what is not the run's to say
(`--version`, `--title`, `--said`, `--most`), and of the run only what its `--command` says.
`--check` folds the timeline and compares what it comes to with the run's own summary (the nodes that run, the
moves, the take-overs, the admissions, the tokens); a difference is an error.
`from_run` reads a real run's directory: the nodes' logs (the protocol's lines, read by the same patterns,
`protocol_lines`), its plan, what the run did to the nodes, and when the requester had each token; `--check` compares what each
node that ran to the end counted of its own events with the timeline's.
`said` writes a request's text from a reference run of the real model: the prompt, and the answer a piece a
token, turned back into text with the model's vocabulary; `from_simulator --said` gives it to a run of a prompt
as long. `made_up` writes a timeline of no run, with the `stage` events no run says yet and no coordinator; the
page's top line says where a timeline is from when it is pointed at. `pack` writes the page and a timeline as one
HTML file that opens with no server and no network.
`site` writes a directory for a file server: the page, the timelines given, and the list of them the page's
choices are made of (a run is chosen by what it is of, an option at a time).

## The page

Plain HTML, CSS and JavaScript, drawn on a canvas; no framework, no build, nothing fetched from outside.
`page/timeline.js` reads a timeline and folds it to the run's state at a time (no drawing; `playback.fold` in
Python folds the same way, for `--check`); `page/figure.js` draws the layout as a ring, a stage a sector, in the
order a token goes round; every mark in it is a node, drawn twice and the same both times: outside in its place, which
never changes, and inside in the shard it is on now, a cell a shard, with a line between the two when it went to
serve another. Grey is a node that is ready and green one at work (all of it as it computes; as it gets a shard's
weights, as far as it has come); dark is a node destroyed, and a bare outline the room of one that went elsewhere; a
shard no node serves is rose, only its edge once a node there is getting the weights, and so is the frame of the stage
the request stands at, green from when each of its shards has a node again until it goes on; the requester is outside,
where the ring closes, on the right.
`page/main.js` is the choices on the left (every run given can be come to; the same scene of the real processes and of
the simulator, one from the other) and after them what plays the run (at the speed a run starts with, a token
goes round the ring in half a second, whatever run it is), a lamp over the ring with the one state the request is in
(answering, recovering, answered), a blow said as it falls, the legend under the ring, the same moment in numbers on
the right (the request, a recovery's three parts, the nodes), the prompt and the answer as it comes, and the time axis
(over its line a bar a token, under it the shards with no node); every colour is in `page/page.css`.
