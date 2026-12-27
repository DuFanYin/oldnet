# spec/2-decisions/heard/

`Heard.tla` checks that a node does not let go of a request it is still to compute for one that is computed already: it would lose its KV cache and replay it later, for nothing. A node computes the first of its requests that no present node says it holds whole. That is a denial, and right after a request came, or right after two nodes hear one another again, it may only not have been heard yet.

It is `../queue` with hearing made an act of its own. `Queue` takes it as known at once to all that a node holds every token of a request, and the fault cannot be seen there. The two stay apart: what each node heard of each other one multiplies the states by ten to forty (19,588 become 185,384 with no fault, 58,764 become 2,070,312 with a cut, on the same constants), and `Queue`'s worlds are in the millions without it.

## The rule

A node leaves a request it is still to compute for one that comes first only once **no present node was heard to hold that one whole for F**: since the request itself came to it, or since the last node that held it whole counted no more (it is taken as absent, or says otherwise). With none in hand that is still to be computed it takes up the first at once.

## What is not as in Queue

- `whole[n][m][q]`: what `n` heard `m` say it holds whole. It changes only as `n` hears `m` (`Hear`): a word carries a request's cell and how many tokens its sender has. The request itself is a value and may come later, of a node or of the requester.
- `absent[n][m]`: `n` takes `m` as absent. It comes to be once the two do not hear one another (`TakenAbsent`), and ends with a word of `m` that echoes one of `n`'s; words without an echo may come before it.
- `fresh[n][q]`: the request is to be computed at `n`, and not for F yet (`Begins`, `Settle`).
- `run[n]` follows after every act from what `n` holds and heard (`Lanes`); a token is made by one node (`S = 1`).
- **F is not a number.** That it went by is an act, possible only once all that the nodes `n` hears say now came to `n` and none of them is taken as absent (`InTime`): the premise is that F is longer than a word takes to come round. A word still on its way as F ends is not seen here; no rule helps against that one.

Not modelled: a node taken as absent by mistake (that costs one switch, whatever the rule); a token that takes several nodes, whose waits end at different times; what the requester observes, which is `Queue`'s.

## Properties

| property | kind | what it says |
|---|---|---|
| `NoBackToDone` | action | no node leaves a request it is to compute for one that a node within its hearing holds whole, before the act and after it: by what is so, not by what the node knows |
| `NoBackToSaid` | action | the narrow one: ... for one that it heard that node say it holds whole, while it takes it as absent |
| `NoNeedlessSwitch`, `LiveAtRest`, `DrainsAtRest`, `HeardAtRest`, `KeepsPlace` | as in `../queue` | the wait costs none of them. `AllAtRest` is the three at rest in one, so that whether a state is at rest is asked once |

## Results

TLC with 4 workers on a busy machine, ten minutes a run at the most. Two requesters of one request each, a request of one token, numbers up to 2, no requester taking its tokens. Where there are many states a world has two configurations: `<world>` checks the acts, `<world>-rest` the states at rest.

| world | what it is | distinct states | depth | |
|---|---|---:|---:|---|
| `worlds/n2r2` | two nodes, no fault | 185,384 | 22 | whole |
| `worlds/n2r2-cut`, `-rest` | the nodes are parted once and joined again | 2,070,312 | 26 | whole |
| `worlds/n2r2-wipe`, `-rest` | one storage emptied | 1,831,264 | 27 | whole |
| `worlds/n2r2-stop`, `-rest` | node 0 stops for good | 1,557,120 | 27 | whole |
| `worlds/n2r2-restart` | node 0 stops and starts again: the acts | 5,612,368 | 19 | **not whole**: stopped at ten minutes, none against a property |
| `worlds/n2r2-restart-rest` | the same: at rest | 4,183,699 | 18 | **not whole**: the same |

Each broken variant, in `broken/HeardBroken.tla`, swapped in by a configuration of `broken/`, fails the property its configuration names:

| configuration | swapped in | result |
|---|---|---|
| `at-once` | `Begins <- BeginsNever`: a node takes up the first at once | `NoBackToDone` violated with no fault, 9 states: node 0 computed the request; the requester gives it to node 1, which computes another and did not hear node 0 say so yet |
| `at-once-cut` | the same, on `n2r2-cut` | `NoBackToSaid` violated, 13 states: joined again, node 1 hears node 0 say so and takes it as absent still, and then the request itself comes |
| `counts-what-was-said-since` | in the place of the wait: what a node said since it is taken as absent counts, and who tells of a request tells whom it knows to hold it whole | `NoBackToDone` violated, 9 states: it is the requester that gives the request itself, and it knows of no such node |
| `since-it-came` | `Begins <- BeginsAsItCame`: F begins as the request comes, and not again when the last node that held it whole counts no more | `NoBackToDone` violated, 4 states from `InitLost`: that node was emptied and says so, another holds it whole and was not heard yet |
| `shorter-than-a-word` | `Waited <- WaitedNot`: F is shorter than a word takes | `NoBackToDone` violated, 9 states |

`since-it-came` takes three nodes and a storage emptied, and starts from `InitLost` (nodes 0 and 1 hold a request whole, node 2 has it since long, heard so of node 0 alone and computes another). Two configurations of `broken/` break no rule and go with it: `comes-to-lost` shows that the model comes to that state (`NotLost` violated, 15 states); `lost` checks the rule itself from there: **not whole**, stopped at ten minutes with 3,251,976 distinct states, 12 deep, none against `NoBackToDone`.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 2-decisions/heard/worlds/n2r2
```
