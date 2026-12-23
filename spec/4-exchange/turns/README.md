# spec/4-exchange/turns/

`Turns.tla` checks what belongs to a value and what to a node when a node lacks several values at once and asks the same candidates for them. `../taking` checks how one value is taken; with one value these cannot be told apart.

## The model

- The asker lacks `V` values; the same `N` nodes are every value's candidates. Who holds which value is fixed (`HELD`); a value held by none is asked for without end, which is what keeps the candidates busy for the others. A node may stop (at most `F`).
- No node is known to hold a value (what a node said it holds is `Taking`'s): every ask is the search in turn, and a node asked gives the value if it holds it. No datagram is lost (`Taking` loses them).

Three pieces of state, each with one owner:

| state | whose | written by |
|---|---|---|
| `last[v]`: the node value `v` was asked of last | the value's | `Ask(v, x)` |
| `skipped[v][x]`: the turns of `v` that passed `x` over, running | the value's | `Ask(v, .)` alone: counted up as `v`'s turn goes by `x`, begun again when `v` itself asks `x` |
| `quiet[x]`, `waiting[x]`: `x` was asked and has not answered | the node's, one for all values | `Ask(., x)`, `Unanswered(x)`, an answer to any value's ask |

| action | what it does |
|---|---|
| `Ask(v, x)` | value `v` is asked of the next candidate in its own turn; a candidate that does not answer is passed over while it has been fewer than `SKIPS` of `v`'s turns |
| `Unanswered(x)` | an answer's time goes by with none: `x` is taken as not answering, for every value (it may yet answer) |
| `AskArrives(v, x)`, `AnswerArrives(v, x)` | the ask comes to `x`, which answers by what it holds; its answer comes to the asker, which says `x` answers again |
| `Stop(x)` | a node stops |

## Property

| property | what it says |
|---|---|
| `Taken` | each value that an up node goes on holding is taken, whatever else the asker asks for meanwhile |

## Results

TLC with 16 workers; every world checks `TypeOK` and `Taken`.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/v2n2` | two candidates; one value held by the second, one by none | 41,619 | 2 s |
| `worlds/v2n2-stop` | two candidates, one of which may stop; one value held by both nodes, one by none | 48,373 | 3 s |

Three candidates or three values do not finish in minutes (6 to 10 million distinct states and counting, nothing violated by then): what is the value's and what the node's is already apart with two of each.

Each broken variant, in `broken/TurnsBroken.tla`, swapped in by a configuration of `broken/`, fails `Taken` on `v2n2`:

| configuration | swapped in | what happens |
|---|---|---|
| `one-turn` | `Ask <- AskOneTurn`: one turn for all the values, kept by node | the value held by none takes the turn on between two asks of the other, which comes to the node that lacks it each time and never to the one that holds it |
| `count-begun-by-any-answer` | `AnswerArrives <- AnswerArrivesAllOver`: the turns a value passed a node over begin again at an answer to any value's ask | the one node that holds a value is slow to answer the other value's asks, and is passed over by the first value's turn each time: its count never comes to its bound |

The second variant is what the model itself was when first written, as `Taking` has it for one value. It is right there, where the answer is to the value's own ask.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/turns/worlds/v2n2
```
