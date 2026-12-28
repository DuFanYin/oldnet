# spec/exchange/fetch-several/

`FetchSeveral.tla` checks what belongs to a value and what to a node when a node lacks several values at once and asks the same candidates for them. `../fetch` checks how one value is taken; with one value these cannot be told apart.

## The model

- The fetcher lacks `ValueCount` values; the same `CandidateCount` nodes are every value's candidates. Who holds which value is fixed (`Holdings`); a value held by none is asked for without end, which is what keeps the candidates busy for the others. A node may be killed (at most `MaxKills`).
- No node is known to hold a value (what a node said it holds is `Fetch`'s): every ask is the search in turn, and a node asked provides the value if it holds it. No datagram is lost (`Fetch` loses them).

Three pieces of state, each with one owner:

| state | whose | written by |
|---|---|---|
| `last_asked[v]`: the node value `v` was asked of last | the value's | `Ask(v, x)` |
| `skipped_rounds[v][x]`: the rounds of `v` that passed `x` over, running | the value's | `Ask(v, .)` alone: counted up as `v`'s round goes by `x`, begun again when `v` itself asks `x` |
| `is_unresponsive[x]`, `awaiting_answer[x]`: `x` was asked and has not answered | the node's, one for all values | `Ask(., x)`, `Unanswered(x)`, an answer to any value's ask |

| action | what it does |
|---|---|
| `Ask(v, x)` | value `v` is asked of the next candidate in its own round; a candidate that does not answer is passed over while it has been fewer than `MaxSkips` of `v`'s rounds |
| `Unanswered(x)` | an answer's time goes by with none: `x` is taken as not answering, for every value (it may yet answer) |
| `AskArrives(v, x)`, `AnswerArrives(v, x)` | the ask comes to `x`, which answers by what it holds; its answer comes to the fetcher, which says `x` answers again |
| `Kill(x)` | a node is killed |

## Property

| property | what it says |
|---|---|
| `Fetched` | each value that a running node goes on holding is taken, whatever else the fetcher asks for meanwhile |

## Results

TLC with 16 workers; every world checks `TypeOK` and `Fetched`.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/2-values-2-nodes` | two candidates; one value held by the second, one by none | 41,619 | 2 s |
| `worlds/2-values-2-nodes-1-kill` | two candidates, one of which may be killed; one value held by both nodes, one by none | 48,373 | 3 s |

Three candidates or three values do not finish in minutes (6 to 10 million distinct states and counting, nothing violated by then): what is the value's and what the node's is already apart with two of each.

Each broken variant, in `broken/FetchSeveralBroken.tla`, swapped in by a configuration of `broken/`, fails `Fetched` on `2-values-2-nodes`:

| configuration | swapped in | what happens |
|---|---|---|
| `one-round-for-all-values` | `RoundsAdvanced <- AllRoundsAdvanced`: one round for all the values, kept by node | the value held by none takes the round on between two asks of the other, which comes to the node that lacks it each time and never to the one that holds it |
| `any-answer-resets-skips` | `SkipsAfterAnswer <- SkipsResetByAnyAnswer`: the rounds a value passed a node over begin again at an answer to any value's ask | the one node that holds a value is slow to answer the other value's asks, and is passed over by the first value's round each time: its count never comes to its bound |

The second variant is what the model itself was when first written, as `Fetch` has it for one value. It is right there, where the answer is to the value's own ask.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/fetch-several/worlds/2-values-2-nodes
```
