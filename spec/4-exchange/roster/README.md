# spec/4-exchange/roster/

`Roster.tla` checks the roster, by datagrams: how a node comes to know whom to ask. A node that is to take a value, pull a shard's weights, find out who else is on its shard, or count which shards have a node, first has to know whom to ask; with no recomputation to fall back on, a node that never learns whom to ask waits for good. The roster is how it learns, with no coordinator in it.

It is in the exchange layer: what it brings about is who a taker's candidates are (`../taking` has them told by a coordinator; the roster takes that place), and it stands, like the other models of the layer, on datagrams that are lost, repeated, late and out of order, and on a node taking another as absent by asking it (`../../5-evidence`).

## The model

- Every node keeps a roster, one entry a node: which shard the node is on, and which shards' weights its storage holds. The layout's entries are where every roster begins (a node not heard of yet is where the layout puts it, its storage the layout's).
- An entry is changed by the node it is of, alone, and made of that node's own state: it says no more than the node has, and all its storage holds. Two entries of a node are ordered by the node's start number (kept in its storage, one greater at each start), then by the number the node gives its entries within that start.
- Once a period every node that is up exchanges rosters with one other node, the next in a fixed order, nodes it takes as absent included: it sends its roster; the other takes every entry that is later than its own of that node and, if it has something the datagram did not carry, answers with its roster, of which the asker takes what is later in turn. A node takes no entry of itself from the others.
- A node that starts again has lost what is in its memory: its shard is its home again, and of the others it has the layout's entries until it hears later ones. It derives its own entry anew under a start number one greater. One whose storage was emptied has lost its weights and its start number too: it starts under start number 0, number 0 (where the layout's entries are), and when it hears an entry of itself that is not the one it says and is not before it, it says its own state again, under the heard start number plus one.
- A datagram carries a whole roster. That is what the real exchange comes to (a digest of the roster on every datagram, then the entries that differ, each way), with the digest and the request for the entries folded into one datagram; what each side ends up with is the same.
- What each node said, and in which order, is a ghost (`log`): an entry is the place of the saying it carries in its node's log. The rules read what the entry carries (start number, number, what it says), never the place; `NoOldOverNew` and `Agree` read the place.

| action | what it does |
|---|---|
| `Exchange(a)` | `a`'s period: it sends its roster to the next in the order |
| `Arrives(a, b, again)` | `a`'s datagram comes to `b`, which takes what is later, says itself again above an entry of itself not before its own, and answers an ask when it has more; `again`: the datagram comes once more later |
| `Lost(a, b)` | a datagram is lost (at most `LOSSES`) |
| `TakenAbsent(a, b)` | `a` takes `b` as absent: `b` is down or out of reach |
| `Move(x, s)`, `Pull(x, s)` | `x` goes to shard `s` (at most `MOVES`); its storage comes to hold shard `s`'s weights (at most `PULLS`) |
| `Stop(x)`, `Start(x)`, `StartEmptied(x)` | `x` stops (at most `F`); starts again, its storage whole (at most `RESTARTS`) or emptied (at most `WIPES`) |
| `Cut(x)`, `Heal(x)` | `x` is cut off from all the others (at most `CUTS`), and joined again |

Home of node `x` is shard `x % SHARDS`, and its storage begins with that shard's weights.

**The premise** (`Fairness`): a node that is up exchanges once a period; a datagram to a node that is up and within reach comes unless it is lost (`LOSSES` bounds the losses); a node cut off is joined again. A world holds at most `MSGS` datagrams on their way at once, so that it is small: a node whose period comes while the network is full sends when there is room, and room comes (strong fairness on `Exchange`). Nothing makes a node that stopped start again. That datagrams between two nodes that are up get through in the end is said here and nowhere else in this model.

## Properties

| property | what it says |
|---|---|
| `SaysNoMore` | a node's own entry says where it is and only weights its storage holds |
| `SaysAll` | ... and all the weights its storage holds |
| `NoOldOverNew` | an entry a node holds is never put back to one said before it, while the node runs |
| `Reaches` | while two nodes stay up, each comes to hold an entry of the other that says what the other's own entry says |
| `Agree` | while two nodes stay up, they come to hold the same entry of every node, one that stopped included: what reached one reaches the other, with no third node up for it |
| `SameShard` | two nodes that stay on one shard come to know each other there (the leaver's question, and why a node can always be spared where the world is feasible) |
| `Found` | while some up node's storage holds a shard's weights, every up node comes to know one that does |

## Results

TLC with 4 workers. Every world has three nodes on two shards (node 0 and node 2 at home on shard 0, node 1 on shard 1) unless it says otherwise, at most two datagrams on their way at once (`MSGS = 2`), and checks `TypeOK`, `SaysNoMore`, `SaysAll`, `NoOldOverNew`, `Reaches`, `Agree`, `SameShard` and `Found`; none is violated. Each varies one thing.

| world | what it changes | distinct states | time |
|---|---|---|---|
| `worlds/n3-changes` | no fault: a node moves, one pulls a shard's weights | 98,504 | 2 min 16 s |
| `worlds/n3-lossy` | a node moves; one datagram lost, one comes twice | 20,216 | 10 s |
| `worlds/n3-stops` | a node stops for good; one pulls a shard's weights | 20,102 | 19 s |
| `worlds/n3-restarts` | a node stops and starts again, its storage whole; a move | 184,223 | 5 min 1 s |
| `worlds/n3-cuts` | a node cut off for a while; a move | 180,640 | 4 min 38 s |
| `worlds/n3-emptied` | a node stops and starts again, its storage emptied; a move | 249,857 | 7 min 17 s |
| `worlds/n4-stops` | four nodes, two stop for good; a move. One datagram on its way at a time (`MSGS = 1`), and only `NoOldOverNew` and `Reaches` checked, with `-lncheck final`: the world of `broken/one-partner`, for the property that fails there (with two datagrams, or all the properties, it is not through in ten minutes) | 302,457 | 6 min 0 s |

Each broken variant, in `broken/RosterBroken.tla` (which extends `Roster`), swapped in by a configuration in `broken/` named for it, fails the property its configuration names. The variants take one constant more, `COORD`: the node that holds the coordinator's role (`relay-only`'s alone).

| configuration | swapped in | result |
|---|---|---|
| `says-the-layout` | `Told <- ToldByLayout`: a node's entry says the weights the layout places in its storage | `SaysNoMore` violated: a node starts again with its storage emptied and says it holds its home shard's weights |
| `says-less` | `Told <- ToldLess`: a node's entry says of its storage only what the layout places there | `Found` violated: node 0 pulls shard 1's weights, node 1 (shard 1's home) stops, and node 2 never learns that node 0 has them |
| `by-arrival` | `Takes <- TakesByArrival`: what came last stands | `NoOldOverNew` violated: a roster node 0 sent before node 2 moved comes to node 1 after the newer one, and puts node 2's entry back |
| `by-number` | `Takes <- TakesByNumber`: entries ordered by the number alone, which begins again at a start | `Reaches` violated: node 1 moves, its roster is on its way, it stops and starts again at home; the old datagram comes to node 2, which keeps "moved" for good |
| `takes-itself-back` | `TakesItself <- TakesItselfBack`, `Learns <- LearnsNever`: a node takes an entry of itself it hears like any other | `SaysNoMore` violated: node 1 moves, stops, starts again with its storage emptied, hears its old entry and takes it: it says it is on the shard it moved to, and holds weights it has lost |
| `never-learns` | `Learns <- LearnsNever`: a node whose storage was emptied never says itself again above what it hears of itself | `Reaches` violated: node 1 starts again emptied under start number 0, number 0, as the layout's entry is; neither is later, and the others go on saying it holds its home's weights |
| `relay-only` | `Targets <- TargetsCoordinator`: a node exchanges only with the coordinator (node 0), which goes round all | `SameShard` violated: node 1 moves to node 2's shard, the coordinator stops before it tells anyone, and node 2 never learns that node 1 is on its shard. With no coordinator, none can take the role over by this (the leaver's question has no answer): the circle the roster is there to break |
| `one-partner` | `Targets <- TargetsOne`: a node exchanges always with the next after it (on the world of `n4-stops`: four nodes, a ring) | `Reaches` violated: nodes 1 and 3 stop, node 2 moves, and nodes 0 and 2 never speak again |
| `skips-absent` | `Targets <- TargetsNotAbsent`: the round leaves out the nodes the node takes as absent | `Reaches` violated: node 0 is cut off, the two sides take each other as absent, and once joined again no one asks across |
| `layout-not-sent` | `Carried <- CarriedNotLayout`: an entry that says what the layout says is not sent | `Reaches` violated: node 1 moves, the others hear it, it stops and starts again at home; its entry now says the layout's and is never sent, and the others keep "moved" for good |

In the counterexamples of `relay-only` and `one-partner` the behaviour ends with the nodes that are up sending only to nodes that have stopped, which changes nothing; fairness asks for no more there, and that is the variant's fault, not the world's.

One clause of the exchange is no rule of these properties: the node asked answers with what it has later. With `Answers <- AnswersNever` (a node only sends, and takes what it is sent) every property holds on the world of `n3-changes` (36,728 distinct states): the round already has every node send to every other in turn. It is there for how soon an entry spreads, which no property here counts.

**What does not hold: an entry put back, across a storage emptied.** `NoOldOverNew` holds in every world above, `n3-emptied` included, but not where a node that had started again (so had said entries under start number 1) then has its storage emptied: on the world of `n3-emptied` with two stops and one more start, its storage whole (`F = 2`, `RESTARTS = 1`, `WIPES = 1`, `MOVES = 1`, `PULLS = 0`), TLC finds node 0 start again (start number 1) and send its roster to nodes 1 and 2, stop, start again emptied (start number 0) and move; its new entry, under start number 0, comes to node 2 through node 1, and then the datagram sent before the storage was emptied comes to node 2, and its entry under start number 1 stands in the place of the newer one. It lasts until node 0 hears an entry of itself not before its own and says itself again above it; `Reaches` and `Agree` hold, for that comes in the end. A node whose storage was emptied cannot know the start number it had, and an entry only says whom to ask, so this costs a wrong whom-to-ask for a while and nothing else; but "an entry is never put back" is not so across an emptied storage.

## Writing the model found

- **An entry that says what the layout says must still be sent.** Leaving out of the datagrams (or of the roster) the entries that say what the layout says looks free, but a node that moved and then starts again is back where the layout puts it, under a later start number: if that entry is not sent, every node that heard it move keeps "moved" for good (`broken/layout-not-sent`). What may be left out is the content, not the entry's start number and number.
- **A node whose storage was emptied says itself again whenever it hears an entry of itself not before its own, ties included, at any time, not only as it starts.** It cannot know the start number it had; it learns it from what others hold of it, and what others hold may come to it late, from any node. A tie counts: its first entry after the storage is emptied has the layout's start number and number, and with "later" alone it never replaces the layout's entry that says the weights it has lost (`broken/never-learns`). Taking the heard entry as its own instead brings back the old "says it holds what it cannot give" (`broken/takes-itself-back`).
- **An entry can be put back, for a while, across an emptied storage** (above).

## Not in this model

- the logs a node's storage keeps: an entry may say fewer of them than it keeps (one not said is not asked for, and the stage that made it at most makes it again), so no property of this model turns on them; the weights and where a node is are what an entry must say whole;
- what a node does with the roster: it only finds whom to ask, and what is concluded (that a node is on a shard, that it holds a value) is concluded on that node's own answer, which `../taking` and `../../5-evidence` model;
- the digest itself: a datagram carries a whole roster here; that a digest finds every entry that differs is taken, not checked;
- the roster's size and how soon it spreads, which are the mathematical model's.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/roster/worlds/n3-restarts
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/roster/worlds/n4-stops -lncheck final
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`.
