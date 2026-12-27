# spec/exchange/roster/

`Roster.tla` checks the roster, by datagrams: how a node comes to know whom to ask. A node that is to take a value, pull a shard's weights, find out who else is on its shard, or count which shards have a node, first has to know whom to ask; with no recomputation to fall back on, a node that never learns whom to ask waits for good. The roster is how it learns, with no node in a place of its own.

It is in the exchange layer: what it brings about is who a fetcher's candidates are (`../fetch` takes them as told), and it stands, like the other models of the layer, on datagrams that are lost, repeated, late and out of order, and on a node taking another as failed by asking it (`../../evidence`).

## The model

- Every node keeps a roster, one entry a node: which shard the node is on, and which shards' weights its storage holds. The layout's entries are where every roster begins (a node not heard of yet is where the layout puts it, its storage the layout's).
- An entry is changed by the node it is of, alone, and made of that node's own state: it says no more than the node has, and all its storage holds. Two entries of a node are ordered by the node's start number (kept in its storage, one greater at each start), then by the number the node gives its entries within that start.
- Once a period every node that is up exchanges rosters with one other node, the next in a fixed order, nodes it takes as failed included: it sends its roster; the other takes every entry that is later than its own of that node and, if it has something the datagram did not carry, answers with its roster, of which the asker takes what is later in turn. A node takes no entry of itself from the others.
- A node that starts again has lost what is in its memory: its shard is its home again, and of the others it has the layout's entries until it hears later ones. It derives its own entry anew under a start number one greater. One whose storage was emptied has lost its weights and its start number too: it starts under start number 0, number 0 (where the layout's entries are), and when it hears an entry of itself that is not the one it says and is not before it, it says its own state again, under the heard start number plus one.
- A datagram carries a whole roster. That is what the real exchange comes to (a digest of the roster on every datagram, then the entries that differ, each way), with the digest and the request for the entries folded into one datagram; what each side ends up with is the same.
- What each node said, and in which order, is a ghost (`sayings`): an entry is the place of the saying it carries among its node's. The rules read what the entry carries (start number, number, what it says), never the place; `NoOlderEntryReplacesNewer` and `RostersAgree` read the place.

| action | what it does |
|---|---|
| `Exchange(a)` | `a`'s period: it sends its roster to the next in the order |
| `DatagramArrives(a, b, again)` | `a`'s datagram comes to `b`, which takes what is later, says itself again above an entry of itself not before its own, and answers an ask when it has more; `again`: the datagram comes once more later |
| `DatagramLost(a, b)` | a datagram is lost (at most `MaxLosses`) |
| `DeclareFailed(a, b)` | `a` takes `b` as failed: `b` is down or out of reach |
| `Move(x, s)`, `PullWeights(x, s)` | `x` goes to shard `s` (at most `MaxMoves`); its storage comes to hold shard `s`'s weights (at most `MaxPulls`) |
| `Stop(x)`, `Restart(x)`, `RestartEmptied(x)` | `x` stops (at most `MaxStops`); starts again, its storage whole (at most `MaxRestarts`) or emptied (at most `MaxWipes`) |
| `CutOff(x)`, `Heal(x)` | `x` is cut off from all the others (at most `MaxCuts`), and joined again |

The home of node `x` is shard `x % S`, and its storage begins with that shard's weights.

**The premise** (`Fairness`): a node that is up exchanges once a period; a datagram to a node that is up and within reach comes unless it is lost (`MaxLosses` bounds the losses); a node cut off is joined again. A world holds at most `MaxInFlight` datagrams on their way at once, so that it is small: a node whose period comes while the network is full sends when there is room, and room comes (strong fairness on `Exchange`). Nothing makes a node that stopped start again. That datagrams between two nodes that are up get through in the end is said here and nowhere else in this model.

## Properties

| property | what it says |
|---|---|
| `SaysOnlyWhatItHas` | a node's own entry says where it is and only weights its storage holds |
| `SaysAllItStores` | ... and all the weights its storage holds |
| `NoOlderEntryReplacesNewer` | an entry a node holds is never put back to one said before it, while the node runs |
| `EntriesReachEveryone` | while two nodes stay up, each comes to hold an entry of the other that says what the other's own entry says |
| `RostersAgree` | while two nodes stay up, they come to hold the same entry of every node, one that stopped included: what reached one reaches the other, with no third node up for it |
| `ShardmatesKnowEachOther` | two nodes that stay on one shard come to know each other there (what a node that may leave asks, and why one can always be spared where the world is feasible) |
| `HolderIsFound` | while some up node's storage holds a shard's weights, every up node comes to know one that does |

## Results

TLC with 4 workers. Every world has three nodes on two shards (node 0 and node 2 at home on shard 0, node 1 on shard 1) unless it says otherwise, at most two datagrams on their way at once (`MaxInFlight = 2`), and checks `TypeOK`, `SaysOnlyWhatItHas`, `SaysAllItStores`, `NoOlderEntryReplacesNewer`, `EntriesReachEveryone`, `RostersAgree`, `ShardmatesKnowEachOther` and `HolderIsFound`; none is violated. Each varies one thing.

| world | what it changes | distinct states | time |
|---|---|---|---|
| `worlds/3-nodes-1-move-1-pull` | no fault: a node moves, one pulls a shard's weights | 98,504 | 2 min 16 s |
| `worlds/3-nodes-1-move-1-lost-1-duplicate` | a node moves; one datagram lost, one comes twice | 20,216 | 10 s |
| `worlds/3-nodes-1-stop-1-pull` | a node stops for good; one pulls a shard's weights | 20,102 | 19 s |
| `worlds/3-nodes-1-restart-1-move` | a node stops and starts again, its storage whole; a move | 184,223 | 5 min 1 s |
| `worlds/3-nodes-1-cut-1-move` | a node cut off for a while; a move | 180,640 | 4 min 38 s |
| `worlds/3-nodes-1-wipe-1-move` | a node stops and starts again, its storage emptied; a move | 249,857 | 7 min 17 s |
| `worlds/4-nodes-2-stops-1-move` | four nodes, two stop for good; a move. One datagram on its way at a time (`MaxInFlight = 1`), and only `NoOlderEntryReplacesNewer` and `EntriesReachEveryone` checked, with `-lncheck final`: the world of `broken/always-same-partner`, for the property that fails there (with two datagrams, or all the properties, it is not through in ten minutes) | 302,457 | 6 min 0 s |

Each broken variant, in `broken/RosterBroken.tla` (which extends `Roster`), swapped in by a configuration in `broken/` named for it, fails the property its configuration names. The variants take one constant more, `RelayNode`: the one node the others exchange with (`one-relay-for-all`'s alone).

| configuration | swapped in | result |
|---|---|---|
| `says-what-layout-says` | `OwnState <- OwnStateByLayout`: a node's entry says the weights the layout places in its storage | `SaysOnlyWhatItHas` violated: a node starts again with its storage emptied and says it holds its home shard's weights |
| `says-home-shard-only` | `OwnState <- OwnStateWithoutExtraShards`: a node's entry says of its storage only what the layout places there | `HolderIsFound` violated: node 0 pulls shard 1's weights, node 1 (shard 1's home) stops, and node 2 never learns that node 0 has them |
| `last-received-entry-wins` | `TakesEntry <- LastReceivedEntryWins`: what came last stands | `NoOlderEntryReplacesNewer` violated: a roster node 0 sent before node 2 moved comes to node 1 after the newer one, and puts node 2's entry back |
| `number-alone-decides` | `TakesEntry <- NumberAloneDecides`: entries ordered by the number alone, which begins again at a start | `EntriesReachEveryone` violated: node 1 moves, its roster is on its way, it stops and starts again at home; the old datagram comes to node 2, which keeps "moved" for good |
| `takes-own-entry-back` | `TakesOwnEntry <- TakesOwnEntryBack`, `MustRaiseOwnEntry <- NeverRaisesOwnEntry`: a node takes an entry of itself it hears like any other | `SaysOnlyWhatItHas` violated: node 1 moves, stops, starts again with its storage emptied, hears its old entry and takes it: it says it is on the shard it moved to, and holds weights it has lost |
| `never-raises-own-entry` | `MustRaiseOwnEntry <- NeverRaisesOwnEntry`: a node whose storage was emptied never says itself again above what it hears of itself | `EntriesReachEveryone` violated: node 1 starts again emptied under start number 0, number 0, as the layout's entry is; neither is later, and the others go on saying it holds its home's weights |
| `one-relay-for-all` | `ExchangePartners <- ExchangesThroughRelay`: a node exchanges only with one node (node 0), which goes round all | `ShardmatesKnowEachOther` violated: node 1 moves to node 2's shard, node 0 stops before it tells anyone, and node 2 never learns that node 1 is on its shard: neither can be told that it may leave |
| `always-same-partner` | `ExchangePartners <- AlwaysSamePartner`: a node exchanges always with the next after it (on the world of `4-nodes-2-stops-1-move`: four nodes, a ring) | `EntriesReachEveryone` violated: nodes 1 and 3 stop, node 2 moves, and nodes 0 and 2 never speak again |
| `skips-failed-partners` | `ExchangePartners <- SkipsFailedPartners`: the round leaves out the nodes the node takes as failed | `EntriesReachEveryone` violated: node 0 is cut off, the two sides take each other as failed, and once joined again no one asks across |
| `layout-entries-not-sent` | `CarriedEntries <- LayoutEntriesNotCarried`: an entry that says what the layout says is not sent | `EntriesReachEveryone` violated: node 1 moves, the others hear it, it stops and starts again at home; its entry now says the layout's and is never sent, and the others keep "moved" for good |

In the counterexamples of `one-relay-for-all` and `always-same-partner` the behaviour ends with the nodes that are up sending only to nodes that have stopped, which changes nothing; fairness asks for no more there, and that is the variant's fault, not the world's.

One clause of the exchange is no rule of these properties: the node asked answers with what it has later. With `AnswersRoster <- NeverAnswersRoster` (a node only sends, and takes what it is sent) every property holds on the world of `3-nodes-1-move-1-pull` (36,728 distinct states): the round already has every node send to every other in turn. It is there for how soon an entry spreads, which no property here counts.

**What does not hold: an entry put back, across a storage emptied.** `NoOlderEntryReplacesNewer` holds in every world above, `3-nodes-1-wipe-1-move` included, but not where a node that had started again (so had said entries under start number 1) then has its storage emptied: on the world of `3-nodes-1-wipe-1-move` with two stops and one more start, its storage whole (`MaxStops = 2`, `MaxRestarts = 1`, `MaxWipes = 1`, `MaxMoves = 1`, `MaxPulls = 0`), TLC finds node 0 start again (start number 1) and send its roster to nodes 1 and 2, stop, start again emptied (start number 0) and move; its new entry, under start number 0, comes to node 2 through node 1, and then the datagram sent before the storage was emptied comes to node 2, and its entry under start number 1 stands in the place of the newer one. It lasts until node 0 hears an entry of itself not before its own and says itself again above it; `EntriesReachEveryone` and `RostersAgree` hold, for that comes in the end. A node whose storage was emptied cannot know the start number it had, and an entry only says whom to ask, so this costs a wrong whom-to-ask for a while and nothing else; but "an entry is never put back" is not so across an emptied storage.

## Writing the model found

- **An entry that says what the layout says must still be sent.** Leaving out of the datagrams (or of the roster) the entries that say what the layout says looks free, but a node that moved and then starts again is back where the layout puts it, under a later start number: if that entry is not sent, every node that heard it move keeps "moved" for good (`broken/layout-entries-not-sent`). What may be left out is the content, not the entry's start number and number.
- **A node whose storage was emptied says itself again whenever it hears an entry of itself not before its own, ties included, at any time, not only as it starts.** It cannot know the start number it had; it learns it from what others hold of it, and what others hold may come to it late, from any node. A tie counts: its first entry after the storage is emptied has the layout's start number and number, and with "later" alone it never replaces the layout's entry that says the weights it has lost (`broken/never-raises-own-entry`). Taking the heard entry as its own instead brings back the old "says it holds what it cannot give" (`broken/takes-own-entry-back`).
- **An entry can be put back, for a while, across an emptied storage** (above).

## Not in this model

- the logs a node's storage keeps: an entry may say fewer of them than it keeps (one not said is not asked for, and the stage that made it at most makes it again), so no property of this model turns on them; the weights and where a node is are what an entry must say whole;
- what a node does with the roster: it only finds whom to ask, and what is concluded (that a node is on a shard, that it holds a value) is concluded on that node's own answer, which `../fetch` and `../../evidence` model;
- the digest itself: a datagram carries a whole roster here; that a digest finds every entry that differs is taken, not checked;
- the roster's size and how soon it spreads, which are the mathematical model's.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/roster/worlds/3-nodes-1-restart-1-move
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/roster/worlds/4-nodes-2-stops-1-move -lncheck final
```

`run.sh` ([../../README.md](../../README.md)) runs TLC at `nice 19` on the CPUs in `TLC_CPUS`.
