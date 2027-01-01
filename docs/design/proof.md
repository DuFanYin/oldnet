# The proof

This page proves the bound stated in [`thesis.md`](thesis.md) in both directions: two necessary conditions, and the theorem that a feasible world completes the request. It follows the rules in [`rules.md`](rules.md).

In one sentence, what is proved is this: under the stated premises, for the class of protocols that keep weights resident in memory and for requests with enough tokens still to produce, the necessary condition is also sufficient.

The theorem rests on four assumptions about the protocol's datagram layers, which are model-checked in small worlds only, and on the assumption that misjudgements cease, which fails when one node per shard is left. Sections 6 and 7 say where it does not reach. The proof is on paper and no machine has checked it.

## 1. Setting and notation

**The world**. There are `N` nodes with fixed membership, all running the same program with the same agreed numbers. The model is cut into `G` stages of `P` shards each, `S = G × P` shards in all. Each node's storage holds the weights of the shards and the tables of the stages that the layout assigns to it. Its memory can hold the weights of any one shard, and only one at a time. At any moment a node is on one shard.

Three kinds of event are kept apart. **Node faults** are a stop, a restart (memory empty, storage intact), a wipe of storage, and the return of a stopped node. **Network trouble** is loss, duplication and delay of datagrams, and a cut path between two nodes. A **misjudgement** is a running node taken as failed by another; it is an error of the protocol's own judgement and not a fault of the world. Nodes do not lie. Datagrams can be lost, duplicated and delayed, and are never altered.

**The request.** A request is a prompt and a number of tokens to generate. The prompt is cut into chunks, each a prefill step, and each token after that is a decode step, `T` steps in all. The last prefill step and every decode step emit one token. The computation of step `i` on stage `g` is the **cell** `(i, g)`, and cells are ordered by step and then stage.

**What a cell uses and produces**. A node of stage `g` computing `(i, g)` needs the following.

1. The whole weights of its shard in memory, and the table rows of this step if the stage reads tables.
2. Its KV cache as it stands after step `i − 1`.
3. The inputs. For `g = 0` this is a chunk of the request in a prefill step, and the token emitted by step `i − 1` in a decode step. For `g > 0` it is the previous stage's **stage output** for this step and the **sum of the handoff** all-reduce, for which each shard of the previous stage produces a partial sum and the nodes of this stage add them. With `P = 1` there is no handoff.
4. For each all-reduce of this stage in this step, its own shard's partial sum, and the sum, which is the partial sums of the stage's shards added in fixed order.
5. On the last stage, in a step that emits a token, the **head** all-reduce, which needs one partial sum from each of all `S` shards. The head's partial sum is produced on demand: a node on the shard, with weights loaded and computing this request, produces it when asked, from an input the asker supplies, regardless of where its own KV cache stands.

After the cell the KV cache stands after step `i`. The node writes to its log the inputs it obtained, the sums, and the stage output (these three are bit-identical across the stage and are called **shared**), and its own partial sum of the handoff. Other partial sums are not logged; their producer keeps them until the sum arrives. The last stage writes the token into the request's **header**, which is in the storage of every node that heard of the request.

**Feasible**. At least `S` nodes are running; the weights of every shard and the tables of every stage are stored by a running node; and for a request already accepted, a running node stores its header.

**The reference** is the sequence of tokens obtained by computing the same request, cut the same way, in one place.

## 2. The necessary half

### Proposition 1 (any protocol)

Suppose weights and tables exist only as whole copies and membership is fixed. Suppose that after a destruction the weights of some shard (or the tables of some stage) are in neither the storage nor the memory of any remaining node. Then no protocol can guarantee that for every request, at whatever point of it the destruction falls, the reference tokens are delivered.

*Proof.* Take a run with only this one request, in which the destruction falls just after the request was accepted and before that shard computed anything for it. Take two models that differ only in that shard's weights and give different references for the request. (If changing a shard's weights changed no output for any request, the shard would be superfluous.) After the destruction the complete state of the remaining nodes is the same under both models: the shard's weights are gone and no value was computed with them. Any protocol therefore delivers the same tokens under both models, and under at least one of them they are not the reference. ∎

The statement is that no guarantee is possible. It does not say that the request in progress cannot complete: if the shard has already finished its last step, its values are in other nodes' logs and the request completes.

For the request the corresponding statement is immediate. If after a destruction nothing on the remaining nodes determines the request (in this protocol, no node stores its header) and the requester does not speak again, no protocol can answer it.

### Lemma 2 (memory holds one shard at a time)

Assume that a node's memory holds the weights of at most one shard at any moment, that computing a step of a shard requires the whole weights of that shard in the memory of the computing node, and that the protocol does not compute ahead on guessed tokens. Count a load of weights at the moment it completes. If the number of running nodes is `R < S`, then between two consecutive completed loads at most one new decode token is produced.

*Proof.* During such an interval the shard in each node's memory does not change, and a node that is loading can compute no shard. At most `R < S` shards have weights in memory, so some shard `x` cannot be computed by anyone throughout the interval. Decode step `t` emits token `t` and requires every shard to finish step `t`. Step `t` of any shard depends on token `t − 1`, which is the input of stage 0, and each later stage's input is the previous stage's output of the same step. So `x` finishes step `t` only after token `t − 1` exists. If `c` tokens exist at the start of the interval, `x` has then finished at most step `c + 1`. It does not advance during the interval, so tokens up to the `(c + 1)`-th at most can be produced. ∎

The lemma concerns decode steps only. The prompt is known in advance, and the shards could finish the prefill beforehand.

### Proposition 3 (protocols with resident weights)

The class is defined as follows. In any period without node faults and without misjudgements, the number of loads by all nodes together has a bound `L` that is determined by the part of the period's initial state that is independent of the request (who is on which shard, each node's roster, who is running). `L` does not read how many steps the request still has and does not grow with the length of the period. Without this last condition a protocol that rotates weights would also qualify, since its number of loads is at most the remaining tokens times the shards, which is also part of the initial state.

Under the premises of lemma 2, a protocol of this class produces at most `L + 1` new decode tokens in a period without node faults or misjudgements in which `R < S` nodes are running throughout. A request with more than `L + 1` tokens still to produce therefore does not complete in such a period. To complete it, further faults would have to divide time into more periods, and progress does not grow with time.

*Proof.* At most `L` completed loads divide the period into at most `L + 1` intervals, each with at most one new token by lemma 2. ∎

The count is of tokens still to produce. A request of a thousand steps that has completed nine hundred and ninety-nine of them when the destruction falls still completes.

Outside the class, a protocol that rotates nodes between shards may still complete with `R < S`. Lemma 2 gives a lower bound on its price, at least one load of weights per token. The line at `S` is therefore the line for not reloading weights on every token.

This protocol is in the class (corollary 6b): lemma 6 bounds its moves, and so its loads, by a quantity fixed at the start of the period. With fewer than `S` running nodes it therefore produces finitely many new tokens after faults stop, however long one waits.

Taken together: the condition of proposition 1, "at least `S` running nodes", and the statement about the request make up feasibility. For this class of protocol, feasibility is necessary for guaranteeing completion of requests that still have enough tokens to produce.

## 3. The sufficient half: premises

The premises about the world are these.

| | premise |
|---|---|
| W0 | All nodes run the same program with the same agreed numbers. Every node can serve every shard. The requester keeps its obligations: its numbers only increase and are not reused. There are finitely many requesters. The request fits the agreed context length. A token that the requester gives back is the one it received from a node. |
| W1 | The computation is deterministic: the same inputs in the same order give the same bits on every device. |
| W2 | Storage is either intact or entirely empty, and what is read back is what was written. Nodes do not lie. Datagrams are not altered. |
| W3 | From some moment `t₀` on, no node stops, restarts, is wiped or returns, and no path is cut. Between two running nodes, a statement sent repeatedly arrives repeatedly. Loss continues as before. |
| W4 | At `t₀` the world is feasible. |
| W5 | An action that stays enabled is eventually taken. The device responds: a computation eventually finishes and succeeds, and storage eventually answers. Finitely many actions happen in finite time. |
| W6 | Planning left enough room. Storage fits what the layout assigns, every shard the node has moved to (that the number of moves stays within the planned margin is an assumption, since the bound of lemma 6 is very loose), the snapshots and the values kept with them when snapshots are enabled, the logs of every unfinished request the node holds in every stage it has been in, and those requesters' headers. So after `t₀` no node wipes its own storage because a write failed. What a node must deliver within one step to those waiting on it can be sent within one step's time. The higher classes on the uplink and the downlink leave gaps, so the lowest class eventually gets a turn. |
| W7 | About the request `r` and the queue. `r` is written in the storage of some running node and its requester does not end it. Every request that at `t₀` is written in a running node's storage and precedes `r` either is complete in some running node's header or is known by some running node to have ended. After `t₀` no new request preceding `r` comes in: any request preceding `r` that is later written on a running node was already in some running node's storage at `t₀`. Spreading among the running nodes by the rules does not count as new. |
| W8 | Every request gets mentioned. After `t₀`, for every pair of running nodes `x`, `y`, infinitely many of the speaking datagrams from `x` to `y` have no just-changed request that must be mentioned first. The rule is that just-changed requests come first and the rotation then proceeds separately for each peer, so this must be assumed per pair. |

Four assumptions about the protocol remain, all about the two datagram layers (evidence; obtaining values and the roster). Each was checked in small worlds over every order of events. The three matters above those layers, who goes to which shard, weights and requests, are not assumed and are proved in section 4.

| | what it says | what checks it, and how that falls short of what the proof needs |
|---|---|---|
| A1 | What a node records of another node's statements was indeed said by that node, and the later statement stands. A node claims to hold only what can be read from its log, its storage and the step in progress. | `peer-records` (a single peer); `SaysOnlyWhatItHolds` in `log-replay-partial-view` (at most five nodes) |
| A2 | A stopped node is eventually taken as failed by every running node. From some moment on, no running node is taken as failed, and earlier judgements are not revised (no running node falls into "cannot hear anyone" again, which would restart the count for nodes judged failed). | `node-liveness` (at most three nodes). The second half was checked only in worlds where datagrams arrive on time, at most one is lost and the timeout is long enough. Under continuing loss it cannot be derived and is an assumption here: the timeout has a margin. |
| A3 | A value held continuously by a running, reachable node is eventually obtained by a node that keeps needing it. For the value produced on demand, the same holds when the producer can finish and the asker has the input. | `fetch` and the models split from it (two to three nodes, one aspect each); `on-demand-values` with its two premises |
| A4 | The roster. Each node's entry is written only by that node and is true. Every running node gossips with one other node each interval, going round all of them, so for any moment, every running node eventually holds some entry that a given running node made after that moment. Eventually an entry is no longer replaced by an earlier one. (Entries are ordered by start number and sequence number, not by time. After a wipe, a node's earlier entries rank above what it says now. There are finitely many such entries, and the node says its entry again above each one it hears.) | `roster` (three nodes; only two properties with four). Where logs are held is a small roster inside `log-replay-partial-view`. Tables have no model. |

Three facts follow directly from the rules and are not assumptions.

- **(L1) A node can compute its own step.** A node that has everything a step needs computes the step and logs it, and a node whose KV cache is behind its own log replays. This is the rules plus W5: once the condition holds it continues to hold, so the action is eventually taken.
- **(L2) Progress never exceeds the log** (spec `KvCacheWithinLog`). A node whose KV cache stands after step `j` can read from its log the shared values of steps 1 to `j` and its own partial sums of the handoffs. A node of the last stage has the tokens of the first `j` steps in its header. The KV cache advances by computing a step, for which this is immediate, or by installing a snapshot, which the rules allow only when all of this already reaches the snapshot's step. Installing only moves forward.
- **(L3) A node drops a KV cache or a log only in these cases**: a restart; a wipe, including a wipe the node performs because something could not be read or written; a move to a vacant shard; a switch to another request; its own header having all the request's tokens; being told the request has ended. Lack of space is not a further case, since a failed write is handled as a failed storage.

## 4. Lemmas for any size

The rules used in this section are the following.

- A node is **spare** when another running node on its shard has a lower number. A shard is **vacant** when none of the nodes the roster places on it is running.
- **Moves**. A node leaves its shard for one reason only, to fill a shard it believes vacant. The match reads only the roster and who is running, and never how far the request has progressed. Before leaving, a running node of lower number on the same shard must have told it directly, after this match, that it is on the shard. When the match is broken, everything heard for it is void. The asker asks again whenever due, indefinitely.
- **Weights**. A node on a shard without that shard's weights loaded loads them from storage if present, and otherwise pulls them from a node that the roster says stores them. Stored weights are never deleted.
- **Requests**. For each peer a node mentions in rotation every request it has, with the requester, the number and the count of consecutive tokens in its header. A node that hears of something it lacks asks a node that has it. A request that a node has, that has not ended and whose tokens are incomplete is queued. A queued request that no running node says is complete is to be computed. A node computes the first of those, switching at once when an earlier one appears, after waiting a full `F` if the switch drops another request's KV cache.

Lemma 6 and corollary 6′ use only the rules and what each states. The rest assumes W0 to W8 and A1 to A4. Let `U` be the set of nodes running after `t₀`, which no longer changes. By A2 there is a time `t_v ≥ t₀` after which every running node considers exactly `U` to be running.

### Lemma 6 (moves are bounded)

Consider a period, possibly unbounded, in which no node stops, restarts, is wiped or returns, and no running node is taken as failed. Then every running node moves finitely often in the period, with a bound fixed by the state at its start and independent of the period's length and of the request's length. Number the running nodes of the period 0, 1, 2, … in increasing order. The `i`-th moves at most `m_i` times, where

    m_i ≤ 1 + Σ_{h<i} (a_{i,h} + s_h + m_h)

and `a` and `s` are fixed by the initial state. Order the entries of node `h` as the roster orders them, by start number and then sequence number. Then `a_{i,h} ≥ 1` is the number of entries of node `h` existing anywhere at the start (in the rosters of nodes and requesters, or in datagrams on their way) that are not older than the one node `i` holds, including that one. And `s_h ≥ 0` is the number of entries of node `h` existing anywhere at the start that are newer than what `h` itself currently says, which can be non-zero only if `h` was wiped before the period and has not yet restated its entry above them. When all rosters are up to date, every `a` is 1 and every `s` is 0, and `m_i ≤ 2^(i+1) − 1`.

Three facts are used.

- (a) To leave a shard, a node's roster must show a lower-numbered node that it considers running on that shard, and that same node must have told it directly, after this match, that it is there. Whether a shard is vacant and who is matched is read from the roster only.
- (b) A node's roster entry for another node only advances, in the order of start number and sequence number, which is not the order in which the entries were made. Arrange the entries of `z`, those existing at the start and those `z` makes during the period, in that order, and group consecutive entries naming the same shard into a **run**. The entry that `j` holds for `z` only moves forward along this sequence. During the period only `z` makes entries for `z`, each newer than what it said before. A move changes the shard, while a restatement or a change of storage does not, so the entries `z` makes in the period form at most `1 + m_z` runs, the first naming the shard `z` was on at the start.
- (c) After a move, direct statements heard earlier are of no use. The node moved to the shard it was matched to, and any later match is to another shard and is a new match, which can rest only on statements echoing a stamp sent after it.

*Proof.* Consider node `j`. Its first departure in the period is not counted, since it may rest on statements heard before the period. In every later departure, the shard `v` it leaves is one it moved to during the period. By (a) and (c), at the moment of leaving its roster shows a lower-numbered running node `z` on `v`; that is, the entry `j` holds for `z` lies in some run of `z`'s sequence that names `v`. Charge the departure to the pair of `z` and that run.

No pair is charged twice by `j`. To come back to `v` after leaving it, `j` would have to believe `v` vacant. Since `z` is running and is not taken as failed, the entry `j` holds for `z` no longer names `v`, and by (b) it has left that run and cannot return to it.

It remains to count the runs that the entry `j` holds for `z` can pass through. From the entry `j` holds at the start onward, the sequence contains two kinds of entry. Those that existed somewhere at the start number `a_{j,z}` and form at most as many runs. Those `z` makes during the period form at most `1 + m_z` runs, of which the first continues the entry `z` itself held at the start and is already counted in `a`. Entries that existed at the start and are newer than `z`'s own rank above it until `z` restates, and so fall among `z`'s new entries. Each splits at most one run in two, which adds at most `s_z` runs. The total is at most `a_{j,z} + s_z + m_z`. Summing over the `z` below `j` gives the inequality, and induction on the node number shows every `m_i` finite. ∎

The bound depends only on the state at the start: the number of running nodes and how far behind the rosters are. It is loose and establishes finiteness, which is what proposition 3 needs.

**Corollary 6a (moves end).** Under W3 and A2 the premises of lemma 6 hold after `t_v`, so moves after `t_v` are finite, and before `t_v` they are finite by W5. Hence there is a time `t_m` after which no node moves.

**Corollary 6b (this protocol is in the class of proposition 3).** In a period without node faults and misjudgements with `R` running nodes, the total number of moves is at most the sum of the `m_i` of lemma 6. Weights are loaded only after arriving on a shard, at most once per move, plus once for each node that had not finished loading at the start. No load fails and is repeated (W2). So `L` can be taken as that sum plus `R`, which is fixed by who is running and how far behind the rosters are at the start. Both are independent of the request and of the length of the period.

**Corollary 6′ (without "no more misjudgements").** Suppose that after `t₀` no node stops, restarts, is wiped or returns, while misjudgements may occur freely. Say a node **leaves as the lowest** when at the moment of leaving it is the lowest-numbered running node on the shard. The `i`-th running node leaves as the lowest at most `2^i` times after `t₀`. Such departures are therefore finite in number. After the last one, a shard that has had a running node is never empty again, and the lowest number on each shard changes only when a lower one arrives, so it decreases, is bounded below and eventually settles.

*Proof.* Let `y` leave `v` as the lowest. At most one such departure rests on statements heard before `t₀`, since a move voids everything heard. For any other, the speaker `z` is lower than `y`, is running, and said "I am on `v`" during `y`'s current stay on `v`, when it was on `v`; yet when `y` leaves, no lower running node is on `v`. Take the lowest-numbered running node `w` that was on `v` at any time from that statement until `y` leaves, so `w ≤ z < y`. When `y` leaves, `w` is not on `v`, so `w` left `v` in that interval. When it left, no lower running node was on `v`, because such a node would also have been on `v` in the interval, contradicting the choice of `w`. So `w` left as the lowest. The stays of `y` do not overlap in time, so the departures charged are distinct. Hence the count for `y` is at most one plus the sum of the counts of the lower nodes. Node 0 has at most one, and induction gives at most `2^i` for the `i`-th. ∎

### Lemma 7 (every shard eventually has a node)

Suppose at least `S` nodes are running at `t₀`. Then from some time on every shard has a running node, and this no longer changes.

*Proof.* Take `t_m` from corollary 6a, after which nobody's shard changes. The set of weights in each node's storage only grows, since nothing is deleted, and the shards are finite in number, so it eventually stops changing as well. The match reads three things: each node's shard, each node's stored weights, and who is running. By A4 and A2 there is a time `t_r ≥ t_m` after which every running node holds the true and final values of all three, identical for all.

Suppose `e ≥ 1` shards then have no running node. At least `S` running nodes are on `S − e` shards, and on each shard all but the lowest-numbered are spare, so at least `e` are spare and pairs of a spare node and a vacant shard exist. All nodes compute the same match, and the node `n` of its first pair can compute that it is matched. Being spare, `n` has a running lower-numbered node `y` on its shard, and `y` does not leave after `t_m`. So `n` asks `y` repeatedly. A statement sent repeatedly arrives repeatedly (W3), `y` answers truthfully each time, and the answers arrive repeatedly. Meanwhile nothing the match reads changes, so `n` stays matched, and eventually an answer made after the match arrives. Then `n` moves, which contradicts the absence of moves after `t_m`. Hence `e = 0`. ∎

### Lemma 8 (weights get loaded)

Suppose the world is feasible at `t₀`. Then from some time on every running node has loaded the weights of its shard.

*Proof.* After the time of lemma 7, node `n` stays on shard `s`. If its storage has the weights of `s` it loads them (W5; they fit in memory by W0). Otherwise feasibility gives a running node `x` whose storage has them. Stored weights are never deleted, so `x` holds every range continuously, and its entry says it stores them (A4), so `n` knows whom to ask. If another node of the shard already stores the weights, this pull is in the lowest class on uplink and downlink and must wait for gaps in the higher classes, which the last sentence of W6 provides. By A3 every range eventually arrives, and `n` writes it (it fits, W6) and loads. ∎

A node to which the layout assigns tables pulls them back after a wipe in the same way. A node without tables does not load them; it asks a node that stores them for a few rows at each step, which is treated in 5.2 (a).

### Lemma 9 (requests spread and settle)

Assume W7 and W8.

(i) Whatever a running node's header has of a request that has not ended, meaning the request itself and `n` consecutive tokens, every running node eventually has.

(ii) If after `t₀` no running node's header ever has all of `r`'s tokens, then from some time on every running node computes `r` and does not switch again.

(iii) The header of a request that has not ended is never dropped. This is a rule and needs no proof.

*Proof.* (i) Let the header of running node `x` contain the request `q` itself. The requests that `x` has are finite in number, since requesters are finite and each has one request at a time (W0). Just-changed requests are mentioned first and the rotation then proceeds per peer. By W8 the rotation advances in the datagrams from `x` to each running `y`, so `x` mentions `q` to every peer again and again. It gossips with every running node in a fixed order (A4), and a statement sent repeatedly arrives repeatedly (W3). So every running node `y` eventually hears `x` mention `q`. If `y` lacks the request it asks a node that has it; `x` holds it continuously because `q` has not ended and the header is not dropped; by A3 it arrives and `y` writes it. The same goes for tokens: `y` hears that `x`'s header has more consecutive tokens than its own, asks, and by A3 receives them.

(ii) By (i), from some time on every running node `y` has written `r` itself. Then `r` is queued on `y`: it has the request, the request has not ended (W7), and the tokens are incomplete (by hypothesis).

`r` is to be computed on `y` when, among the nodes `y` considers running, none has "`r` is complete" as its latest statement held by `y`. What running nodes say now is true (A1, W2), and by hypothesis none can say "complete". Those that said so earlier are of two kinds. Stopped nodes eventually no longer count, by the first half of A2. A running node `x` that said "complete" before `t₀` and was then wiped and returned eventually writes `r` again by (i); when `r` next comes up in its rotation it states how many consecutive tokens it now has, which is fewer than all, and since the later statement stands (A1), `y` replaces what it held.

Requests that precede `r` do not block it. By the third sentence of W7 these are only the requests already in some running node's storage at `t₀`, finitely many (W0), and each running node writes each of them at most once, so from some time on no further request preceding `r` appears on `y`. By induction in their order, each of them eventually stops being to-be-computed on `y`. Let `q` be the first request on `y` that precedes `r` and is still to be computed. Then `y` is computing `q`, by the rule, and every speaking datagram of `y` mentions it. By the second sentence of W7, one of two things holds. Either some running node `x` has `q` complete in its header, in which case by (i) the tokens reach `y`, `y`'s own header becomes complete and `q` is no longer queued on `y`. (This does not depend on `y` remembering who said "complete", so a misjudgement of `x` does no harm.) Or some running node `z` knows that `q` has ended. Then `z`, hearing `y` mention the request it is computing, answers with the larger number at once; `y` records the number and `q` has ended on `y`. That `y` and `z` keep exchanging statements follows from the gossip rule and W3. In both cases `q` leaves the set to be computed on `y` and does not return, because a complete header is not dropped and numbers only increase. There are finitely many such requests and they go one by one.

So from some time on `r` is the first of the requests to be computed on `y`. `y` switches to it, after waiting at most one full `F`. From then on `r` remains first and `y` does not switch again. ∎

## 5. The sufficient half: theorem and proof

**Theorem 4.** Assume W0 to W8 and A1 to A4. Then:

1. **Correct.** At every moment, every named value belonging to `r` that is in the memory or storage of any node or in transit equals the value of the same name in the reference, and so does every node's KV cache after each step it completes and each snapshot it installs. This part needs none of W3, W4 and W7.
2. **Complete.** Every token of `r` is eventually written into the header of every running node. The requester obtains the tokens when it comes for them, under one further premise: while it speaks, statements sent repeatedly between it and running nodes arrive repeatedly, and A3 holds for it as for a node. The request is computed to the end whether or not the requester speaks.

### 5.1 Correct

The proof is by induction over the order of events. Suppose the claim holds before some event, and consider the value the event creates.

- A value read from storage is the one written earlier (W2), which equals the reference by induction.
- A value received is one that some node held earlier under the same name, since nodes do not lie and datagrams are not altered, and it equals the reference by induction. The request itself comes from the requester, and one name has one content (W0). A range of weights comes from some node's storage and originally from the layout's copy. A token may also come back from the requester, which gives back what it received from a node (W0).
- A value computed in cell `(i, g)` uses inputs, sums and a KV cache that equal the reference's by induction, and correct weights, and the partial sums are added in fixed order. By W1 the result equals the reference value of that name, and so does the new KV cache.
- A snapshot that is stored is some node's KV cache after that step, which equals the reference's by induction at the moment of storing. Reading and receiving it are covered above, and installing it makes it the node's KV cache.

Slices of partial sums and sums in transit, and the parity piece sent after a group of pieces, are not named values of the reference. The claim concerns the reassembled values.

So "every bit of a value is determined by its name" is a conclusion here and not a premise. Faults, misjudgements, duplication and reordering do not enter the argument. They change only which path delivers first. ∎

### 5.2 Complete

**Setting up the contradiction.** Suppose that after `t₀` no running node's header ever has all the tokens of `r`. (If one does, then by 9(iii) it is not dropped and by 9(i) it reaches every running node, and the conclusion holds.) Under this hypothesis, of the cases listed in L3: restarts and wipes do not occur (W3, W6); "the header is complete" does not occur (hypothesis); "told it has ended" does not occur (W7); and "switch to another request" does not occur after the time `t*` below (lemma 9(ii)).

**Step 1: the placement settles.**

- By A2, from some time on every running node's judgement of who is running is correct and final, and there are no more misjudgements.
- By corollary 6a and lemma 7, there is a time `t₁` after which no node moves and every shard has a node.
- By lemma 8 there is `t₂ ≥ t₁` after which every node on every shard has its weights loaded. For each shard `s`, call its lowest-numbered node the shard's **bearer** `n_s`.
- By lemma 9(ii), whose premise is the hypothesis of the contradiction, there is `t₃` after which every running node computes `r` and does not switch.

Let `t* = max(t₂, t₃)`. After `t*`, by L3 and the exclusions above:

- **(M1)** a bearer's KV cache only moves forward, by a step when it computes one and forward when it installs a snapshot;
- **(M2)** a bearer's log of `r` in its stage only grows;
- **(M3)** L2 holds.

**Step 2: the measure of progress.** Call a cell `(i, g)` **done** when the KV caches of all `P` bearers of stage `g` stand at step `i` or later. By M1 a done cell stays done.

**Step 3: the earliest cell not done is eventually done.** Let `(i, g)` be the earliest cell not done at some moment after `t*`. Every bearer of stage `g` has its KV cache at step `i − 1` at least, since `(i − 1, g)` is earlier. It is shown below that each bearer of stage `g` still at step `i − 1` eventually obtains everything the step needs. Every reference is to an earlier cell or to an earlier all-reduce of the same cell, so the argument is not circular.

(a) The **weights** are loaded. For **table rows**: a running node that stores the stage's tables exists, by feasibility. The cell `(i − 1, G − 1)` is earlier and done, so the token of step `i − 1` is in the header of the last stage's bearers and by 9(i) reaches the node storing the tables, which is computing `r` and from then on holds the rows of this step. A4 says which node it is, and A3 delivers the rows to the bearer.

(b) **Inputs.** For `g = 0` the chunk of the request is in the header, or the token of step `i − 1` arrives by 9(i) as in (a). For `g > 0` the cell `(i, g − 1)` is earlier and done, so every bearer of the previous stage is past step `i`, and by M3 and M2 its log permanently contains the stage output of this step and its own partial sum of the handoff. A4 and A1 say whom to ask and that what is claimed can be read, and A3 delivers to the bearer of stage `g` the stage output and the `P` partial sums, which it adds in fixed order into the sum of the handoff.

(c) **The sums of this stage's all-reduces**, by induction on the index `a` of the all-reduce, for all bearers of the stage at once. Claim `C(a)`: every bearer of stage `g` eventually has the sum of the `a`-th all-reduce.

- A bearer already past step `i` has the sum in its log (M3).
- Assume `C(a − 1)`. Every bearer still at step `i − 1`, having the inputs and the first `a − 1` sums, produces its own partial sum of the `a`-th (L1). Producing it waits for nothing of the `a`-th all-reduce.
- If no bearer of the stage ever obtained the `a`-th sum, every one would keep its partial sum for ever, since a partial sum is kept until the sum arrives. Then any one bearer would by A3 collect all `P` and add them into the sum, a contradiction. So some bearer eventually has the `a`-th sum. It enters that bearer's log and stays (M2), and the other bearers obtain it from there by A3, unless they complete their own set first.

(d) **The head** (only for `g = G − 1`, in a step that emits a token). After (c) a bearer of the last stage has the stage's output for this step, which is the head's input. The head is collected in two layers: each shard of the last stage collects the on-demand partial sums of the shards of some earlier stages and adds its own, and the shards of the last stage then perform one ordinary all-reduce among themselves, which is one more instance of (c). Consider the lower layer as asking every shard directly. The bearer asks the bearer `n_s` of each shard `s` for the head's partial sum. `n_s` has its weights loaded and is computing `r` (after `t₃`), so it produces the partial sum when asked, from the input the asker supplies and regardless of where its own KV cache stands. It finishes (W5), and by the second half of A3 the asker receives the result. With all `S` the head's sum is added and the token determined. The producer and the asker cannot wait for each other: what the producer needs is an input the asker already has, namely the last stage's output, which is in the asker's log and stays there by M2, so the producer obtains it even if it asks late.

With everything obtained the bearer computes the step and logs it (L1), and its KV cache stands at step `i`. This holds for every bearer of stage `g` still at step `i − 1`, so `(i, g)` is eventually done.

**Step 4: conclusion.** There are `T × G` cells, and by steps 2 and 3 all are eventually done. The KV cache of a bearer of the last stage then stands at the last step, and by M3 its header has the token of every step. So its header is complete, contradicting the hypothesis. Hence some running node's header eventually has all of `r`. By 9(iii) it is not dropped, by 9(i) it reaches every running node, and the requester obtains it when it comes. No step used the requester speaking. ∎

**Requests one after another.** W7 concerns a request whose predecessors are all complete or ended. Once it completes its header remains, since a completed request that has not ended is not dropped, so the first sentence of W7 then holds for the next request. Moving `t₀` to the time of completion, the theorem applies again. When finitely many requests are ahead they complete one by one. That they are finitely many is derived in the rules: each requester has at most one request numbered earlier, and requesters are finite. A request that its requester ends need not be answered.

### 5.3 Where each part of the design is used

- **Moving forward on what exists.** Everything a bearer waits for in step 3 is ended by a positive fact: some running node's log or header contains it, or some node produces it when asked. Nowhere does anyone have to conclude that nobody has a value or that it will not be produced. The negative judgements that cannot be avoided are used in step 1 only: no node is on this shard (lemmas 6 and 7) and no running node says this request is complete (lemma 9), together with "failed" (A2). They decide only who goes where and which request is computed. "No larger number" is not used in the proof and appears only in W7, as `r` not having been ended.
- **The log.** It is used as M3 with M2. A bearer that has just arrived with an empty KV cache needs the values of step 1 while the others are at step `j`, and those values can still be read because of the log. Without the log the proof does not go through: the values the earliest unfinished cell needs would be held by nobody, the nodes ahead would have to go back, M1 would fail, and a different measure and different rules would be needed.
- **All nodes of a shard computing, snapshots, the requester.** None is used. One bearer per shard suffices, nothing a bearer waits for is a snapshot, and after `t₀` the requester need not speak.

## 6. Where the theorem does not reach

**Misjudgements that do not cease.** Theorem 4 needs the second half of A2, and that cannot be derived. Loss continues, so the chance that a running node's statements fail to reach some node within `F` is never zero, and over unbounded time a misjudgement is certain. The assumption can only mean that none occurs before the request completes, and the mathematical model gives the probability of that ([`formulas.md`](formulas.md)). With no destruction a misjudgement is extremely rare. With three quarters of the nodes destroyed it is still improbable within one request, and the theorem applies conditionally on it. With one node per shard left, misjudgements occur several times a second and the theorem does not apply.

That last case rests on three other things. Correctness does not depend on A2. Once every vacancy is filled there are no spare nodes, so a node taken as failed makes nobody move. And while vacancies are being filled, the lowest number on each shard settles whatever the misjudgements (corollary 6′). That every shard gets a node under continuing misjudgement is not proved; the evidence is the runs at that level of destruction, which completed with every token correct.

A way to free the theorem from the assumption is to take as each shard's bearer its lowest-numbered running node, which corollary 6′ shows to settle. Four steps of the proof would still need the assumption in a weaker form (A3, lemma 7, lemma 9(ii) and the storage margin of W6), and lemma 7 as stated is false when misjudgements are scheduled adversarially, so this needs a new proof and is not done.

**Faults that do not stop.** When nodes keep leaving and returning there is no moment after which faults cease. Call a period *quiet* when it starts with every path restored and nobody misjudged and contains no fault, no new cut and no misjudgement. Assume, without proof, that there is a length `B` such that in any quiet period of length `B` in a feasible world, every node running throughout ends with at least one more token of `r` in its stored header than any node had at the start.

**Corollary 5.** Under W0 to W2, W5, W6 and that assumption, if the run contains as many quiet periods of length `B` as `r` has tokens, each starting feasible with `r` first in the queue, and one node of each period is still running and not wiped at the start of the next, then `r` completes with every token equal to the reference.

*Proof.* Correctness is as in 5.1. Each period raises the largest token count by one, and the node that carries over keeps its header. ∎

The assumption is the theorem restated with a time bound, and it is sufficient only: since logs are in storage, progress also accumulates across periods shorter than `B`. A measured recovery time is not a bound for `B`, which must cover every reachable state, including one where a stage has lost its whole log.

## 7. What is not proved

- A1 to A4 are checked exhaustively in small worlds and not proved for large ones. The table in section 3 says how each check falls short.
- The second half of A2 is an assumption, as section 6 explains. Corollary 6a and lemma 7 depend on it.
- The models behind A1 to A4 are smaller than the proof in two places: they have one all-reduce per step, so the induction of 5.2 (c) and the head in (d) are not model-checked, and their worlds with a handoff have no decode step. Table rows have no model.
- W7 and W8 are assumptions about how requests arrive. W6 is an assumption about planning, and its part on moves rests on the number of moves seen in runs, because the bound of lemma 6 is exponential.
- Proposition 1 assumes whole copies of weights. When ranges held by several nodes would make up a shard that no node holds whole, the protocol does not guarantee completion, and it is not proved that no protocol could.
- The bound on loads in corollary 6b is too loose to name a request length beyond which completion fails with fewer than `S` nodes.
- The assumption behind corollary 5 is not proved and `B` has not been measured.
- The proof follows the rules and not the code, is on paper, and has not been machine-checked. Its final revision was not re-read by an independent reader.
