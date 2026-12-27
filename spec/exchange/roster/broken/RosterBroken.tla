----------------------------- MODULE RosterBroken -----------------------------
(*****************************************************************************)
(* The broken variants of Roster: a configuration of this directory swaps    *)
(* one in ("Op <- Other"). Each must fail the property its configuration     *)
(* names.                                                                    *)
(*****************************************************************************)
EXTENDS Roster

CONSTANT RelayNode \* the one node the others exchange with (one-relay-for-all's alone)
ASSUME RelayNode \in Nodes

\* a node's entry says the shards the layout places in its storage, not what it holds
OwnStateByLayout(x, shard, stored) == [on_shard |-> shard, stored |-> {HomeShard(x)}]
\* a node's entry says of its storage only what the layout places there
OwnStateWithoutExtraShards(x, shard, stored) == [on_shard |-> shard, stored |-> stored \cap {HomeShard(x)}]

\* what came last stands, whatever was said first
LastReceivedEntryWins(x, g, h) == g # h
\* entries are ordered by the number alone, no start number (it begins again at a start)
NumberAloneDecides(x, g, h) == sayings[x][g].number > sayings[x][h].number

\* a node takes an entry of itself it hears like any other
TakesOwnEntryBack == TRUE
\* ... and one whose storage was emptied never says itself again above what it hears of itself
NeverRaisesOwnEntry(x, h) == FALSE

\* a node exchanges only with one node, which goes round all
ExchangesThroughRelay(a) == IF a = RelayNode THEN {next_partner[a]} ELSE {RelayNode}
\* a node exchanges always with the same one, the next after it
AlwaysSamePartner(a) == {(a + 1) % N}
\* the round leaves out the nodes the node takes as failed
SkipsFailedPartners(a) ==
    LET places_ahead(x) == (x - next_partner[a] + N) % N
        candidates == {x \in Nodes \ {a} : ~declared_failed[a][x]}
    IN IF candidates = {} THEN {} ELSE {CHOOSE x \in candidates :
                                           \A other \in candidates : places_ahead(x) <= places_ahead(other)}

\* a node asked never answers (only what the asker carried is taken)
NeverAnswersRoster(carried, held) == FALSE

\* an entry that says what the layout says is not sent (a node that says the layout's again, at a later start, is not
\* heard)
LayoutEntriesNotCarried(r) ==
    [x \in Nodes |-> IF sayings[x][r[x]].on_shard = HomeShard(x) /\ sayings[x][r[x]].stored = {HomeShard(x)}
                     THEN NotCarried ELSE r[x]]
=============================================================================
