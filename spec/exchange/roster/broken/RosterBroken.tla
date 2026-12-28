----------------------------- MODULE RosterBroken -----------------------------
(*****************************************************************************)
(* The broken variants of Roster: a configuration of this directory swaps    *)
(* one in ("Op <- Other"). Each must fail the property its configuration     *)
(* names.                                                                    *)
(*****************************************************************************)
EXTENDS Roster

CONSTANT RelayNode \* the one node the others gossip with (one-relay-for-all's alone)
ASSUME RelayNode \in Nodes

\* a node's entry says the shards the layout places in its storage, not what it holds
OwnStateByLayout(x, shard, stored) == [on_shard |-> shard, stored |-> {HomeShard(x)}]
\* a node's entry says of its storage only what the layout places there
OwnStateWithoutExtraShards(x, shard, stored) == [on_shard |-> shard, stored |-> stored \cap {HomeShard(x)}]

\* what came last stands, whatever was said first
LastReceivedEntryWins(x, g, h) == g # h
\* entries are ordered by the number alone, no start number (it begins again at a start)
NumberAloneDecides(x, g, h) == entry_history[x][g].number > entry_history[x][h].number

\* a node takes an entry of itself it hears like any other
TakesOwnEntryBack == TRUE
\* ... and one whose storage was wiped never says itself again above what it hears of itself
NeverRaisesOwnEntry(x, h) == FALSE

\* a node gossips only with one node, which goes round all
GossipsThroughRelay(a) == IF a = RelayNode THEN {next_partner[a]} ELSE {RelayNode}
\* a node gossips always with the same one, the next after it
AlwaysSamePartner(a) == {(a + 1) % N}
\* the round leaves out the nodes the node takes as failed
SkipsFailedPartners(a) ==
    LET places_ahead(x) == (x - next_partner[a] + N) % N
        candidates == {x \in Nodes \ {a} : ~declared_failed[a][x]}
    IN IF candidates = {} THEN {} ELSE {CHOOSE x \in candidates :
                                           \A other \in candidates : places_ahead(x) <= places_ahead(other)}

\* a node asked never answers (only what the asker carried is taken)
NeverAnswersRoster(entries, held) == FALSE

\* an entry that says what the layout says is not sent (a node that says the layout's again, at a later start, is not
\* heard)
LayoutEntriesNotInDatagram(r) ==
    [x \in Nodes |-> IF entry_history[x][r[x]].on_shard = HomeShard(x) /\ entry_history[x][r[x]].stored = {HomeShard(x)}
                     THEN NotInDatagram ELSE r[x]]
=============================================================================
