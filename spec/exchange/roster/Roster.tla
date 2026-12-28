-------------------------------- MODULE Roster --------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - a node says of itself no more than it has, and all its storage holds    *)
(* - every node has the whole roster, an entry a node, which that node alone *)
(*   changes; the entry of the later start stands, then the one of the       *)
(*   greater number; every node gossips with one other a period, round all   *)
(*   of them, those taken as failed too                                      *)
(* In worlds of: three or four nodes, two shards; up to two kills, one       *)
(* restart, one storage wiped, one move, one pull, one cut, one datagram     *)
(* lost and one that comes twice.                                            *)
(* Checked: seven worlds to the end, the largest of 302,457 distinct         *)
(* states; ten broken rules, each caught. All of it takes about 7 minutes    *)
(* on eight CPUs, four at a time (../../expected.tsv).                       *)
(*                                                                           *)
(* The roster, by datagrams: how a node comes to know whom to ask.           *)
(*                                                                           *)
(* Every node keeps a roster, one entry a node: where that node is (which    *)
(* shard) and which shards' weights its storage holds. An entry is changed   *)
(* by the node it is of alone, and derived from that node's own state: it    *)
(* says no more than the node has, and all its storage holds. Two entries of *)
(* a node are ordered by the node's start number (kept in its storage), then *)
(* by the number it gives its entries within that start. Every node, once a  *)
(* period, gossips with one other node, the next in a fixed order,           *)
(* nodes taken as failed included: it sends its roster, and the other takes  *)
(* what is later and answers with what it has later. The roster only says    *)
(* whom to ask; what is concluded is concluded on the node's own answer,     *)
(* which is not here.                                                        *)
(*                                                                           *)
(* A node that restarts derives its own entry anew (it is back on its        *)
(* home shard, its storage as it was) under a start number one greater,      *)
(* and has the others' entries back from the nodes it gossips with. One      *)
(* whose storage was wiped has lost its start number too: it starts          *)
(* under start number 0, as the layout's entries are, and whenever it        *)
(* hears an entry of its own that is not the one it says and is not before   *)
(* it (a tie counts), it says its own state again above that one.            *)
(*                                                                           *)
(* Datagrams are lost, repeated, late and out of order; a node is cut off    *)
(* for a while; nodes are killed and restart, storages wiped or not. What    *)
(* each node said, and in which order, is a ghost (sayings): an entry is the *)
(* place of the saying it carries among its node's, and a later saying has a *)
(* later place. The rules read only what the entry carries (incarnation,     *)
(* number, what it says), never the place.                                   *)
(*                                                                           *)
(* No quantities: how big a roster is and how soon it spreads is the         *)
(* mathematical model's. The premise is the network's and the nodes' own     *)
(* acts (Fairness): a node that is running gossips once a period, a datagram *)
(* to a node that is running and within reach comes unless it is lost, and a *)
(* node cut off is joined again. A world holds at most MaxInFlight datagrams *)
(* on their way at once (so that it is small): a node whose period comes     *)
(* while the network is full sends when there is room, and room comes        *)
(* (strong fairness).                                                        *)
(*****************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, Numbers

CONSTANTS
    N,              \* the nodes: 0 .. N - 1
    S,              \* the shards: 0 .. S - 1; node x's home is x % S, and its storage holds that shard's weights
    MaxKills,       \* at most MaxKills times a node is killed
    MaxRestarts,    \* at most MaxRestarts times a node that was killed restarts, its storage whole
    MaxWipes,       \* at most MaxWipes times a node that was killed restarts, its storage wiped
    MaxMoves,       \* at most MaxMoves times a node goes to another shard
    MaxPulls,       \* at most MaxPulls times a node comes to hold another shard's weights in its storage
    MaxCuts,        \* at most MaxCuts times a node is cut off from all the others
    MaxLosses,      \* at most MaxLosses datagrams are lost to a node that is running and within reach
    MaxDuplicates,  \* at most MaxDuplicates datagrams come twice
    MaxInFlight     \* at most MaxInFlight datagrams are on their way at once

ASSUME /\ N \in Nat /\ N >= 2 /\ {S, MaxInFlight} \subseteq Nat \ {0}
       /\ {MaxKills, MaxRestarts, MaxWipes, MaxMoves, MaxPulls, MaxCuts, MaxLosses, MaxDuplicates} \subseteq Nat

Nodes == 0 .. N - 1
Shards == 0 .. S - 1
HomeShard(x) == x % S
NoDatagram == [kind |-> "none"]
NotInDatagram == 0   \* no entry carried for a node (a broken variant's alone)

VARIABLES
    is_running,       \* [x]: the node runs
    incarnation,      \* [x]: its start number, in its storage
    current_shard,    \* [x]: the shard it is on (in memory: home again when it starts)
    stored_shards,    \* [x]: the shards whose weights its storage holds
    cut_off,          \* the nodes cut off from all the others
    entry_history,    \* a ghost, [x]: what x's entry said each time, in the order said: under which start number
                      \* (incarnation), with which number within it, on which shard x is, and which shards' weights its
                      \* storage holds
    roster,           \* [y][x]: node y's entry of node x, a place in sayings[x]
    next_partner,     \* [x]: the node x gossips with next
    declared_failed,  \* [x][y]: x takes y as failed (the round reads it not; a broken variant's does)
    in_flight,        \* [a][b]: a's datagram on its way to b, an ask or an answer (kind), with the roster it carries
                      \* (entries); or NoDatagram
    kills, restarts, wipes, moves, pulls, cuts, losses, duplicates

node_state == <<is_running, incarnation, current_shard, stored_shards>>
counts == <<kills, restarts, wipes, moves, pulls, cuts, losses, duplicates>>
vars == <<node_state, cut_off, entry_history, roster, next_partner, declared_failed, in_flight, counts>>

\* the layout's entries: each node's first saying
LayoutEntries == [x \in Nodes |-> 1]
\* datagrams pass between a and b
CanReach(a, b) == a \notin cut_off /\ b \notin cut_off
\* the datagrams on their way
InFlightCount == Cardinality({p \in Nodes \X Nodes : in_flight[p[1]][p[2]] # NoDatagram})

-----------------------------------------------------------------------------
(* The rules. Each is an operator a broken variant may swap.                 *)

\* rule: what a node says of itself, made of its own state: where it is, and every shard its storage holds
OwnState(x, shard, stored) == [on_shard |-> shard, stored |-> stored]
\* one saying of x's entry
MakeEntry(x, its_incarnation, number, shard, stored) == [incarnation |-> its_incarnation, number |-> number,
                                                           on_shard |-> OwnState(x, shard, stored).on_shard,
                                                           stored |-> OwnState(x, shard, stored).stored]
\* rule: of two entries g, h of node x, the later is the one of the greater start number, then of the greater number
IsLater(x, g, h) == entry_history[x][g].incarnation > entry_history[x][h].incarnation
                    \/ (entry_history[x][g].incarnation = entry_history[x][h].incarnation
                        /\ entry_history[x][g].number > entry_history[x][h].number)
\* ... and a node takes an entry it hears in place of its own of that node when the heard one is later
TakesEntry(x, g, h) == IsLater(x, g, h)
\* rule: an entry is changed by its node alone: a node takes no entry of itself from the others ...
TakesOwnEntry == FALSE
\* ... but hearing one that is not the one it says and is not before it (it lost its start number with its storage),
\* it says its own state again above it
MustRaiseOwnEntry(x, h) == h # roster[x][x] /\ ~IsLater(x, roster[x][x], h)
\* rule: whom a node gossips with this period: the next in the fixed order, failed or not
GossipPartners(a) == {next_partner[a]}
\* rule: a node asked answers with its roster when it has something the asker did not carry
AnswersRoster(entries, held) == \E x \in Nodes : entries[x] # held[x]
\* what a datagram carries of a roster: all of it
EntriesInDatagram(r) == r

-----------------------------------------------------------------------------

Init ==
    /\ is_running = [x \in Nodes |-> TRUE]
    /\ incarnation = [x \in Nodes |-> 0]
    /\ current_shard = [x \in Nodes |-> HomeShard(x)]
    /\ stored_shards = [x \in Nodes |-> {HomeShard(x)}]
    /\ cut_off = {}
    /\ entry_history = [x \in Nodes |-> <<[incarnation |-> 0, number |-> 0, on_shard |-> HomeShard(x),
                                     stored |-> {HomeShard(x)}]>>]
    /\ roster = [y \in Nodes |-> LayoutEntries]
    /\ next_partner = [x \in Nodes |-> NextInRingExcept(N, x, x)]
    /\ declared_failed = [x \in Nodes |-> [y \in Nodes |-> FALSE]]
    /\ in_flight = [a \in Nodes |-> [b \in Nodes |-> NoDatagram]]
    /\ kills = 0 /\ restarts = 0 /\ wipes = 0 /\ moves = 0 /\ pulls = 0 /\ cuts = 0 /\ losses = 0 /\ duplicates = 0

\* a node changes its own entry: a new saying under its start number, the next number
UpdateOwnEntry(x, shard, stored) ==
    /\ entry_history' = [entry_history EXCEPT ![x] = Append(@, MakeEntry(x, entry_history[x][roster[x][x]].incarnation,
                                                               entry_history[x][roster[x][x]].number + 1, shard, stored))]
    /\ roster' = [roster EXCEPT ![x][x] = Len(entry_history[x]) + 1]

\* x goes to another shard (why, is ../../decisions/vacant-shards/'s)
Move(x, s) ==
    /\ is_running[x] /\ moves < MaxMoves /\ s # current_shard[x]
    /\ current_shard' = [current_shard EXCEPT ![x] = s]
    /\ UpdateOwnEntry(x, s, stored_shards[x])
    /\ moves' = moves + 1
    /\ UNCHANGED <<is_running, incarnation, stored_shards, cut_off, next_partner, declared_failed, in_flight, kills,
                   restarts, wipes, pulls, cuts, losses, duplicates>>

\* x comes to hold shard s's weights in its storage
PullWeights(x, s) ==
    /\ is_running[x] /\ pulls < MaxPulls /\ s \notin stored_shards[x]
    /\ stored_shards' = [stored_shards EXCEPT ![x] = stored_shards[x] \cup {s}]
    /\ UpdateOwnEntry(x, current_shard[x], stored_shards[x] \cup {s})
    /\ pulls' = pulls + 1
    /\ UNCHANGED <<is_running, incarnation, current_shard, cut_off, next_partner, declared_failed, in_flight, kills,
                   restarts, wipes, moves, cuts, losses, duplicates>>

\* x's period comes: it sends its roster to the next in the order. (To one that is down or out of reach it is lost
\* at once; a datagram of x's to t not yet come is overtaken: lost)
StartGossip(a) ==
    /\ is_running[a]
    /\ \E t \in GossipPartners(a) :
          /\ is_running[t] /\ CanReach(a, t) /\ in_flight[a][t] = NoDatagram => InFlightCount < MaxInFlight
          /\ in_flight' = [in_flight EXCEPT ![a][t] = IF is_running[t] /\ CanReach(a, t)
                                                      THEN [kind |-> "ask",
                                                            entries |-> EntriesInDatagram(roster[a])] ELSE NoDatagram]
          /\ next_partner' = [next_partner EXCEPT ![a] = NextInRingExcept(N, a, t)]
    /\ UNCHANGED <<node_state, cut_off, entry_history, roster, declared_failed, counts>>

\* a's datagram comes to b (and stays on its way, if `again`, one of the MaxDuplicates: it comes once more later). b
\* takes each entry that is later than its own of that node; of its own entry it takes none, but says it again above one
\* it hears that is not before it. Asked, it answers with its roster when it has something the asker did not carry (to
\* an asker that was killed since, the answer is lost at once). It hears a.
DatagramArrives(a, b, again) ==
    /\ in_flight[a][b] # NoDatagram /\ is_running[b] /\ CanReach(a, b) /\ (again => duplicates < MaxDuplicates)
    /\ LET entries == in_flight[a][b].entries
           merged == [x \in Nodes |-> IF entries[x] # NotInDatagram /\ (x # b \/ TakesOwnEntry)
                                         /\ TakesEntry(x, entries[x], roster[b][x])
                                      THEN entries[x] ELSE roster[b][x]]
           raises_own == entries[b] # NotInDatagram /\ MustRaiseOwnEntry(b, entries[b])
           new_incarnation == entry_history[b][entries[b]].incarnation + 1
           new_roster == IF raises_own THEN [merged EXCEPT ![b] = Len(entry_history[b]) + 1] ELSE merged
           answers == in_flight[a][b].kind = "ask" /\ is_running[a] /\ AnswersRoster(entries, new_roster)
           /\ (again /\ in_flight[b][a] = NoDatagram => InFlightCount < MaxInFlight)
       IN /\ IF raises_own
             THEN /\ entry_history' = [entry_history EXCEPT ![b]
                                    = Append(@, MakeEntry(b, new_incarnation, 0, current_shard[b], stored_shards[b]))]
                  /\ incarnation' = [incarnation EXCEPT ![b] = new_incarnation]
             ELSE UNCHANGED <<entry_history, incarnation>>
          /\ roster' = [roster EXCEPT ![b] = new_roster]
          /\ in_flight' = [in_flight EXCEPT
                              ![a][b] = IF again THEN in_flight[a][b] ELSE NoDatagram,
                              ![b][a] = IF answers THEN [kind |-> "answer", entries |-> EntriesInDatagram(new_roster)]
                                        ELSE in_flight[b][a]]
    /\ declared_failed' = [declared_failed EXCEPT ![b][a] = FALSE]
    /\ duplicates' = IF again THEN duplicates + 1 ELSE duplicates
    /\ UNCHANGED <<is_running, current_shard, stored_shards, cut_off, next_partner, kills, restarts, wipes, moves, pulls,
                   cuts, losses>>

\* a's datagram to b is lost, one of the MaxLosses
DatagramLost(a, b) ==
    /\ in_flight[a][b] # NoDatagram /\ losses < MaxLosses
    /\ in_flight' = [in_flight EXCEPT ![a][b] = NoDatagram]
    /\ losses' = losses + 1
    /\ UNCHANGED <<node_state, cut_off, entry_history, roster, next_partner, declared_failed, kills, restarts, wipes, moves,
                   pulls, cuts, duplicates>>

\* a takes b as failed: b is down or out of reach (PeerRecords's: asked, and no answer for the timeout)
DeclareFailed(a, b) ==
    /\ is_running[a] /\ a # b /\ ~declared_failed[a][b] /\ (~is_running[b] \/ ~CanReach(a, b))
    /\ declared_failed' = [declared_failed EXCEPT ![a][b] = TRUE]
    /\ UNCHANGED <<node_state, cut_off, entry_history, roster, next_partner, in_flight, counts>>

\* faults. A node that is killed loses what is in its memory and what is on its way to it
Kill(x) ==
    /\ is_running[x] /\ kills < MaxKills
    /\ is_running' = [is_running EXCEPT ![x] = FALSE]
    /\ current_shard' = [current_shard EXCEPT ![x] = HomeShard(x)]
    /\ roster' = [roster EXCEPT ![x] = LayoutEntries]
    /\ next_partner' = [next_partner EXCEPT ![x] = NextInRingExcept(N, x, x)]
    /\ declared_failed' = [declared_failed EXCEPT ![x] = [y \in Nodes |-> FALSE]]
    /\ in_flight' = [a \in Nodes |-> [b \in Nodes |-> IF b = x THEN NoDatagram ELSE in_flight[a][b]]]
    /\ kills' = kills + 1
    /\ UNCHANGED <<incarnation, stored_shards, cut_off, entry_history, restarts, wipes, moves, pulls, cuts, losses,
                   duplicates>>

\* x restarts, its storage whole: a start number one greater, its own entry derived anew (home, its storage),
\* the others' the layout's until it hears later ones
Restart(x) ==
    /\ ~is_running[x] /\ restarts < MaxRestarts
    /\ is_running' = [is_running EXCEPT ![x] = TRUE]
    /\ incarnation' = [incarnation EXCEPT ![x] = incarnation[x] + 1]
    /\ entry_history' = [entry_history EXCEPT ![x] = Append(@,
                                                MakeEntry(x, incarnation[x] + 1, 0, HomeShard(x), stored_shards[x]))]
    /\ roster' = [roster EXCEPT ![x] = [LayoutEntries EXCEPT ![x] = Len(entry_history[x]) + 1]]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<current_shard, stored_shards, cut_off, next_partner, declared_failed, in_flight, kills, wipes,
                   moves, pulls, cuts, losses, duplicates>>

\* x restarts, its storage wiped: it holds no weights and knows no start number of its own
RestartWiped(x) ==
    /\ ~is_running[x] /\ wipes < MaxWipes
    /\ is_running' = [is_running EXCEPT ![x] = TRUE]
    /\ incarnation' = [incarnation EXCEPT ![x] = 0]
    /\ stored_shards' = [stored_shards EXCEPT ![x] = {}]
    /\ entry_history' = [entry_history EXCEPT ![x] = Append(@, MakeEntry(x, 0, 0, HomeShard(x), {}))]
    /\ roster' = [roster EXCEPT ![x] = [LayoutEntries EXCEPT ![x] = Len(entry_history[x]) + 1]]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<current_shard, cut_off, next_partner, declared_failed, in_flight, kills, restarts, moves, pulls,
                   cuts, losses, duplicates>>

\* x is cut off from all the others, and what is on its way to or from it is lost; then joined again
CutOff(x) ==
    /\ cuts < MaxCuts /\ x \notin cut_off
    /\ cut_off' = cut_off \cup {x}
    /\ in_flight' = [a \in Nodes |-> [b \in Nodes |-> IF a = x \/ b = x THEN NoDatagram ELSE in_flight[a][b]]]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<node_state, entry_history, roster, next_partner, declared_failed, kills, restarts, wipes, moves, pulls,
                   losses, duplicates>>

Heal(x) ==
    /\ x \in cut_off
    /\ cut_off' = cut_off \ {x}
    /\ UNCHANGED <<node_state, entry_history, roster, next_partner, declared_failed, in_flight, counts>>

Next ==
    \/ \E a \in Nodes : StartGossip(a)
    \/ \E a, b \in Nodes : (\E again \in BOOLEAN : DatagramArrives(a, b, again)) \/ DatagramLost(a, b)
                           \/ DeclareFailed(a, b)
    \/ \E x \in Nodes, s \in Shards : Move(x, s) \/ PullWeights(x, s)
    \/ \E x \in Nodes : Kill(x) \/ Restart(x) \/ RestartWiped(x) \/ CutOff(x) \/ Heal(x)

\* a node that is running gossips once a period; a datagram to a node that is running and within reach comes unless it
\* is lost; a node cut off is joined again. (Nothing makes a node that was killed restart.) A node's period comes while
\* there is room on the network, if there is room again and again: strong fairness, for the room is MaxInFlight's alone
Fairness ==
    /\ \A a \in Nodes : SF_vars(StartGossip(a))
    /\ \A a, b \in Nodes : WF_vars(\E again \in BOOLEAN : DatagramArrives(a, b, again))
    /\ \A x \in Nodes : WF_vars(Heal(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

EntryAt(x, g) == entry_history[x][g]

TypeOK ==
    /\ is_running \in [Nodes -> BOOLEAN] /\ incarnation \in [Nodes -> Nat] /\ current_shard \in [Nodes -> Shards]
    /\ stored_shards \in [Nodes -> SUBSET Shards] /\ cut_off \subseteq Nodes
    /\ entry_history \in [Nodes -> Seq([incarnation : Nat, number : Nat, on_shard : Shards, stored : SUBSET Shards])]
    /\ \A y, x \in Nodes : roster[y][x] \in 1 .. Len(entry_history[x])
    /\ next_partner \in [Nodes -> Nodes] /\ \A x \in Nodes : next_partner[x] # x
    /\ declared_failed \in [Nodes -> [Nodes -> BOOLEAN]]
    /\ \A a, b \in Nodes : in_flight[a][b] = NoDatagram \/ (in_flight[a][b].kind \in {"ask", "answer"}
                                                             /\ \A x \in Nodes :
                                                                   in_flight[a][b].entries[x] \in 0 .. Len(entry_history[x]))
    \* what is on its way can come: to a node that is running, within reach (so nothing holds the room for good)
    /\ \A a, b \in Nodes : in_flight[a][b] # NoDatagram => is_running[b] /\ CanReach(a, b)
    /\ InFlightCount <= MaxInFlight
    /\ kills \in 0 .. MaxKills /\ restarts \in 0 .. MaxRestarts /\ wipes \in 0 .. MaxWipes /\ moves \in 0 .. MaxMoves
    /\ pulls \in 0 .. MaxPulls /\ cuts \in 0 .. MaxCuts /\ losses \in 0 .. MaxLosses
    /\ duplicates \in 0 .. MaxDuplicates

\* a node's own entry says no more than it has: where it is, and only weights its storage holds
SaysOnlyWhatItHas == \A x \in Nodes : is_running[x] => EntryAt(x, roster[x][x]).on_shard = current_shard[x]
                                                  /\ EntryAt(x, roster[x][x]).stored \subseteq stored_shards[x]
\* ... and all its storage holds
SaysAllItStores == \A x \in Nodes : is_running[x] => stored_shards[x] \subseteq EntryAt(x, roster[x][x]).stored

\* an entry a node holds is never put back to one said before it, while the node runs (what it held is lost when
\* it is killed)
NoOlderEntryReplacesNewer == [][\A y, x \in Nodes : is_running[y] /\ is_running'[y] => roster'[y][x] >= roster[y][x]]_vars

\* what an entry says: where its node is, and what its storage holds
StateAt(x, g) == <<EntryAt(x, g).on_shard, EntryAt(x, g).stored>>
\* while two nodes stay running, each comes to hold an entry of the other that says what the other's own says
EntriesReachEveryone ==
    \A x, y \in Nodes : <>[](is_running[x] /\ is_running[y]) => <>[](StateAt(x, roster[y][x]) = StateAt(x, roster[x][x]))
\* while two nodes stay running, they come to hold the same entry of every node, of one that was killed too: what
\* reached one of them reaches the other, with no third running node for it
RostersAgree == \A x, y, z \in Nodes : <>[](is_running[y] /\ is_running[z]) => <>[](roster[y][x] = roster[z][x])
\* two nodes on the same shard come to know each other there (whoever moved there)
ShardPeersKnowEachOther == \A y, z \in Nodes :
    y # z => (<>[](is_running[y] /\ is_running[z] /\ current_shard[y] = current_shard[z])
              => <>[](EntryAt(z, roster[y][z]).on_shard = current_shard[z]))
\* while some running node's storage holds a shard's weights, every running node comes to know one that does
HolderIsFound == \A s \in Shards, y \in Nodes :
    <>[](is_running[y] /\ \E x \in Nodes : is_running[x] /\ s \in stored_shards[x])
        => <>[](\E x \in Nodes : is_running[x] /\ s \in stored_shards[x] /\ s \in EntryAt(x, roster[y][x]).stored)

=============================================================================
