------------------------------- MODULE Roster -------------------------------
(***************************************************************************)
(* The roster, by datagrams: how a node comes to know whom to ask.         *)
(*                                                                         *)
(* Every node keeps a roster, one entry a node: where that node is (which  *)
(* shard) and which shards' weights its storage holds. An entry is changed *)
(* by the node it is of alone, and derived from that node's own state: it  *)
(* says no more than the node has, and all its storage holds. Two entries  *)
(* of a node are ordered by the node's start number (kept in its storage), *)
(* then by the number it gives its entries within that start. Every node,  *)
(* once a period, exchanges rosters with one other node, the next in a     *)
(* fixed order, nodes taken as absent included: it sends its roster, and   *)
(* the other takes what is later and answers with what it has later. No    *)
(* coordinator is in it. The roster only says whom to ask; what is         *)
(* concluded is concluded on the node's own answer, which is not here.     *)
(*                                                                         *)
(* A node that starts again derives its own entry anew (it is back on its  *)
(* home shard, its storage as it was) under a start number one greater,    *)
(* and has the others' entries back from the nodes it exchanges with. One  *)
(* whose storage was emptied has lost its start number too: it starts      *)
(* under start number 0, as the layout's entries are, and whenever it      *)
(* hears an entry of its own that is not the one it says and is not before *)
(* it (a tie counts), it says its own state again above that one.          *)
(*                                                                         *)
(* Datagrams are lost, repeated, late and out of order; a node is cut off  *)
(* for a while; nodes stop and start again, storages emptied or not. What  *)
(* each node said, and in which order, is a ghost (`log`): an entry is    *)
(* the place of the saying it carries in its node's log, and a later       *)
(* saying has a later place. The rule reads only what the entry carries    *)
(* (start, number, what it says), never the place.                         *)
(*                                                                         *)
(* No quantities: how big a roster is and how soon it spreads is the       *)
(* mathematical model's. The premise is the network's and the nodes' own   *)
(* acts (Fairness): a node that is up exchanges once a period, a datagram  *)
(* to a node that is up and within reach comes unless it is lost, and a    *)
(* node cut off is joined again. A world holds at most MSGS datagrams on   *)
(* their way at once (so that it is small): a node whose period comes      *)
(* while the network is full sends when there is room, and room comes      *)
(* (strong fairness).                                                      *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets

CONSTANTS
    N,         \* the nodes: 0 .. N - 1
    SHARDS,    \* the shards: 0 .. SHARDS - 1; node x's home is x % SHARDS, and its storage holds that shard's weights
    F,         \* at most F times a node stops
    RESTARTS,  \* at most RESTARTS times a node that stopped starts again, its storage whole
    WIPES,     \* at most WIPES times a node that stopped starts again, its storage emptied
    MOVES,     \* at most MOVES times a node goes to another shard
    PULLS,     \* at most PULLS times a node comes to hold another shard's weights in its storage
    CUTS,      \* at most CUTS times a node is cut off from all the others
    LOSSES,    \* at most LOSSES datagrams are lost to a node that is up and within reach
    DUPS,      \* at most DUPS datagrams come twice
    MSGS       \* at most MSGS datagrams are on their way at once

Nodes == 0 .. N - 1
Shards == 0 .. SHARDS - 1
Home(x) == x % SHARDS
NONE == [k |-> "none"]
NOTHING == 0          \* no entry carried for a node (a broken variant's alone)

VARIABLES
    up,        \* up[x]: the node runs
    boot,      \* boot[x]: its start number, in its storage
    shard,     \* shard[x]: the shard it is on (in memory: home again when it starts)
    store,     \* store[x]: the shards whose weights its storage holds
    cut,       \* the nodes cut off from all the others
    log,       \* ghost: log[x], every saying of x's entry, in the order said: [b (start), s (number), sh, st]
    ros,       \* ros[y][x]: node y's entry of node x, a place in log[x]
    turn,      \* turn[x]: the node x exchanges with next
    absent,    \* absent[x][y]: x takes y as absent (the round reads it not; a broken variant's does)
    net,       \* net[a][b]: a's datagram on its way to b: NONE, or [k: "ask" or "answer", r: the roster it carries]
    stops, restarts, wipes, moves, pulls, cuts, losses, dups

node == <<up, boot, shard, store>>
counts == <<stops, restarts, wipes, moves, pulls, cuts, losses, dups>>
vars == <<up, boot, shard, store, cut, log, ros, turn, absent, net, stops, restarts, wipes, moves, pulls, cuts, losses,
          dups>>

\* the layout's entries: each node's first saying
LayoutRow == [x \in Nodes |-> 1]
\* the node after t in the fixed order, a left out
After(a, t) == IF (t + 1) % N = a THEN (t + 2) % N ELSE (t + 1) % N
\* datagrams pass between a and b
Whole(a, b) == a \notin cut /\ b \notin cut
\* the datagrams on their way
InFlight == Cardinality({p \in Nodes \X Nodes : net[p[1]][p[2]] # NONE})

-----------------------------------------------------------------------------
(* The rules. Each is an operator a broken variant may swap.               *)

\* rule: what a node says of itself, made of its own state: where it is, and every shard its storage holds
Told(x, sh, st) == [sh |-> sh, st |-> st]
\* a saying of x's entry, as a record of x's log
Saying(x, b, s, sh, st) == [b |-> b, s |-> s, sh |-> Told(x, sh, st).sh, st |-> Told(x, sh, st).st]
\* rule: of two entries g, h of node x, the later is the one of the greater start number, then of the greater number
Later(x, g, h) == log[x][g].b > log[x][h].b \/ (log[x][g].b = log[x][h].b /\ log[x][g].s > log[x][h].s)
\* ... and a node takes an entry it hears in place of its own of that node when the heard one is later
Takes(x, g, h) == Later(x, g, h)
\* rule: an entry is changed by its node alone: a node takes no entry of itself from the others ...
TakesItself == FALSE
\* ... but hearing one that is not the one it says and is not before it (it lost its start number with its storage),
\* it says its own state again above it
Learns(x, h) == h # ros[x][x] /\ ~Later(x, ros[x][x], h)
\* rule: whom a node exchanges with this period: the next in the fixed order, absent or not
Targets(a) == {turn[a]}
\* rule: a node asked answers with its roster when it has something the asker did not carry
Answers(m, row) == \E x \in Nodes : m[x] # row[x]
\* what a datagram carries of a roster: all of it
Carried(r) == r

-----------------------------------------------------------------------------

Init ==
    /\ up = [x \in Nodes |-> TRUE]
    /\ boot = [x \in Nodes |-> 0]
    /\ shard = [x \in Nodes |-> Home(x)]
    /\ store = [x \in Nodes |-> {Home(x)}]
    /\ cut = {}
    /\ log = [x \in Nodes |-> <<[b |-> 0, s |-> 0, sh |-> Home(x), st |-> {Home(x)}]>>]
    /\ ros = [y \in Nodes |-> LayoutRow]
    /\ turn = [x \in Nodes |-> After(x, x)]
    /\ absent = [x \in Nodes |-> [y \in Nodes |-> FALSE]]
    /\ net = [a \in Nodes |-> [b \in Nodes |-> NONE]]
    /\ stops = 0 /\ restarts = 0 /\ wipes = 0 /\ moves = 0 /\ pulls = 0 /\ cuts = 0 /\ losses = 0 /\ dups = 0

\* a node changes its own entry: a new saying under its start number, the next number
SayAgain(x, sh, st) ==
    /\ log' = [log EXCEPT ![x] = Append(@, Saying(x, log[x][ros[x][x]].b, log[x][ros[x][x]].s + 1, sh, st))]
    /\ ros' = [ros EXCEPT ![x][x] = Len(log[x]) + 1]

\* x goes to another shard (it leaves its own, is assigned, takes the role up or gives it back: here only where)
Move(x, s) ==
    /\ up[x] /\ moves < MOVES /\ s # shard[x]
    /\ shard' = [shard EXCEPT ![x] = s]
    /\ SayAgain(x, s, store[x])
    /\ moves' = moves + 1
    /\ UNCHANGED <<up, boot, store, cut, turn, absent, net, stops, restarts, wipes, pulls, cuts, losses, dups>>

\* x comes to hold shard s's weights in its storage
Pull(x, s) ==
    /\ up[x] /\ pulls < PULLS /\ s \notin store[x]
    /\ store' = [store EXCEPT ![x] = store[x] \cup {s}]
    /\ SayAgain(x, shard[x], store[x] \cup {s})
    /\ pulls' = pulls + 1
    /\ UNCHANGED <<up, boot, shard, cut, turn, absent, net, stops, restarts, wipes, moves, cuts, losses, dups>>

\* x's period comes: it sends its roster to the next in the order. (To one that is down or out of reach it is lost
\* at once; a datagram of x's to t not yet come is overtaken: lost)
Exchange(a) ==
    /\ up[a]
    /\ \E t \in Targets(a) :
          /\ up[t] /\ Whole(a, t) /\ net[a][t] = NONE => InFlight < MSGS
          /\ net' = [net EXCEPT ![a][t] = IF up[t] /\ Whole(a, t) THEN [k |-> "ask", r |-> Carried(ros[a])] ELSE NONE]
          /\ turn' = [turn EXCEPT ![a] = After(a, t)]
    /\ UNCHANGED <<node, cut, log, ros, absent, counts>>

\* a's datagram comes to b (and stays on its way, if `again`, one of the DUPS: it comes once more later). b takes each entry that is
\* later than its own of that node; of its own entry it takes none, but says it again above one it hears that is not
\* before it. Asked, it answers with its roster when it has something the asker did not carry (to an asker that has
\* stopped since, the answer is lost at once). It hears a.
Arrives(a, b, again) ==
    /\ net[a][b] # NONE /\ up[b] /\ Whole(a, b) /\ (again => dups < DUPS)
    /\ LET m == net[a][b].r
           row == [x \in Nodes |-> IF m[x] # NOTHING /\ (x # b \/ TakesItself) /\ Takes(x, m[x], ros[b][x])
                                   THEN m[x] ELSE ros[b][x]]
           learn == m[b] # NOTHING /\ Learns(b, m[b])
           nb == log[b][m[b]].b + 1
           new == IF learn THEN [row EXCEPT ![b] = Len(log[b]) + 1] ELSE row
           answer == net[a][b].k = "ask" /\ up[a] /\ Answers(m, new) /\ (again /\ net[b][a] = NONE => InFlight < MSGS)
       IN /\ IF learn
             THEN /\ log' = [log EXCEPT ![b] = Append(@, Saying(b, nb, 0, shard[b], store[b]))]
                  /\ boot' = [boot EXCEPT ![b] = nb]
             ELSE UNCHANGED <<log, boot>>
          /\ ros' = [ros EXCEPT ![b] = new]
          /\ net' = [net EXCEPT ![a][b] = IF again THEN net[a][b] ELSE NONE,
                                ![b][a] = IF answer THEN [k |-> "answer", r |-> Carried(new)] ELSE net[b][a]]
    /\ absent' = [absent EXCEPT ![b][a] = FALSE]
    /\ dups' = IF again THEN dups + 1 ELSE dups
    /\ UNCHANGED <<up, shard, store, cut, turn, stops, restarts, wipes, moves, pulls, cuts, losses>>

\* a's datagram to b is lost, one of the LOSSES
Lost(a, b) ==
    /\ net[a][b] # NONE /\ losses < LOSSES
    /\ net' = [net EXCEPT ![a][b] = NONE]
    /\ losses' = losses + 1
    /\ UNCHANGED <<node, cut, log, ros, turn, absent, stops, restarts, wipes, moves, pulls, cuts, dups>>

\* a takes b as absent: b is down or out of reach (Evidence's: asked, and no answer for the timeout)
TakenAbsent(a, b) ==
    /\ up[a] /\ a # b /\ ~absent[a][b] /\ (~up[b] \/ ~Whole(a, b))
    /\ absent' = [absent EXCEPT ![a][b] = TRUE]
    /\ UNCHANGED <<node, cut, log, ros, turn, net, counts>>

\* faults. A node that stops loses what is in its memory and what is on its way to it
Stop(x) ==
    /\ up[x] /\ stops < F
    /\ up' = [up EXCEPT ![x] = FALSE]
    /\ shard' = [shard EXCEPT ![x] = Home(x)]
    /\ ros' = [ros EXCEPT ![x] = LayoutRow]
    /\ turn' = [turn EXCEPT ![x] = After(x, x)]
    /\ absent' = [absent EXCEPT ![x] = [y \in Nodes |-> FALSE]]
    /\ net' = [a \in Nodes |-> [b \in Nodes |-> IF b = x THEN NONE ELSE net[a][b]]]
    /\ stops' = stops + 1
    /\ UNCHANGED <<boot, store, cut, log, restarts, wipes, moves, pulls, cuts, losses, dups>>

\* x starts again, its storage whole: a start number one greater, its own entry derived anew (home, its storage),
\* the others' the layout's until it hears later ones
Start(x) ==
    /\ ~up[x] /\ restarts < RESTARTS
    /\ up' = [up EXCEPT ![x] = TRUE]
    /\ boot' = [boot EXCEPT ![x] = boot[x] + 1]
    /\ log' = [log EXCEPT ![x] = Append(@, Saying(x, boot[x] + 1, 0, Home(x), store[x]))]
    /\ ros' = [ros EXCEPT ![x] = [LayoutRow EXCEPT ![x] = Len(log[x]) + 1]]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<shard, store, cut, turn, absent, net, stops, wipes, moves, pulls, cuts, losses, dups>>

\* x starts again, its storage emptied: it holds no weights and knows no start number of its own
StartEmptied(x) ==
    /\ ~up[x] /\ wipes < WIPES
    /\ up' = [up EXCEPT ![x] = TRUE]
    /\ boot' = [boot EXCEPT ![x] = 0]
    /\ store' = [store EXCEPT ![x] = {}]
    /\ log' = [log EXCEPT ![x] = Append(@, Saying(x, 0, 0, Home(x), {}))]
    /\ ros' = [ros EXCEPT ![x] = [LayoutRow EXCEPT ![x] = Len(log[x]) + 1]]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<shard, cut, turn, absent, net, stops, restarts, moves, pulls, cuts, losses, dups>>

\* x is cut off from all the others, and what is on its way to or from it is lost; then joined again
Cut(x) ==
    /\ cuts < CUTS /\ x \notin cut
    /\ cut' = cut \cup {x}
    /\ net' = [a \in Nodes |-> [b \in Nodes |-> IF a = x \/ b = x THEN NONE ELSE net[a][b]]]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<node, log, ros, turn, absent, stops, restarts, wipes, moves, pulls, losses, dups>>

Heal(x) ==
    /\ x \in cut
    /\ cut' = cut \ {x}
    /\ UNCHANGED <<node, log, ros, turn, absent, net, counts>>

Next ==
    \/ \E a \in Nodes : Exchange(a)
    \/ \E a, b \in Nodes : (\E again \in BOOLEAN : Arrives(a, b, again)) \/ Lost(a, b) \/ TakenAbsent(a, b)
    \/ \E x \in Nodes, s \in Shards : Move(x, s) \/ Pull(x, s)
    \/ \E x \in Nodes : Stop(x) \/ Start(x) \/ StartEmptied(x) \/ Cut(x) \/ Heal(x)

\* a node that is up exchanges once a period; a datagram to a node that is up and within reach comes unless it is
\* lost; a node cut off is joined again. (Nothing makes a node that stopped start again.) A node's period comes while
\* there is room on the network, if there is room again and again: strong fairness, for the room is MSGS's alone
Fairness ==
    /\ \A a \in Nodes : SF_vars(Exchange(a))
    /\ \A a, b \in Nodes : WF_vars(\E again \in BOOLEAN : Arrives(a, b, again))
    /\ \A x \in Nodes : WF_vars(Heal(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

Entry(x, g) == log[x][g]

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ boot \in [Nodes -> Nat] /\ shard \in [Nodes -> Shards]
    /\ store \in [Nodes -> SUBSET Shards] /\ cut \subseteq Nodes
    /\ \A y, x \in Nodes : ros[y][x] \in 1 .. Len(log[x])
    /\ turn \in [Nodes -> Nodes] /\ \A x \in Nodes : turn[x] # x
    /\ absent \in [Nodes -> [Nodes -> BOOLEAN]]
    /\ \A a, b \in Nodes : net[a][b] = NONE \/ (net[a][b].k \in {"ask", "answer"}
                                                 /\ \A x \in Nodes : net[a][b].r[x] \in 0 .. Len(log[x]))
    \* what is on its way can come: to a node that is up, within reach (so nothing holds the room for good)
    /\ \A a, b \in Nodes : net[a][b] # NONE => up[b] /\ Whole(a, b)
    /\ InFlight <= MSGS

\* a node's own entry says no more than it has: where it is, and only weights its storage holds
SaysNoMore == \A x \in Nodes : up[x] => Entry(x, ros[x][x]).sh = shard[x] /\ Entry(x, ros[x][x]).st \subseteq store[x]
\* ... and all its storage holds
SaysAll == \A x \in Nodes : up[x] => store[x] \subseteq Entry(x, ros[x][x]).st

\* an entry a node holds is never put back to one said before it, while the node runs (what it held is lost when
\* it stops)
NoOldOverNew == [][\A y, x \in Nodes : up[y] /\ up'[y] => ros'[y][x] >= ros[y][x]]_vars

\* what an entry says: where its node is, and what its storage holds
Says(x, g) == <<Entry(x, g).sh, Entry(x, g).st>>
\* while two nodes stay up, each comes to hold an entry of the other that says what the other's own says
Reaches == \A x, y \in Nodes : <>[](up[x] /\ up[y]) => <>[](Says(x, ros[y][x]) = Says(x, ros[x][x]))
\* while two nodes stay up, they come to hold the same entry of every node, of one that stopped too: what reached
\* one of them reaches the other, with no third node up for it
Agree == \A x, y, z \in Nodes : <>[](up[y] /\ up[z]) => <>[](ros[y][x] = ros[z][x])
\* two nodes on the same shard come to know each other there (whoever moved there, coordinator or none)
SameShard == \A y, z \in Nodes :
    y # z => (<>[](up[y] /\ up[z] /\ shard[y] = shard[z]) => <>[](Entry(z, ros[y][z]).sh = shard[z]))
\* while some up node's storage holds a shard's weights, every up node comes to know one that does
Found == \A s \in Shards, y \in Nodes :
    <>[](up[y] /\ \E x \in Nodes : up[x] /\ s \in store[x])
        => <>[](\E x \in Nodes : up[x] /\ s \in store[x] /\ s \in Entry(x, ros[y][x]).st)

=============================================================================
