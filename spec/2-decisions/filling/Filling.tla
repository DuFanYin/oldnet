------------------------------- MODULE Filling -------------------------------
(***************************************************************************)
(* How a shard with no node comes to have one, with nobody to assign it:   *)
(* each node decides for itself, by its own roster.                        *)
(*                                                                         *)
(* A node is on one shard at any time. It takes a shard as empty when none *)
(* of the nodes its roster has there is one it takes as up, and a node as  *)
(* spare when one of a lower id is up on the same shard. All the pairs of  *)
(* a spare node and an empty shard stand in one order, the same for every  *)
(* node, and are taken from the first down, each node and each shard once. *)
(* A node that finds itself in a pair so taken goes there at once: it      *)
(* waits for nothing, and nobody tells it. But it goes only if one of a    *)
(* lower id that is up there, by its roster, last told it itself that it   *)
(* is on this shard: what a roster holds of a node nobody heard from is    *)
(* the layout, no word of that node's. That word may be old.               *)
(*                                                                         *)
(* The nodes' rosters differ, and each may be old. Two may go to one shard *)
(* then, and one of them is spare there: a move more, and no more than     *)
(* that. That every node's word comes to every other is taken as given     *)
(* (Listed, ../../4-exchange/roster/), and so is that a node that stopped  *)
(* is taken as absent in the end, and one that is up is not, but by        *)
(* mistake (Absent, ../../5-evidence/hearsay/). Weights are Storage's, and *)
(* the request is Keep's.                                                  *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,      \* nodes; node n's home shard is n % S
    S,      \* shards
    F, RS,  \* at most F stops, at most RS restarts
    MIS,    \* at most MIS times a node takes one that is up as absent
    CUTS,   \* at most CUTS times a node is cut off from the rest
    ANYWHERE, \* the nodes start on any shards, each roster the layout's (else each node is at home)
    WORK    \* how far a node may come in the request while it is on a shard (0: not modelled; for a broken variant)

VARIABLES
    up,      \* up[n]: it is up
    shard,   \* shard[n]: the shard it is on
    ros,     \* ros[m][n]: the shard m's roster has n on
    absent,  \* absent[m]: the nodes m takes as absent
    word,    \* word[m][n]: the shard n, of a lower id, last told m itself that it is on (NONE: it told m nothing)
    far,     \* far[n]: how far it is in the request
    iso,     \* the node cut off from the rest, {} for none
    stops, restarts, mistakes, cuts

faults == <<stops, restarts, mistakes, cuts>>
vars == <<up, shard, ros, absent, word, far, iso, faults>>

NONE == -1
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Home(n) == n % S
Reach(a, b) == (a \in iso) = (b \in iso)

-----------------------------------------------------------------------------
(* What m makes of its roster                                              *)

Where(m, n) == IF n = m THEN shard[m] ELSE ros[m][n]
\* rule: a node counts for its shard while it is not taken as absent
There(m, n) == n = m \/ n \notin absent[m]
EmptyTo(m) == {q \in Shards : \A n \in Nodes : There(m, n) => Where(m, n) # q}
\* rule: of the nodes of a shard, the one of the lowest id stays
Lower(y, x) == y < x
\* ... as a roster has it
Before(y, x) == y < x
SpareTo(m) == {x \in Nodes : There(m, x) /\ \E y \in Nodes : y # x /\ There(m, y) /\ Before(y, x)
                                                            /\ Where(m, y) = Where(m, x)}
\* the order of the pairs, the same for all: any one does
Key(x, q) == ((x + q) % S) * N * S + x * S + q
RECURSIVE Taken(_, _)
Taken(X, Q) ==
    IF X = {} \/ Q = {} THEN {}
    ELSE LET first == CHOOSE pr \in X \X Q : \A r \in X \X Q : Key(pr[1], pr[2]) <= Key(r[1], r[2])
         IN {first} \cup Taken(X \ {first[1]}, Q \ {first[2]})
\* rule: where m goes: to the shard it is paired with, if any
GoesTo(m) == {pr[2] : pr \in {r \in Taken(SpareTo(m), EmptyTo(m)) : r[1] = m}}
\* rule: a node leaves its shard on the word of a node of a lower id that is up there: the last that node said itself
MayGo(m) == \E y \in Nodes : y # m /\ There(m, y) /\ Where(m, y) = shard[m] /\ word[m][y] = shard[m]

-----------------------------------------------------------------------------
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ shard \in IF ANYWHERE THEN [Nodes -> Shards] ELSE {[n \in Nodes |-> Home(n)]}
    /\ ros = [m \in Nodes |-> [n \in Nodes |-> Home(n)]]
    /\ absent = [m \in Nodes |-> {}]
    /\ word = [m \in Nodes |-> [n \in Nodes |-> NONE]]
    /\ far = [n \in Nodes |-> 0]
    /\ iso = {}
    /\ stops = 0 /\ restarts = 0 /\ mistakes = 0 /\ cuts = 0

\* m hears n itself: where it is now
Hear(m, n) ==
    /\ m # n /\ up[m] /\ up[n] /\ Reach(m, n)
    /\ ros' = [ros EXCEPT ![m][n] = shard[n]]
    /\ absent' = [absent EXCEPT ![m] = @ \ {n}]
    /\ word' = [word EXCEPT ![m][n] = IF Lower(n, m) THEN shard[n] ELSE NONE]
    /\ UNCHANGED <<up, shard, far, iso, faults>>

\* m hears of n, from others: where it is, and that it is up; no word of n's own to m
HearOf(m, n) ==
    /\ m # n /\ up[m] /\ up[n] /\ Reach(m, n)
    /\ ros' = [ros EXCEPT ![m][n] = shard[n]]
    /\ absent' = [absent EXCEPT ![m] = @ \ {n}]
    /\ UNCHANGED <<up, shard, word, far, iso, faults>>

\* m takes n as absent: it stopped, or is cut off from m
TakeAbsent(m, n) ==
    /\ m # n /\ up[m] /\ n \notin absent[m] /\ (~up[n] \/ ~Reach(m, n))
    /\ absent' = [absent EXCEPT ![m] = @ \cup {n}]
    /\ UNCHANGED <<up, shard, ros, word, far, iso, faults>>

\* m goes where its roster sends it, on the word of one that stays
Go(m) ==
    /\ up[m] /\ MayGo(m)
    /\ \E q \in GoesTo(m) : shard' = [shard EXCEPT ![m] = q]
    /\ far' = [far EXCEPT ![m] = 0]
    /\ UNCHANGED <<up, ros, absent, word, iso, faults>>

\* m goes a step on in the request
Work(m) ==
    /\ up[m] /\ far[m] < WORK
    /\ far' = [far EXCEPT ![m] = @ + 1]
    /\ UNCHANGED <<up, shard, ros, absent, word, iso, faults>>

Heal ==
    /\ iso # {} /\ iso' = {}
    /\ UNCHANGED <<up, shard, ros, absent, word, far, faults>>

-----------------------------------------------------------------------------
(* Faults                                                                  *)

Stop(n) ==
    /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ ros' = [ros EXCEPT ![n] = [x \in Nodes |-> Home(x)]]
    /\ absent' = [absent EXCEPT ![n] = {}]
    /\ word' = [word EXCEPT ![n] = [x \in Nodes |-> NONE]]
    /\ far' = [far EXCEPT ![n] = 0]
    /\ stops' = stops + 1
    /\ UNCHANGED <<shard, iso, restarts, mistakes, cuts>>

\* at home, its memory empty: its roster is the layout's
Restart(n) ==
    /\ ~up[n] /\ restarts < RS
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ shard' = [shard EXCEPT ![n] = Home(n)]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<ros, absent, word, far, iso, stops, mistakes, cuts>>

Mistake(m, n) ==
    /\ mistakes < MIS /\ m # n /\ up[m] /\ up[n] /\ n \notin absent[m]
    /\ absent' = [absent EXCEPT ![m] = @ \cup {n}]
    /\ mistakes' = mistakes + 1
    /\ UNCHANGED <<up, shard, ros, word, far, iso, stops, restarts, cuts>>

Cut(n) ==
    /\ cuts < CUTS /\ iso = {} /\ up[n]
    /\ iso' = {n}
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, shard, ros, absent, word, far, stops, restarts, mistakes>>

-----------------------------------------------------------------------------
Goes == \E m \in Nodes : Go(m)
Next ==
    \/ \E m, n \in Nodes : Hear(m, n) \/ HearOf(m, n) \/ TakeAbsent(m, n) \/ Mistake(m, n)
    \/ Goes \/ Heal
    \/ \E n \in Nodes : Stop(n) \/ Restart(n) \/ Cut(n) \/ Work(n)

\* every node is heard again and again by every other, and one that stopped is taken as absent; a cut heals
Fairness ==
    /\ \A m, n \in Nodes : WF_vars(Hear(m, n)) /\ WF_vars(~up[n] /\ TakeAbsent(m, n))
    /\ \A m \in Nodes : WF_vars(Go(m))
    /\ WF_vars(Heal)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ shard \in [Nodes -> Shards] /\ ros \in [Nodes -> [Nodes -> Shards]]
    /\ absent \in [Nodes -> SUBSET Nodes] /\ far \in [Nodes -> 0 .. WORK]
    /\ word \in [Nodes -> [Nodes -> Shards \cup {NONE}]]
    /\ \A m \in Nodes : Cardinality(GoesTo(m)) <= 1 /\ m \notin absent[m]

\* a node up for each shard, and none besides
Feasible == Cardinality({n \in Nodes : up[n]}) >= S
Occupied(q) == \E n \in Nodes : up[n] /\ shard[n] = q

\* if as many nodes as there are shards stay up from some time on, every shard has a node from some time on
Filled == <>[]Feasible => <>[](\A q \in Shards : Occupied(q))
\* moves come to an end, in any world
MovesEnd == <>[][~Goes]_vars
\* (in worlds with no stop) a move leaves no shard without a node
NoneEmptied == [][\A q \in Shards : Occupied(q) => Occupied(q)']_vars

=============================================================================
