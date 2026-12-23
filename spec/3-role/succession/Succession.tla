------------------------------ MODULE Succession ------------------------------
(***************************************************************************)
(* Who holds the coordinator's role, a device's, which outlives requests.  *)
(* The coordinator is a role a node takes on: the nodes are in one order,  *)
(* the greatest id first; a node that can be spared from its shard and     *)
(* hears no coordinator takes the role over; a coordinator that hears a    *)
(* coordinator before it in the order steps down and goes back to being a  *)
(* node. Taking the role gives nothing up, so it is decided by silence     *)
(* alone, and a wrong judgement only makes a second coordinator. This      *)
(* module checks that the role settles from any holders: once the faults   *)
(* stop, exactly one node holds it, if any node that can hold it is up.    *)
(*                                                                         *)
(* No time, no messages: hears[a][b] says whether a hears b's polls now.   *)
(* The order is the nodes' numbers (any permutation of them is the same    *)
(* check). The wait by place (a node waits for those before it) only makes *)
(* a second coordinator rarer, so it is not modelled: a node may take the  *)
(* role over as soon as it hears no coordinator. What the protocol does    *)
(* while two coordinators are there is Integrated's (two coordinators      *)
(* are safe).                                                              *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,      \* nodes
    F,      \* at most F nodes stop
    CUTS,   \* at most CUTS times a node stops hearing another
    MIS,    \* at most MIS times a node takes the role over while it hears a coordinator (misjudged silence)
    PINS    \* at most PINS times a node's being spare changes by itself (its shard's other nodes come and go)

Nodes == 0 .. N - 1

VARIABLES
    up,     \* up[n]: the node runs
    role,   \* role[n]: "node" or "coordinator"
    spare,  \* spare[n]: as a node, it can leave its shard (its memory is empty, or a node of its
            \* shard before it in the guard's order is there); a coordinator's own is not looked at
    hears,  \* hears[a][b]: a hears b
    stops, cuts, misjudgedTakeOvers, spareChanges

vars == <<up, role, spare, hears, stops, cuts, misjudgedTakeOvers, spareChanges>>

Coordinators == {n \in Nodes : up[n] /\ role[n] = "coordinator"}

\* n hears a coordinator other than itself
HearsCoordinator(n) == \E c \in Coordinators : c # n /\ hears[n][c]

\* a node that could hold the role is up: a coordinator, or a spare node
Feasible == \E n \in Nodes : up[n] /\ (role[n] = "coordinator" \/ spare[n])

Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ role \in [Nodes -> {"node", "coordinator"}]     \* whoever holds it as a request comes: it outlives requests
    /\ spare \in [Nodes -> BOOLEAN]
    /\ hears = [a \in Nodes |-> [b \in Nodes |-> TRUE]]
    /\ stops = 0 /\ cuts = 0 /\ misjudgedTakeOvers = 0 /\ spareChanges = 0

\* take over: an up, spare node that hears no coordinator becomes the coordinator
TakeOver(n) ==
    /\ up[n] /\ role[n] = "node" /\ spare[n] /\ ~HearsCoordinator(n)
    /\ role' = [role EXCEPT ![n] = "coordinator"]
    /\ UNCHANGED <<up, spare, hears, stops, cuts, misjudgedTakeOvers, spareChanges>>

\* a misjudged silence: it takes the role over though it hears a coordinator
MisTakeOver(n) ==
    /\ misjudgedTakeOvers < MIS /\ up[n] /\ role[n] = "node" /\ spare[n] /\ HearsCoordinator(n)
    /\ role' = [role EXCEPT ![n] = "coordinator"]
    /\ misjudgedTakeOvers' = misjudgedTakeOvers + 1
    /\ UNCHANGED <<up, spare, hears, stops, cuts, spareChanges>>

\* step down: a coordinator that hears a coordinator before it in the order stops; it goes back to being a node
\* with its memory empty, so it is spare. The greatest id first (Integrated's Order)
Before(d, c) == d > c
StepDown(c) ==
    /\ up[c] /\ role[c] = "coordinator"
    /\ \E d \in Coordinators : d # c /\ Before(d, c) /\ hears[c][d]
    /\ role' = [role EXCEPT ![c] = "node"]
    /\ spare' = [spare EXCEPT ![c] = TRUE]
    /\ UNCHANGED <<up, hears, stops, cuts, misjudgedTakeOvers, spareChanges>>

\* faults and the world
Stop(n) ==
    /\ stops < F /\ up[n]
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ stops' = stops + 1
    /\ UNCHANGED <<role, spare, hears, cuts, misjudgedTakeOvers, spareChanges>>

Cut(a, b) ==
    /\ cuts < CUTS /\ a # b /\ hears[a][b]
    /\ hears' = [hears EXCEPT ![a][b] = FALSE]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, role, spare, stops, misjudgedTakeOvers, spareChanges>>

Heal(a, b) ==
    /\ ~hears[a][b]
    /\ hears' = [hears EXCEPT ![a][b] = TRUE]
    /\ UNCHANGED <<up, role, spare, stops, cuts, misjudgedTakeOvers, spareChanges>>

Pin(n) ==
    /\ spareChanges < PINS /\ role[n] = "node"
    /\ spare' = [spare EXCEPT ![n] = ~spare[n]]
    /\ spareChanges' = spareChanges + 1
    /\ UNCHANGED <<up, role, hears, stops, cuts, misjudgedTakeOvers>>

Next ==
    \/ \E n \in Nodes : TakeOver(n)
    \/ \E n \in Nodes : MisTakeOver(n)
    \/ \E c \in Nodes : StepDown(c)
    \/ \E n \in Nodes : Stop(n)
    \/ \E a, b \in Nodes : Cut(a, b)
    \/ \E a, b \in Nodes : Heal(a, b)
    \/ \E n \in Nodes : Pin(n)

\* the protocol's own acts are taken when they can be; a cut heals
Fairness ==
    /\ \A n \in Nodes : WF_vars(TakeOver(n))
    /\ \A c \in Nodes : WF_vars(StepDown(c))
    /\ \A a, b \in Nodes : WF_vars(Heal(a, b))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ role \in [Nodes -> {"node", "coordinator"}]
    /\ spare \in [Nodes -> BOOLEAN] /\ hears \in [Nodes -> [Nodes -> BOOLEAN]]

\* once the faults stop and a node that can hold the role stays up, exactly one node holds it
Settles == <>[]Feasible => <>[](Cardinality(Coordinators) = 1)

\* while the faults go on the role is never left empty for good: whenever none holds it and a
\* spare node is up, one holds it later (or no spare node is up any longer)
Refilled == [](Coordinators = {} /\ Feasible => <>(Coordinators # {} \/ ~Feasible))

=============================================================================
