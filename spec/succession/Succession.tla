------------------------------ MODULE Succession ------------------------------
(***************************************************************************)
(* Who holds a request's client role. The client is a role a node takes  *)
(* on: the nodes are in one order, fixed by the request's name; a node    *)
(* that can be spared from its shard and hears no client takes the role  *)
(* over; a client that hears a client before it in the order yields and  *)
(* goes back to being a node. Taking the role gives nothing up, so it is  *)
(* decided by silence alone, and a wrong judgement only makes a second    *)
(* client. This module checks that the role settles: once the faults     *)
(* stop, exactly one node holds it, if any node that can hold it is up.   *)
(*                                                                         *)
(* No time, no messages: hears[a][b] says whether a hears b's polls now.  *)
(* The order is the nodes' numbers (any permutation of them is the same   *)
(* check). The wait by place (a node waits for those before it) only     *)
(* makes a second client rarer, so it is not modelled: a node may take    *)
(* the role over as soon as it hears no client. What the protocol does   *)
(* while two clients are there is SysModel's (two clients are safe).     *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,      \* nodes
    F,      \* at most F nodes stop
    CUTS,   \* at most CUTS times a node stops hearing another
    MIS,    \* at most MIS times a node takes the role over while it hears a client (misjudged silence)
    PINS    \* at most PINS times a node's being spare changes by itself (its shard's other nodes come and go)

Nodes == 0 .. N - 1

VARIABLES
    up,     \* up[n]: the node runs
    role,   \* role[n]: "node" or "client"
    spare,  \* spare[n]: as a node, it can leave its shard (its memory is empty, or a node of its
            \* shard before it in the guard's order is there); a client's own is not looked at
    hears,  \* hears[a][b]: a hears b
    fu, cu, mu, pu

vars == <<up, role, spare, hears, fu, cu, mu, pu>>

Clients == {n \in Nodes : up[n] /\ role[n] = "client"}

\* n hears a client other than itself
HearsClient(n) == \E c \in Clients : c # n /\ hears[n][c]

\* a node that could hold the role is up: a client, or a spare node
Feasible == \E n \in Nodes : up[n] /\ (role[n] = "client" \/ spare[n])

Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ role = [n \in Nodes |-> "node"]          \* the requester has handed the request in
    /\ spare \in [Nodes -> BOOLEAN]
    /\ hears = [a \in Nodes |-> [b \in Nodes |-> TRUE]]
    /\ fu = 0 /\ cu = 0 /\ mu = 0 /\ pu = 0

\* take over: an up, spare node that hears no client becomes the client
TakeOver(n) ==
    /\ up[n] /\ role[n] = "node" /\ spare[n] /\ ~HearsClient(n)
    /\ role' = [role EXCEPT ![n] = "client"]
    /\ UNCHANGED <<up, spare, hears, fu, cu, mu, pu>>

\* a misjudged silence: it takes the role over though it hears a client
MisTakeOver(n) ==
    /\ mu < MIS /\ up[n] /\ role[n] = "node" /\ spare[n] /\ HearsClient(n)
    /\ role' = [role EXCEPT ![n] = "client"]
    /\ mu' = mu + 1
    /\ UNCHANGED <<up, spare, hears, fu, cu, pu>>

\* yield: a client that hears a client before it in the order stops; it goes back to being a node
\* with its memory empty, so it is spare
Before(d, c) == d < c
Yield(c) ==
    /\ up[c] /\ role[c] = "client"
    /\ \E d \in Clients : d # c /\ Before(d, c) /\ hears[c][d]
    /\ role' = [role EXCEPT ![c] = "node"]
    /\ spare' = [spare EXCEPT ![c] = TRUE]
    /\ UNCHANGED <<up, hears, fu, cu, mu, pu>>

\* faults and the world
Stop(n) ==
    /\ fu < F /\ up[n]
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ fu' = fu + 1
    /\ UNCHANGED <<role, spare, hears, cu, mu, pu>>

Cut(a, b) ==
    /\ cu < CUTS /\ a # b /\ hears[a][b]
    /\ hears' = [hears EXCEPT ![a][b] = FALSE]
    /\ cu' = cu + 1
    /\ UNCHANGED <<up, role, spare, fu, mu, pu>>

Heal(a, b) ==
    /\ ~hears[a][b]
    /\ hears' = [hears EXCEPT ![a][b] = TRUE]
    /\ UNCHANGED <<up, role, spare, fu, cu, mu, pu>>

Pin(n) ==
    /\ pu < PINS /\ role[n] = "node"
    /\ spare' = [spare EXCEPT ![n] = ~spare[n]]
    /\ pu' = pu + 1
    /\ UNCHANGED <<up, role, hears, fu, cu, mu>>

Next ==
    \/ \E n \in Nodes : TakeOver(n)
    \/ \E n \in Nodes : MisTakeOver(n)
    \/ \E c \in Nodes : Yield(c)
    \/ \E n \in Nodes : Stop(n)
    \/ \E a, b \in Nodes : Cut(a, b)
    \/ \E a, b \in Nodes : Heal(a, b)
    \/ \E n \in Nodes : Pin(n)

\* the protocol's own acts are taken when they can be; a cut heals
Fairness ==
    /\ \A n \in Nodes : WF_vars(TakeOver(n))
    /\ \A c \in Nodes : WF_vars(Yield(c))
    /\ \A a, b \in Nodes : WF_vars(Heal(a, b))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ role \in [Nodes -> {"node", "client"}]
    /\ spare \in [Nodes -> BOOLEAN] /\ hears \in [Nodes -> [Nodes -> BOOLEAN]]

\* once the faults stop and a node that can hold the role stays up, exactly one node holds it
Settles == <>[]Feasible => <>[](Cardinality(Clients) = 1)

\* while the faults go on the role is never left empty for good: whenever none holds it and a
\* spare node is up, one holds it later (or no spare node is up any longer)
Refilled == [](Clients = {} /\ Feasible => <>(Clients # {} \/ ~Feasible))

-----------------------------------------------------------------------------
(* Broken on purpose (a .cfg swaps one in): each must fail Settles. *)

\* no yield: two clients made by a misjudged silence stay two
YieldNever(c) == FALSE /\ Yield(c)
\* the role is taken over whenever a node is spare, whatever it hears
TakeOverDeaf(n) ==
    /\ up[n] /\ role[n] = "node" /\ spare[n]
    /\ role' = [role EXCEPT ![n] = "client"]
    /\ UNCHANGED <<up, spare, hears, fu, cu, mu, pu>>
=============================================================================
