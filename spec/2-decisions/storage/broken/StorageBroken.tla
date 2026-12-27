---------------------------- MODULE StorageBroken ----------------------------
(***************************************************************************)
(* Storage's broken variants: each breaks one rule, and a configuration of *)
(* this directory swaps it in ("Op <- Other") on a world. Each must be     *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Storage

\* a node says of the shards its storage holds besides the layout's one alone: the one it is on, else the first
SaysOneBesides(n) ==
    LET more == store[n] \ {Home(n)}
    IN (store[n] \cap {Home(n)}) \cup
       (IF more = {} THEN {} ELSE IF shard[n] \in more THEN {shard[n]}
        ELSE {CHOOSE q \in more : \A p \in more : q <= p})

\* a node's storage is taken to hold what the layout has it hold, whatever the node says
StoreByLayout(n) == IF Believed(n) THEN {Home(n)} ELSE {}

\* a node leaves its shard for another whether or not one stays there
SparedAlways(n, q) == TRUE
AnsweredAlways(n) == TRUE

=============================================================================
