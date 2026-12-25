---------------------------- MODULE StorageBroken ----------------------------
(***************************************************************************)
(* Storage's broken variants: each breaks one rule, and a configuration of *)
(* this directory swaps it in ("Op <- Other") on a world. Each must be     *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Storage

\* a coordinator tells a node of no one that holds its shard's weights
HoldersNone(q) == {}

\* a node says of the shards its storage holds besides the layout's one alone: the one it is on, else the first
SaysOneBesides(n) ==
    LET more == store[n] \ {Home(n)}
    IN (store[n] \cap {Home(n)}) \cup
       (IF more = {} THEN {} ELSE IF On(n) \in more THEN {On(n)} ELSE {CHOOSE q \in more : \A p \in more : q <= p})

\* a node's storage is taken to hold what the layout has it hold, whatever the node says
StoreByLayout(n) == IF Believed(n) THEN {Home(n)} ELSE {}

\* a node leaves its shard, for another or for the role, whether or not one stays there
SparedAlways(n, q) == TRUE

\* (a coordinator that assigns whatever it hears of, FeasibleAlways, is in Storage: the worlds named -unchecked
\* check it)

=============================================================================
