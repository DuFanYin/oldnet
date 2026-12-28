-------------------------- MODULE ShardStorageBroken --------------------------
(*****************************************************************************)
(* The broken variants of ShardStorage: each breaks one rule, and a          *)
(* configuration of this directory swaps it in ("Op <- Other") on a world.   *)
(* Each must be caught.                                                      *)
(*****************************************************************************)
EXTENDS ShardStorage

\* a node says one alone of the shards its storage holds besides the layout's: the one it is on, else the first
ReportsOneShardBesidesHome(n) ==
    LET besides_home == stored_shards[n] \ {HomeShard(n)}
    IN (stored_shards[n] \cap {HomeShard(n)}) \cup
       (IF besides_home = {} THEN {} ELSE IF current_shard[n] \in besides_home THEN {current_shard[n]}
        ELSE {CHOOSE q \in besides_home : \A p \in besides_home : q <= p})

\* a node's storage is taken to hold what the layout has it hold, whatever the node says
HeardStoredShardsByLayout(n) == IF IsBelievedRunning(n) THEN {HomeShard(n)} ELSE {}

\* a node leaves its shard for another whether or not one stays there
AlwaysSpared(n, q) == TRUE
AlwaysConfirmed(n) == TRUE

=============================================================================
