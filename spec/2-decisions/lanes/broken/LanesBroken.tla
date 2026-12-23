---------------------------- MODULE LanesBroken -----------------------------
(***************************************************************************)
(* Lanes' broken variants: each breaks one rule, and a configuration of    *)
(* this directory swaps it in ("Op <- Other") on a world. Each must be     *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Lanes

\* a node leaves its shard as the first lane lets it, whatever the others say
LeaveOKFirstLane(n) == LeaveOKLane(n, 0)

\* what a node hears of a lane replaces what it was told, older or not
JoinOverwrites(t, o) == o

=============================================================================
