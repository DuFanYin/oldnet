----------------------------- MODULE SidesBroken -----------------------------
(***************************************************************************)
(* Sides' broken variants: a configuration of this directory swaps one in  *)
(* ("Op <- Other"). Each must fail the property its configuration names.   *)
(***************************************************************************)
EXTENDS Sides

\* a coordinator starts a new attempt whether or not every shard is within its reach
RecomputeShortOfAShard(c) ==
    /\ c \in Coordinators /\ Present(c)
    /\ Settled(c)
    /\ \E q \in Shards : Stalled(c, q)
    /\ Starts(c)
=============================================================================
