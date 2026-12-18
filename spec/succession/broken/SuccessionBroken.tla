-------------------------- MODULE SuccessionBroken --------------------------
(***************************************************************************)
(* Succession's broken variants: a configuration of this directory swaps   *)
(* one in ("Op <- Other"). Each must fail Settles.                         *)
(***************************************************************************)
EXTENDS Succession

\* no stepping down: two coordinators made by a misjudged silence stay two
StepDownNever(c) == FALSE /\ StepDown(c)
\* the role is taken over whenever a node is spare, whatever it hears
TakeOverDeaf(n) ==
    /\ up[n] /\ role[n] = "node" /\ spare[n]
    /\ role' = [role EXCEPT ![n] = "coordinator"]
    /\ UNCHANGED <<up, spare, hears, stops, cuts, misjudgedTakeOvers, spareChanges>>
=============================================================================
