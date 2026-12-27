----------------------------- MODULE SlotsBroken -----------------------------
(***************************************************************************)
(* Slots' broken variants: a configuration of this directory swaps one in  *)
(* ("Op <- Other"), or breaks a premise by its constants. Each must fail   *)
(* the property its configuration names.                                   *)
(***************************************************************************)
EXTENDS Slots

\* what a node left was asked for is void only once it all came
LapsedNever(x) == FALSE
\* void once nothing came of the node for STILL. CountedLeft: its quiet is counted on after the asker left, from the
\* leaving; with QuietKept, from before it, which is from its first ask without an answer
LapsedByQuiet(x) == quiet[x] >= STILL
CountedLeft(x) == Slot(x)
QuietKept(k) == k
\* void once nothing came of the node for as long as VOID
LapsedByLongQuiet(x) == quiet[x] >= VOID
QuietLong == VOID
\* a tick sooner than STILL and two trips; STILL and one trip
LapsedATickEarly(x) == since[x] >= VOID - 1
LapsedOneTrip(x) == since[x] >= STILL + TRIP

\* a node without a slot is asked though none is free
FullNever == FALSE
\* a node sends what it queued however long ago it was asked
DropsNever(k) == FALSE
\* a piece still on its way is queued again
OnItsWayNot(x, p) == FALSE

\* the last piece of the window came of x, whatever is missing before it
CameLast(x, p) == p \in owed[x] /\ \A r \in owed[x] : r <= p
\* that all of it came frees nothing: the time alone does
CameNot(x, p) == FALSE
\* x's answer that it does not hold the value frees its slot; that x started again does
NayFreesYes == TRUE
OnRestartYes == TRUE
=============================================================================
