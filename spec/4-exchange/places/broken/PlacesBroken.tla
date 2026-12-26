---------------------------- MODULE PlacesBroken ----------------------------
(***************************************************************************)
(* Places' broken variants: a configuration of this directory swaps one in *)
(* ("Op <- Other"). Each must fail the property its configuration names.   *)
(***************************************************************************)
EXTENDS Places

\* one lot of places for the asks of both kinds
OneLotFree == stored + awaited + (IF place = "none" THEN 0 ELSE 1) < STORED + AWAITED
\* the node says that it heard the ask, whether it keeps it or not, and the asker takes that for kept
SaysHeard == heard
\* the asker goes by the first word that its ask is kept, for good
BelievesForGood(w) == kept \/ w = "kept"
\* (the premise, not a rule) the asks others have for what is in the storage have no end
OthersForEver == TRUE
=============================================================================
