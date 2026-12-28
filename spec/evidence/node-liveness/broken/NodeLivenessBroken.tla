-------------------------- MODULE NodeLivenessBroken --------------------------
(*****************************************************************************)
(* The broken variants of NodeLiveness: a configuration of this directory    *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS NodeLiveness

\* an age goes into a datagram rounded down
AgeInDatagramRoundedDown(a) == (a \div AgeUnit) * AgeUnit
\* a node that heard nothing says 0
UnknownInDatagramAsNow == 0
\* what a datagram says is taken as of now: no echo, and nothing for the time it was on its way
DatedAsNow(t) == 0
\* a node counts from its own start, heard or not
ConnectedFromItsStart == 0
\* a node that heard no word for a while goes on counting from where it began
ConnectedStillFromThen(x) == x
\* the requester's word is none
RequesterDoesNotCount == FALSE
=============================================================================
