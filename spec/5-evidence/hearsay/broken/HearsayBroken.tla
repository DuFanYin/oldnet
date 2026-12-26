---------------------------- MODULE HearsayBroken ----------------------------
(***************************************************************************)
(* Hearsay's broken variants: a configuration of this directory swaps one  *)
(* in ("Op <- Other"). Each must fail the property its configuration       *)
(* names.                                                                  *)
(***************************************************************************)
EXTENDS Hearsay

\* an age goes into a datagram rounded down
CarriedDown(a) == (a \div UNIT) * UNIT
\* a node that heard nothing says 0
UnknownIsNow == 0
\* what a datagram says is taken as of now: no echo, and nothing for the time it was on its way
DatedNow(t) == 0
\* a node counts from its own start, heard or not
FromItsStart == 0
\* a node that heard no word for a while goes on counting from where it began
StillFromThen(x) == x
\* the requester's word is none
RequesterNotHeard == FALSE
=============================================================================
