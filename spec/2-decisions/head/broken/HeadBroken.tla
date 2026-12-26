----------------------------- MODULE HeadBroken -----------------------------
(***************************************************************************)
(* Head's broken variants: each breaks one rule, and a configuration of    *)
(* this directory swaps it in ("Op <- Other") on a world. Each must fail   *)
(* the property its configuration names.                                   *)
(***************************************************************************)
EXTENDS Head

\* the lane is given to another request once the requester of the one in it is silent (it heard "accepted")
FreeOrSilent(c) == ~Computing(head[c]) \/ (head[c].adm.k > 0 /\ ~saying[head[c].adm.r[1]])

\* the head is in memory alone: a node that starts again has none of it
RecoverNone(h) == Empty

\* that a request ended is in memory alone: a node that starts again has the rest of its head
RecoverEndedNot(h) == [h EXCEPT !.ended = [q \in Requesters |-> 0]]

\* a node that hears another takes what that one was told in the place of its own
JoinOverwrites(a, b) ==
    Normalize([adm |-> b.adm, ended |-> b.ended, tok |-> b.tok, body |-> a.body \cup b.body])

\* the coordinator tells the requester its request is accepted once it has written the head itself
AllWroteSelf(c) == TRUE

\* an admission takes the greatest number the coordinator knows, not one greater
NumberNotRaised(c) == IF head[c].adm.k = 0 THEN 1 ELSE head[c].adm.k

\* a request the coordinator already holds a head of is taken as an old one, and not admitted again
AdmissibleFresh(c, r) == r[2] > head[c].ended[r[1]] /\ head[c].tok[r] < T /\ r \notin head[c].body

\* that a request ended stays with the node the requester told it: what is told of it is not joined
JoinEndedNot(a, b) == a

=============================================================================
