-------------------------- MODULE FetchSeveralBroken --------------------------
(*****************************************************************************)
(* The broken variants of FetchSeveral: a configuration of this directory    *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS FetchSeveral

\* One turn for all the values, kept by node: a value is asked of the candidate after the one any value was asked of
\* last. Another value asked in between takes the turn on, and a value may never come to the one node that holds it
AllTurnsAdvanced(v) == Values

\* How many turns passed a node over, begun again by an answer to any value's ask: a node slow to answer one value is
\* passed over by another's turn each time, and that count never comes to its bound
SkipsResetByAnyAnswer(x) == [w \in Values |-> [skipped_turns[w] EXCEPT ![x] = 0]]
=============================================================================
