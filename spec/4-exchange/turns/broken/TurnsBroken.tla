----------------------------- MODULE TurnsBroken -----------------------------
(***************************************************************************)
(* Turns' broken variants: a configuration of this directory swaps one in  *)
(* ("Op <- Other"). Each must fail the property its configuration names.   *)
(***************************************************************************)
EXTENDS Turns

\* One turn for all the values, kept by node: a value is asked of the candidate after the one any value was asked of
\* last. Another value asked in between takes the turn on, and a value may never come to the one node that holds it
AskOneTurn(v, x) ==
    /\ ~has[v]
    /\ TurnNext(Nodes, last[v], x, quiet, skipped[v])
    /\ skipped' = [w \in Values |-> TurnCounted(Nodes, last[v], x, skipped[v])]
    /\ last' = [w \in Values |-> x]
    /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ asks' = IF up[x] THEN asks \cup {<<v, x>>} ELSE asks
    /\ UNCHANGED <<up, quiet, answers, has, stops>>

\* How many turns passed a node over, begun again by an answer to any value's ask: a node slow to answer one value is
\* passed over by another's turn each time, and that count never comes to its bound
AnswerArrivesAllOver(v, x) ==
    /\ answers[v][x] # "none"
    /\ quiet' = [quiet EXCEPT ![x] = FALSE]
    /\ waiting' = [waiting EXCEPT ![x] = FALSE]
    /\ skipped' = [w \in Values |-> [skipped[w] EXCEPT ![x] = 0]]
    /\ has' = [has EXCEPT ![v] = has[v] \/ answers[v][x] = "holds"]
    /\ answers' = [answers EXCEPT ![v][x] = "none"]
    /\ UNCHANGED <<up, last, asks, stops>>
=============================================================================
