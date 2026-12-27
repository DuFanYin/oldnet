----------------------------- MODULE HeardBroken -----------------------------
(***************************************************************************)
(* Heard's broken variants: a configuration of this directory swaps one in *)
(* ("Op <- Other"). Each must fail the property its configuration names.   *)
(***************************************************************************)
EXTENDS Heard

\* a node takes up the first it is to compute at once
BeginsNever(n, q, same) == FALSE
\* F begins as the request itself comes, and not again when the node that held it whole counts no more
BeginsAsItCame(n, q, same) == ~same
\* F is shorter than a word takes to come
WaitedNot(n) == TRUE
\* what a node said counts though it is taken as absent, if it said it since; and who tells of a request tells which
\* nodes it knows to hold it whole
CountsSaidSince(am, ym) == ~am \/ ym
ToldToo(w, v) == Max(w, v)

\* A start with three nodes and two requesters, for what takes too many steps to come to: nodes 0 and 1 hold request
\* <<0, 1>> whole; node 2 has it itself, long since, and heard so of node 0 and not yet of node 1; it computes <<1, 1>>,
\* which it alone has
Nothing2 == [n \in Nodes |-> Nothing]
InitLost ==
    LET all == [n |-> 1, t |-> T, of |-> 1]  one == [n |-> 1, t |-> 0, of |-> 1]
        head == [n \in Nodes |-> [q \in Requesters |-> IF q = 0 THEN IF n = 2 THEN one ELSE all
                                                       ELSE IF q = 1 /\ n = 2 THEN one ELSE NoCell]]
    IN
    /\ up = [n \in Nodes |-> TRUE] /\ side = [n \in Nodes |-> 0]
    /\ mem = head /\ disk = head
    /\ run = [n \in Nodes |-> IF n = 2 THEN <<1, 1>> ELSE <<0, 1>>]
    /\ whole = [Nothing2 EXCEPT ![2][0][0] = 1]
    /\ absent = [n \in Nodes |-> Nobody] /\ young = [n \in Nodes |-> Nobody]
    /\ fresh = [n \in Nodes |-> [q \in Requesters |-> FALSE]]
    /\ heard = [n \in Nodes |-> TRUE] /\ rep = [n \in Nodes |-> 0] /\ gone = [n \in Nodes |-> [q \in Requesters |-> 0]]
    /\ num = [q \in Requesters |-> 1] /\ nth = [q \in Requesters |-> 1] /\ empty = [q \in Requesters |-> FALSE]
    /\ saying = [q \in Requesters |-> FALSE] /\ by = [q \in Requesters |-> {}] /\ told = [q \in Requesters |-> FALSE]
    /\ took = [r \in Requests |-> 0] /\ wrong = FALSE /\ known = 0
    /\ stops = 0 /\ cuts = 0 /\ wipes = 0
SpecLost == InitLost /\ [][Next]_vars /\ Fairness

\* that InitLost is a state the model comes to: NotLost must fail. Toward leaves out the states that lead elsewhere
NotLost == ~InitLost
Toward ==
    LET cell(n, q) == IF q = 0 \/ n = 2 THEN 1 ELSE 0
        most(n, q) == IF q = 0 /\ n # 2 THEN T ELSE 0
    IN
    /\ wipes = 0
    /\ \A q \in Requesters : num[q] <= 1 /\ by[q] = {} /\ ~told[q]
    /\ \A n \in Nodes, q \in Requesters : mem[n][q].n <= cell(n, q) /\ mem[n][q].t <= most(n, q)
    /\ \A n, m \in Nodes, q \in Requesters : whole[n][m][q] <= IF n = 2 /\ m = 0 /\ q = 0 THEN 1 ELSE 0
=============================================================================
