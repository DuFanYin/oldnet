----------------------------- MODULE QueueBroken -----------------------------
(***************************************************************************)
(* Queue's broken variants: each breaks one rule, or loosens it, and a     *)
(* configuration swaps it in ("Op <- Other") on a world. Each must fail    *)
(* the property its configuration names.                                   *)
(***************************************************************************)
EXTENDS Queue

-----------------------------------------------------------------------------
(* Which request is computed                                               *)

\* the greatest request a node has takes the lane: it is computed, and then none of a smaller number
LaneOfGreatest(n, h) ==
    LET held == {q \in Requesters : h[q].t >= 0}
        g == CHOOSE q \in held : \A x \in held : x = q \/ Before(Name(h, x), Name(h, q))
    IN IF held = {} \/ g \notin Queue(h) THEN NoRequest ELSE Name(h, g)

\* a floor: a node that has a request computed to its last token takes every request before it as passed, and as ended
HeedFloor(h) ==
    LET done == {q \in Requesters : h[q].t = T}
        passed(q) == h[q].t >= 0 /\ h[q].t < T /\ \E x \in done : Before(Name(h, q), Name(h, x))
    IN [q \in Requesters |-> IF passed(q) THEN [n |-> h[q].n + 1, t |-> -1, of |-> 0] ELSE h[q]]

\* the run a node holds is computed to its last token first: a request that comes first in the queue later does not
\* take the node off it
LaneOfHolding(n, h) == IF \E q \in Queue(h) : Name(h, q) = run[n] THEN run[n] ELSE FirstOf(h, ToCompute(n, h))

\* a node looks at its queue alone, not at who says it holds every token of a request
LaneOfQueued(n, h) == FirstOf(h, Queue(h))

\* a request is computed only while its requester talks: one that is silent is taken as one that wants it no more
LaneOfTalking(n, h) == FirstOf(h, {q \in ToCompute(n, h) : saying[q] /\ num[q] = h[q].n})

\* of the same number the nodes do not take the same request first: a node of an odd id takes the greater requester's
LaneOfTies(n, h) ==
    IF ToCompute(n, h) = {} THEN NoRequest
    ELSE Name(h, CHOOSE q \in ToCompute(n, h) : \A x \in ToCompute(n, h) :
             \/ x = q
             \/ h[q].n < h[x].n
             \/ h[q].n = h[x].n /\ IF n % 2 = 0 THEN q < x ELSE x < q)

\* a node that takes up another request lets go of the head of the one it computed, which is still queued
DisplaceDrop(h, q) == [h EXCEPT ![q] = [@ EXCEPT !.t = -1, !.of = 0]]

\* a name is queued, with the request itself or without
QueueOfNames(h) == {q \in Requesters : h[q].n > 0 /\ h[q].t < T}

-----------------------------------------------------------------------------
(* What a node keeps and says                                              *)

\* a node that hears another takes what that one says in the place of its own
JoinedOverwrites(a, w) == [w EXCEPT !.t = IF @ = -1 THEN -1 ELSE 0]

\* the head is in memory alone: a node that starts again has none of it
RecoverNone(d) == Empty
\* a number with no request behind it is in memory alone: a node that starts again has the rest of its head
RecoverEndedNot(d) == [q \in Requesters |-> IF d[q].t = -1 THEN NoCell ELSE d[q]]

\* a node keeps nothing of a requester whose request it has not
HeedForgets(h) == [q \in Requesters |-> IF h[q].t = -1 THEN NoCell ELSE h[q]]

\* a node that hears another say it has a request does not tell it that the requester is at a greater number
AnswersNot(n, m) == {}
\* a node tells of what is queued alone, and not of what it has computed to its last token
InTurnQueued(m) == Queue(Said(m))
\* a node tells of the first request it has, always the same one
InTurnFirst(m) == LET held == {q \in Requesters : Said(m)[q].t >= 0} IN {q \in held : \A x \in held : q <= x}

\* a node says, gives and is counted for what it put, written or not
SaidPut(m) == mem[m]

-----------------------------------------------------------------------------
(* What number a request takes, and when it is accepted                    *)

\* the greatest number heard or used, not one more
NextSame(q, x) == Max(1, Max(x, num[q]))
\* one more than those it used, whatever the nodes report
NextOfItsOwn(q, x) == num[q] + 1
\* one more than what the node reported, whatever it used
NextOfTheReport(q, x) == x + 1
\* a node reports the greatest number of its cells alone, not what others reported to it
ReportOfCells(m) == Greatest(disk[m])
\* a node reports with no other node heard: one whose storage was emptied knows of no number
ReportsAlways(m) == TRUE

\* a requester stays with the first node that answers, though that one told it so already
TalksToOne(q, n) == LET turn(m) == (m - q) % N IN \A m \in Nodes : turn(m) < turn(n) => ~up[m]

\* one node that wrote a request is enough
EnoughOne(X) == TRUE
\* one fewer than MIN
EnoughButOne(X) == Cardinality(X) >= MIN - 1

\* a request once accepted is not taken again, though no node remembers it and its requester says it anew
AdmitsOnce(q) == ~told[q]

=============================================================================
