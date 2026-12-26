----------------------------- MODULE QueueBroken -----------------------------
(***************************************************************************)
(* Queue's broken variants: each breaks one rule, or loosens it, and a     *)
(* configuration swaps it in ("Op <- Other") on a world. The ones with a   *)
(* configuration in this directory must fail the property it names; the    *)
(* ones the README lists as not caught were checked and fail nothing here. *)
(***************************************************************************)
EXTENDS Queue

-----------------------------------------------------------------------------
(* Three ways of a lane the rule does not take                             *)

\* the admission of the greater row takes the lane: a node computes the request of the greatest row it holds, as long
\* as it is queued, and none of a smaller row (a request pushed out is not admitted again: it holds a row)
LaneOfGreatest(n, h) ==
    LET held == {r \in Requests : h.adm[r] > 0}
        g == CHOOSE r \in held : \A x \in held : x = r \/ RowLess(RowOf(h, x), RowOf(h, r))
    IN IF held = {} THEN NoRequest ELSE IF Queued(h, g) THEN g ELSE NoRequest
\* with it, a node gives a row only while its lane is empty
MayGiveIfFree(n) == heard[n] /\ LaneOf(n, mem[n]) = NoRequest

\* a floor: the row of the last request a node holds computed is taken as one below which every row has passed; a
\* node lets go of the rows below it that are not computed, and of any such row it hears later, and the floor is
\* relayed
NormalizeFloor(h) ==
    LET e == EndedOf(h)
        doneRows == {RowOf(h, r) : r \in {x \in Requests : h.adm[x] > 0 /\ h.tok[x] = T}}
        lo == IF doneRows = {} THEN h.low
              ELSE RowMax(h.low, CHOOSE x \in doneRows : \A y \in doneRows : y = x \/ RowLess(y, x))
        live(r) == r[2] > e[r[1]] /\ ~(h.adm[r] > 0 /\ h.tok[r] < T /\ RowLess(RowOf(h, r), lo))
    IN [adm |-> [r \in Requests |-> IF live(r) THEN h.adm[r] ELSE 0],
        body |-> {r \in h.body : live(r)},
        tok |-> [r \in Requests |-> IF r[2] > e[r[1]] THEN h.tok[r] ELSE 0],
        ended |-> e, top |-> h.top, low |-> lo]

\* the run a node holds is computed to its last token first: a request that comes first in the queue later does not
\* take the node off it
LaneOfHolding(n, h) == IF run[n] # NoRequest /\ Queued(h, run[n]) THEN run[n] ELSE FirstOf(h, ToCompute(n, h))

\* a node looks at its queue alone, not at who says it holds every token of a request
LaneOfQueued(n, h) == FirstOf(h, Queue(h))

-----------------------------------------------------------------------------
(* Rules broken or loosened                                                *)

\* a request is computed only while its requester talks: one that is silent is taken as one that wants it no more
LaneOfTalking(n, h) ==
    LET talking == {r \in ToCompute(n, h) : saying[r[1]] /\ want[r[1]] = r[2]}
    IN FirstOf(h, talking)

\* a node that hears another takes what that one says in the place of its own
RowJoinOverwrites(a, b) == b
JoinEndedOverwrites(a, b) == b
TokJoinOverwrites(a, b) == b

\* two rows of one request join to the greater number
RowJoinGreater(a, b) == Max(a, b)

\* the head is in memory alone: a node that starts again has none of it
RecoverNone(d) == Empty
\* that a request ended is in memory alone: a node that starts again has the rest of its head
RecoverEndedNot(d) == [d EXCEPT !.ended = [q \in Requesters |-> 0]]

\* a new row takes the greatest number the node saw, not one greater
NumberSame(h) == Max(h.top, 1)
\* the greatest number is not kept by itself: a new row takes one greater than those of the rows the node holds
NumberFromRows(h) == MaxOf({h.adm[r] : r \in Requests}) + 1
\* a node gives a row with no other node heard: one whose storage was emptied numbers from nothing
MayGiveAlways(n) == TRUE

\* a request once accepted is given no row again, though no node remembers it and its requester asks anew
AdmissibleOnce(h, r) == h.adm[r] = 0 /\ ~IsEnded(h, r) /\ h.tok[r] < T /\ r \notin accepted

\* of the same number the nodes do not take the same request first: a node of an odd id takes the greater name
LaneOfTies(n, h) ==
    IF ToCompute(n, h) = {} THEN NoRequest
    ELSE CHOOSE r \in ToCompute(n, h) : \A x \in ToCompute(n, h) :
             \/ x = r
             \/ h.adm[r] < h.adm[x]
             \/ h.adm[r] = h.adm[x] /\ IF n % 2 = 0 THEN NameLess(r, x) ELSE NameLess(x, r)

\* a row counts without the request itself: it is heard alone and queued alone, and the request itself is taken later
\* of a node that holds it (Fetch)
WithBodyNot == FALSE

\* a node says, gives and is counted for what it put, written or not
SaidPut(m) == mem[m]

\* "accepted" once the node itself wrote the request and its row
WroteSelf(n, r) == TRUE

\* a node that takes up another request lets go of the head of the one it computed, which is still queued
DisplaceDrop(h, r) == [h EXCEPT !.adm[r] = 0, !.body = @ \ {r}]

\* what a node hears of what ended is not joined: it knows what its requester told it, and what its rows say
JoinEndedNot(a, b) == a

\* a node says what a requester ended only to a node whose queue puts a request of its first: one that holds it computed is
\* not told
TellingRow(h, s) == {{q \in Requesters : Queue(h) # {} /\ FirstOf(h, Queue(h))[1] = q}}

\* a node says what the first TOLD requesters ended of those it remembers, always the same ones
TellingTheSame(h, s) ==
    LET told == {q \in Requesters : s.ended[q] > 0}
    IN {{q \in told : Cardinality({p \in told : p < q}) < TOLD}}

-----------------------------------------------------------------------------
(* Loosened, and not caught (see the README)                               *)

\* a row of a requester's request says nothing of its requests before it: a node knows only what it was told ended
EndedTold(h) == h.ended

=============================================================================
