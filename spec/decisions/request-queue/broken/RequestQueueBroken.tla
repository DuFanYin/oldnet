-------------------------- MODULE RequestQueueBroken --------------------------
(*****************************************************************************)
(* The broken variants of RequestQueue: each breaks one rule, or loosens it, *)
(* and a configuration swaps it in ("Op <- Other") on a world. Each must     *)
(* fail the property its configuration names.                                *)
(*****************************************************************************)
EXTENDS RequestQueue

-----------------------------------------------------------------------------
(* Which request is computed                                                 *)

\* the greatest request a node has takes the lane: it is computed, and then none of a smaller number
LatestRequestFirst(n, h) ==
    LET held == {q \in Requesters : h[q].tokens >= 0}
        g == CHOOSE q \in held : \A x \in held : x = q \/ ComesBefore(NameOf(h, x), NameOf(h, q))
    IN IF held = {} \/ g \notin Queued(h) THEN NoRequest ELSE NameOf(h, g)

\* a node that has a request computed to its last token takes every request before it as passed, and as ended
DropBeforeComplete(h) ==
    LET complete == {q \in Requesters : h[q].tokens = TokenCount}
        passed(q) == h[q].tokens >= 0 /\ h[q].tokens < TokenCount
        /\ \E x \in complete : ComesBefore(NameOf(h, q), NameOf(h, x))
    IN [q \in Requesters |-> IF passed(q) THEN [number |-> h[q].number + 1, tokens |-> -1, index |-> 0] ELSE h[q]]

\* the run a node holds is computed to its last token first: a request that comes first in the queue later does not
\* take the node off it
HeldRunFirst(n, h) ==
    IF \E q \in Queued(h) : NameOf(h, q) = held_run[n] THEN held_run[n] ELSE FirstOf(h, ToCompute(n, h))

\* a node looks at its queue alone, not at who says it holds every token of a request
FirstQueuedThoughCompleteElsewhere(n, h) == FirstOf(h, Queued(h))

\* a request is computed only while its requester talks: one that is silent is taken as one that wants it no more
FirstOfTalkingRequesters(n, h) == FirstOf(h, {q \in ToCompute(n, h) : is_talking[q] /\ request_number[q] = h[q].number})

\* of the same number the nodes do not take the same request first: a node of an odd id takes the greater requester's
TiesBrokenByNodeId(n, h) ==
    IF ToCompute(n, h) = {} THEN NoRequest
    ELSE NameOf(h, CHOOSE q \in ToCompute(n, h) : \A x \in ToCompute(n, h) :
             \/ x = q
             \/ h[q].number < h[x].number
             \/ h[q].number = h[x].number /\ IF n % 2 = 0 THEN q < x ELSE x < q)

\* a node that takes up another request drops the header of the one it computed, which is still queued
DisplacedIsDropped(h, q) == [h EXCEPT ![q] = [@ EXCEPT !.tokens = -1, !.index = 0]]

\* a name is queued, with the request itself or without
QueuedByNameAlone(h) == {q \in Requesters : h[q].number > 0 /\ h[q].tokens < TokenCount}

-----------------------------------------------------------------------------
(* What a node keeps and says                                                *)

\* a node that hears another takes what that one says in the place of its own
HeardEntryReplaces(a, w) == [w EXCEPT !.tokens = IF @ = -1 THEN -1 ELSE 0]

\* the header is in memory alone: a node that restarts has none of it
NothingAfterRestart(d) == EmptyHeaders
\* a number with no request behind it is in memory alone: a node that restarts has the rest of its header
EndedNumbersLostOnRestart(d) == [q \in Requesters |-> IF d[q].tokens = -1 THEN NoEntry ELSE d[q]]

\* a node keeps nothing of a requester whose request it has not
ForgetsEndedNumbers(h) == [q \in Requesters |-> IF h[q].tokens = -1 THEN NoEntry ELSE h[q]]

\* a node that hears another say it has a request does not tell it that the requester is at a greater number
AnswersNothing(n, m) == {}
\* a node tells of what is queued alone, and not of what it has computed to its last token
TellsQueuedOnly(m) == Queued(SaidHeaders(m))
\* a node tells of the first request it has, always the same one
TellsFirstOnly(m) ==
    LET held == {q \in Requesters : SaidHeaders(m)[q].tokens >= 0} IN {q \in held : \A x \in held : q <= x}

\* a node says, gives and is counted for what it put, written or not
SaysUnwritten(m) == headers[m]

-----------------------------------------------------------------------------
(* What number a request takes, and when it is accepted                      *)

\* the greatest number heard or used, not one more
ChosenNumberNotRaised(q, x) == Max(1, Max(x, request_number[q]))
\* one more than those it used, whatever the nodes report
ChosenNumberByOwnAlone(q, x) == request_number[q] + 1
\* one more than what the node reported, whatever it used
ChosenNumberByReportAlone(q, x) == x + 1
\* a node reports the greatest number of its entries alone, not what others reported to it
KnownNumberOfOwnEntries(m) == GreatestNumber(written_headers[m])
\* a node reports with no other node heard: one whose storage was wiped knows of no number
AlwaysReports(m) == TRUE

\* a requester stays with the first node that answers, though that one told it so already
TalksToOneNode(q, n) == LET turn(m) == (m - q) % N IN \A m \in Nodes : turn(m) < turn(n) => ~is_running[m]

\* one node that wrote a request is enough
OneWriterIsEnough(X) == TRUE
\* one fewer than RequiredWriters
OneWriterFewerIsEnough(X) == Cardinality(X) >= RequiredWriters - 1

\* a request once accepted is not taken again, though no node remembers it and its requester says it anew
AdmitsUnlessAccepted(q) == ~is_accepted[q]

-----------------------------------------------------------------------------
(* When a node changes what it computes (with HearsCompletionLater)          *)

\* a node takes up the first it is to compute at once
TimeoutNeverBegins(n, q, same) == FALSE
\* the timeout begins as the request itself comes, and not again when the node that held it whole counts no more
TimeoutBeginsOnlyAsItCame(n, q, same) == ~same
\* the timeout is shorter than a word takes to come
TimeoutElapsedAtOnce(n) == TRUE
\* what a node said counts though it is taken as failed, if it said it since; and who tells of a request tells which
\* nodes it knows to hold it whole
CompletionCountsIfSaidSince(is_failed, said_since) == ~is_failed \/ said_since
HeardThroughThirdCounts(w, v) == Max(w, v)

\* A start with three nodes and two requesters, for what takes too many steps to come to: nodes 0 and 1 hold request
\* <<0, 1>> whole; node 2 has it itself, long since, and heard so of node 0 and not yet of node 1; it computes <<1, 1>>,
\* which it alone has
NoCompletionHeardByAll == [n \in Nodes |-> NoCompletionHeard]
InitBeforeLoss ==
    LET complete == [number |-> 1, tokens |-> TokenCount,
                     index |-> 1]  itself_alone == [number |-> 1, tokens |-> 0, index |-> 1]
        start == [n \in Nodes |-> [q \in Requesters |-> IF q = 0 THEN IF n = 2 THEN itself_alone ELSE complete
                                                        ELSE IF q = 1 /\ n = 2 THEN itself_alone ELSE NoEntry]]
    IN
    /\ is_running = [n \in Nodes |-> TRUE] /\ side = [n \in Nodes |-> 0]
    /\ headers = start /\ written_headers = start
    /\ held_run = [n \in Nodes |-> IF n = 2 THEN <<1, 1>> ELSE <<0, 1>>]
    /\ heard_complete = [NoCompletionHeardByAll EXCEPT ![2][0][0] = 1]
    /\ declared_failed = [n \in Nodes |-> NoNode] /\ completion_heard_since = [n \in Nodes |-> NoNode]
    /\ awaits_timeout = [n \in Nodes |-> [q \in Requesters |-> FALSE]]
    /\ has_heard_node = [n \in Nodes |-> TRUE] /\ reported_number = [n \in Nodes |-> 0]
    /\ highest_ended_number = [n \in Nodes |-> [q \in Requesters |-> 0]]
    /\ request_number = [q \in Requesters |-> 1] /\ request_index = [q \in Requesters |-> 1]
    /\ is_number_empty = [q \in Requesters |-> FALSE]
    /\ is_talking = [q \in Requesters |-> FALSE] /\ writers_of_announced = [q \in Requesters |-> {}]
    /\ is_accepted = [q \in Requesters |-> FALSE]
    /\ tokens_taken = [r \in Requests |-> 0] /\ got_wrong_token = FALSE /\ number_known_everywhere = 0
    /\ kills = 0 /\ cuts = 0 /\ wipes = 0
SpecFromBeforeLoss == InitBeforeLoss /\ [][Next]_vars /\ Fairness

\* that InitBeforeLoss is a state the model comes to: NotBeforeLoss must fail. (TowardBeforeLoss leaves out the states
\* that lead elsewhere)
NotBeforeLoss == ~InitBeforeLoss
TowardBeforeLoss ==
    LET cell(n, q) == IF q = 0 \/ n = 2 THEN 1 ELSE 0
        max_tokens(n, q) == IF q = 0 /\ n # 2 THEN TokenCount ELSE 0
    IN
    /\ wipes = 0
    /\ \A q \in Requesters : request_number[q] <= 1 /\ writers_of_announced[q] = {} /\ ~is_accepted[q]
    /\ \A n \in Nodes, q \in Requesters : headers[n][q].number <= cell(n, q) /\ headers[n][q].tokens <= max_tokens(n, q)
    /\ \A n, m \in Nodes, q \in Requesters : heard_complete[n][m][q] <= IF n = 2 /\ m = 0 /\ q = 0 THEN 1 ELSE 0
=============================================================================
