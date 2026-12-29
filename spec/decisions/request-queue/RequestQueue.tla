----------------------------- MODULE RequestQueue -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - every node keeps the header, in its storage; what it hears is joined to *)
(*   it and never put in the place of what it knows                          *)
(* - a node computes the first of the requests it is to compute, and         *)
(*   changes at once when an earlier one comes; one for which it only did    *)
(*   not hear yet that another node has it whole, it takes up after the      *)
(*   timeout                                                                 *)
(* - two requests of the same number are both queued, and computed one       *)
(*   after the other in one order                                            *)
(* - the requester comes to the network, which never waits for it: it        *)
(*   takes its number itself, tells any node, and counts for itself the      *)
(*   nodes that wrote it                                                     *)
(* In worlds of: two or three nodes, one or two requesters of one or two     *)
(* requests, of one or two tokens; a token produced by one node or by two;   *)
(* up to two kills or restarts, one cut, two storages wiped.                 *)
(* Checked: 25 worlds to the end, the largest of 6,228,066 distinct states;  *)
(* two worlds NOT to the end, which is no pass                               *)
(* (2-nodes-2-requesters-delayed-1-restart,                                  *)
(* 2-nodes-2-requesters-delayed-1-restart-at-rest); 31 broken rules and two  *)
(* broken premises, each caught. All of it takes about 36 minutes on eight   *)
(* CPUs, four at a time (../../expected.tsv).                                *)
(*                                                                           *)
(* How a request comes in, waits its turn and ends, with no node in a        *)
(* place of its own. A requester has one request at a time and numbers it    *)
(* itself: one more than the greatest number that a node reported to it      *)
(* since it had the request, and than any it used. The number is the         *)
(* request's name, with the requester's, and its place: the least number     *)
(* is computed first, of the same number the least requester. A number a     *)
(* requester says ends whatever it asked for under a smaller one; to end a   *)
(* request with no other to ask for, it says its chosen number with no       *)
(* request behind it (an empty number).                                      *)
(*                                                                           *)
(* Each node keeps in its storage a header: of every requester one entry,    *)
(* the greatest number it heard of, whether it has that request itself, and  *)
(* the tokens made of it. Two entries of one requester join to the greater   *)
(* number. What a node puts in its storage is written later: it says, gives  *)
(* and is counted for only what is written, and a kill loses what was put    *)
(* and not written. A number new to a node that came with the request itself *)
(* may be written first, the request after it, with a kill between the two.  *)
(*                                                                           *)
(* A request a node has, not computed to its last token, is queued at that   *)
(* node. Of its queue a node computes the first, but for those that a node   *)
(* it hears says it holds every token of: of such a one it takes the tokens. *)
(* The others wait, their headers kept, and to change what it computes a     *)
(* node drops its run (the KV cache) alone. With none to compute it          *)
(* keeps the run it holds.                                                   *)
(*                                                                           *)
(* What a node says to another: the entry of a request it has, each in its   *)
(* turn, computed to its last token or not; to one that says it has a        *)
(* request, that the requester is at a greater number, if it knows so; and   *)
(* the greatest number it knows, of its entries and of what others reported  *)
(* to it since it started (this it keeps in memory alone). It reports a      *)
(* number to a requester once it heard one other node.                       *)
(*                                                                           *)
(* A requester says its number until RequiredWriters nodes told it that they *)
(* wrote it, with the request itself if there is one: it is accepted, or     *)
(* known to have ended. It counts them itself, and turns from one that told  *)
(* it so to the next.                                                        *)
(*                                                                           *)
(* No time and no messages, only the order of events. To hear is an act: a   *)
(* node joins into its header one thing that another, running and on the     *)
(* same side of a cut, says. Of a request it may hear the name alone, the    *)
(* request itself coming later. The tokens of a request it has a node asks   *)
(* for by name (Fetched, ../../exchange/fetch/), an act of its own. How many *)
(* tokens a node holds of a request goes with what it says, and is taken as  *)
(* known at once to all that hear it. A token is produced by NodesPerToken   *)
(* nodes at once (one a shard), running, on one side, each computing the     *)
(* request. With NodesPerToken = 1 a node computes at each step what it is   *)
(* to compute then; with NodesPerToken > 1 each node holds a run of its own  *)
(* and takes up another as a step of its own, so the nodes that are to       *)
(* produce a token together may hold different runs.                         *)
(*                                                                           *)
(* With HearsCompletionLater, that another holds every token of a request is *)
(* not known at once. Each node keeps what it heard, of whom                 *)
(* (heard_complete), and comes to hear it by an act (Hear), before or after  *)
(* anything else. And a node takes another as failed for a while after the   *)
(* two can hear one another again, until a word of that one with an echo of  *)
(* its own comes (declared_failed). What is checked then is that a node does *)
(* not drop a request it is still to compute for one that is computed        *)
(* already: it would replay the first from its log later, for nothing. "No   *)
(* node that is present says it holds every token" is a denial; right after  *)
(* a request came, and right after nodes hear one another again, it is only  *)
(* that it was not heard yet. So a node leaves the request it computes for   *)
(* another only once that denial stood for the timeout: since that request   *)
(* came, or since the last node that held it whole counted no more           *)
(* (TimeoutBegins). With none in hand that is still to be computed it need   *)
(* not wait. A node computes what is the first for it as things are after    *)
(* each act (ChooseRuns), and a token is produced by one node (NodesPerToken *)
(* = 1).                                                                     *)
(*                                                                           *)
(* The timeout is not a number. That it went by is an act, possible only     *)
(* once what every node that n hears says now came to n, and none of them is *)
(* taken as failed (AllWordsArrived): the premise is that it is longer than  *)
(* a word takes to come round. So a word that is on its way as it ends is    *)
(* not seen; no rule helps against that one.                                 *)
(*                                                                           *)
(* One stage of NodesPerToken shards, any node on any shard: where nodes are *)
(* is other models'.                                                         *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Numbers

CONSTANTS
    N,                    \* nodes 0 .. N - 1
    RequesterCount,       \* requesters 0 .. RequesterCount - 1
    MaxRequests,          \* a requester has at most MaxRequests requests, one after another
    TokenCount,           \* the tokens of a request
    MaxNumber,            \* numbers go up to MaxNumber
    NodesPerToken,        \* the nodes a token takes: NodesPerToken running nodes of one side, each computing the
                          \* request
    RequiredWriters,      \* the nodes that must have told a requester that they wrote its number
    TellsAnyNode,         \* TRUE: a requester tells its number to any node, now one, now another; FALSE: to one after
                          \* another in a fixed order, requester q to node q first (TalksTo). That a node wrote it, it
                          \* hears of any
    NameMayComeFirst,     \* TRUE: the name of a request may be heard before the request itself; FALSE: they come
                          \* together
    WritesLater,          \* TRUE: what a node puts is written later; FALSE: at once (for a world with no kill, where it
                          \* is the same)
    RequestersEnd,        \* TRUE: a requester takes its tokens and says that it ended its request; FALSE: never
    MaxKills,             \* at most MaxKills kills
    KilledRestart,        \* TRUE: a node that was killed restarts, with what its storage holds; FALSE: it stays down
                          \* for good
    NodesThatMayBeKilled,  \* the nodes that may be killed
    MaxCuts,              \* at most MaxCuts times the nodes are parted into two sides
    MaxWipes,             \* at most MaxWipes storages wiped
    HearsCompletionLater  \* TRUE: that a node holds every token of a request another comes to know by hearing it say
                          \* so; FALSE: it is known at once to whoever can hear that node

ASSUME /\ {N, RequesterCount, MaxRequests, TokenCount, MaxNumber, NodesPerToken, RequiredWriters} \subseteq Nat \ {0}
       /\ NodesPerToken <= N /\ RequiredWriters <= N
       /\ {TellsAnyNode, NameMayComeFirst, WritesLater, RequestersEnd, KilledRestart, HearsCompletionLater}
              \subseteq BOOLEAN
       /\ {MaxKills, MaxCuts, MaxWipes} \subseteq Nat /\ NodesThatMayBeKilled \subseteq 0 .. N - 1
       /\ (WritesLater \/ MaxKills = 0) /\ (HearsCompletionLater => NodesPerToken = 1)

VARIABLES
    is_running,               \* [n]: n runs
    side,                     \* [n]: the side of a cut n is on (0 or 1); all on 0 when there is no cut
    headers,                  \* [n]: n's header as n holds it: what it put in its storage, written or not; n acts on it
    written_headers,          \* [n]: n's header as written in its storage: what n says, gives and is counted for
    held_run,                 \* [n]: with NodesPerToken > 1, the request whose run (its KV cache) n holds. With
                              \* HearsCompletionLater too: n computes it, if it is to be computed
    \* (these four with HearsCompletionLater alone)
    heard_complete,           \* [n][m][q]: the number under which n heard that m holds every token of q's request (0:
                              \* none)
    declared_failed,          \* [n][m]: n takes m as failed
    completion_heard_since,   \* [n][m]: n takes m as failed, and heard m say since that it holds one whole, without an
                              \* echo of n's
    awaits_timeout,           \* [n][q]: q's request is to be computed at n, and not for the timeout yet
    has_heard_node,           \* [n]: n heard another node since it last started, or since its storage was last wiped
    reported_number,          \* [n]: the greatest number others reported to n since then, if it is greater than those n
                              \* has written (0: it is not)
    highest_ended_number,     \* a record, [n]: of each requester, the greatest number n learned it ended, since its
                              \* storage was last wiped: as n was to write it, before dropping anything
                              \* (HeadersAfterChange), where what is put is written at once; as written, with
                              \* WritesLater
    request_number,           \* [q]: the number requester q says (0: none yet)
    request_index,            \* [q]: how many requests q had: its number is the last one's, unless is_number_empty[q]
    is_number_empty,          \* [q]: q's number has no request behind it: q says by it that its last request ended
    is_talking,               \* [q]: q is talking, saying its number
    writers_of_announced,     \* [q]: the nodes that told q they wrote its number (until they are RequiredWriters)
    is_accepted,              \* [q]: they were RequiredWriters: q's request was accepted, or is known to have ended
    tokens_taken,             \* [r]: the tokens of request r its requester took, from the first on
    got_wrong_token,          \* a requester was given a token of another request
    number_known_everywhere,  \* (a record) the greatest number that was written at every node when a storage was
                              \* wiped
    kills, cuts, wipes

world == <<is_running, side, number_known_everywhere, kills, cuts, wipes>>
node_state == <<headers, written_headers, has_heard_node, reported_number, highest_ended_number>>
hearing == <<heard_complete, declared_failed, completion_heard_since>>
\* a requester's: the number it says; who told it that they wrote it; what it got
saying == <<request_number, request_index, is_number_empty>>
acceptance == <<writers_of_announced, is_accepted>>
received == <<tokens_taken, got_wrong_token>>
requester == <<saying, is_talking, acceptance, received>>
vars == <<world, node_state, held_run, awaits_timeout, hearing, requester>>

Nodes == 0 .. N - 1
Requesters == 0 .. RequesterCount - 1
\* a requester's requests, its first, its second ...: what they are to it. The nodes know numbers
Requests == Requesters \X (1 .. MaxRequests)
\* the sets of nodes that produce a token together
TokenProducerGroups == {producers \in SUBSET Nodes : Cardinality(producers) = NodesPerToken}

\* a request's name: its requester and its number
NoRequest == <<-1, 0>>
\* the order of requests: by number, of the same number by requester
ComesBefore(a, b) == a[2] < b[2] \/ (a[2] = b[2] /\ a[1] < b[1])

-----------------------------------------------------------------------------
(* The header                                                                *)

\* an entry: the requester's number; the tokens made of the request, -1: the request itself is not here (the number is
\* empty, or it has not come yet); and a ghost, which of the requester's requests it is (0 where the request is not
\* here)
NoEntry == [number |-> 0, tokens |-> -1, index |-> 0]
EmptyHeaders == [q \in Requesters |-> NoEntry]
NameOf(h, q) == <<q, h[q].number>>
\* the greatest number among the entries of h
GreatestNumber(h) == MaxOf({h[q].number : q \in Requesters})

\* a node's own entry a, once it hears w: the greater number stands; of the same one, the request itself comes to who
\* lacks it. (The tokens are asked for by name, TakeTokens)
JoinedEntry(a, w) ==
    IF w.number > a.number THEN [w EXCEPT !.tokens = IF @ = -1 THEN -1 ELSE 0]
    ELSE IF w.number = a.number /\ a.tokens = -1 /\ w.tokens >= 0 THEN [w EXCEPT !.tokens = 0]
    ELSE a
\* what is heard of an entry w: all of it (`itself`), or the name alone
HeardEntry(w, itself) == IF itself THEN w ELSE [w EXCEPT !.tokens = -1, !.index = 0]
MayComeItself == IF NameMayComeFirst THEN BOOLEAN ELSE {TRUE}

\* what a node does with its header as it changes: nothing more. (Broken variants drop some of it)
HeadersAfterChange(h) == h

\* q's request is queued in h: the request itself is here, and its last token is not produced
Queued(h) == {q \in Requesters : h[q].tokens >= 0 /\ h[q].tokens < TokenCount}
\* the first of the requests of X (requesters: each has one)
FirstOf(h, X) ==
    IF X = {} THEN NoRequest ELSE NameOf(h, CHOOSE q \in X :
                                               \A x \in X : x = q \/ ComesBefore(NameOf(h, q), NameOf(h, x)))

\* n and m hear one another: both up, on the same side
CanHear(n, m) == is_running[n] /\ is_running[m] /\ side[n] = side[m]
\* what node m says, as written
SaidHeaders(m) == written_headers[m]

\* what n knows of a third node, w, once m, which knows v of it, told n of a request: what it knew. (Only a node's own
\* word is heard)
HeardThroughThird(w, v) == w
\* what m says of q's request when it is asked how many tokens it has: the number, if it has all
CompletionSaid(m, q) == IF SaidHeaders(m)[q].tokens = TokenCount THEN SaidHeaders(m)[q].number ELSE 0
\* does what n heard m say count: is_failed, n takes m as failed; said_since, m said it since then. (Only what one not
\* taken as failed said)
CompletionCounts(is_failed, said_since) == ~is_failed

\* the requests of h that a node n hears says it holds every token of; with HearsCompletionLater, those n heard another
\* say so of
CompleteElsewhere(n, h) ==
    IF HearsCompletionLater
    THEN {q \in Requesters : /\ h[q].number > 0
                             /\ \E m \in Nodes \ {n} : CompletionCounts(declared_failed[n][m],
                                                                        completion_heard_since[n][m])
                                                                        /\ heard_complete[n][m][q] = h[q].number}
    ELSE {q \in Requesters : \E m \in Nodes \ {n} : CanHear(n, m) /\ SaidHeaders(m)[q].number = h[q].number
                                                    /\ SaidHeaders(m)[q].tokens = TokenCount}
\* what n is to compute, as header h has it: what is queued, but for those: their tokens are there to be taken
ToCompute(n, h) == Queued(h) \ CompleteElsewhere(n, h)
\* the request node n is to compute: of those the first
RequestToCompute(n, h) == FirstOf(h, ToCompute(n, h))
\* ... with HearsCompletionLater: while the run it holds is to be computed, those whose timeout has not gone by are
\* passed over
RequestToComputeHolding(h, to_compute, awaiting, held) ==
    FirstOf(h, IF \E q \in to_compute : NameOf(h, q) = held
               THEN {q \in to_compute : NameOf(h, q) = held \/ ~awaiting[q]} ELSE to_compute)
\* what n computes: with NodesPerToken = 1, what it is to compute; with NodesPerToken > 1 or HearsCompletionLater, the
\* request whose run it holds
Computing(n) == IF NodesPerToken = 1 /\ ~HearsCompletionLater THEN RequestToCompute(n, headers[n]) ELSE held_run[n]

\* the requests m tells the entry of, one at a time and each in its turn, any of them now: every one it has, those
\* computed to their last token too
TellableRequests(m) == {q \in Requesters : SaidHeaders(m)[q].tokens >= 0}
\* ... and what m answers n at once: n tells of a request, and m knows the requester to be at a greater number
AnsweredRequests(n, m) == {q \in TellableRequests(n) : SaidHeaders(m)[q].number > SaidHeaders(n)[q].number}

\* the greatest number m knows, which goes with all it says: of its entries, and of what others reported to it. (The
\* entries alone do not do: one word of another brings few of them)
GreatestKnownNumber(m) == Max(GreatestNumber(written_headers[m]), reported_number[m])
\* m tells it to a requester once it heard one other node: one whose storage was wiped does not know what numbers are
\* used
MayReport(m) == has_heard_node[m]

\* q took all the tokens of its request
TookAllTokens(q) == request_index[q] > 0 /\ tokens_taken[<<q, request_index[q]>>] = TokenCount
\* r's requester ended it
IsEnded(r) == r[2] < request_index[r[1]] \/ (r[2] = request_index[r[1]] /\ TookAllTokens(r[1]))

\* what n drops when it is killed computing q's request, which is still queued, for another: nothing of the header (its
\* run, the KV cache, goes by itself)
HeadersAfterDisplacing(h, q) == h
\* what a node that was killed has of its header when it restarts: all that is written
HeadersAfterRestart(d) == d

\* what is put in the headers is written later or at once. What others reported to a node is kept only while it is
\* greater than what the node has written
ReportedIfGreater(d, y) == IF y > GreatestNumber(d) THEN y ELSE 0
HighestEndedNumbers(n, d) == [q \in Requesters |-> Max(highest_ended_number[n][q], d[q].number - 1)]
PutHeaders(new_headers, new_reported) ==
    LET changed == [n \in Nodes |-> IF new_headers[n] = headers[n] THEN new_headers[n]
                                    ELSE HeadersAfterChange(new_headers[n])]
        on_storage == IF WritesLater THEN written_headers ELSE changed
    IN /\ headers' = changed /\ written_headers' = on_storage
       /\ reported_number' = [n \in Nodes |-> ReportedIfGreater(on_storage[n], new_reported[n])]
       /\ highest_ended_number' = IF WritesLater THEN highest_ended_number
                                  ELSE [n \in Nodes |-> HighestEndedNumbers(n, new_headers[n])]

\* does the timeout begin for q's request, which is to be computed at n after this act (same: n had it before): it
\* came, or it was not to be computed before
TimeoutBegins(n, q, same) == ~same \/ q \notin ToCompute(n, headers[n])
\* after an act with HearsCompletionLater: whose timeout begins, and what each node computes
MarkAwaitingTimeout ==
    awaits_timeout' = [n \in Nodes |-> [q \in Requesters |->
                         LET same == is_running[n] /\ headers[n][q].number = headers'[n][q].number
                             /\ headers[n][q].tokens >= 0 IN
                         /\ is_running'[n] /\ q \in ToCompute(n, headers[n])'
                         /\ TimeoutBegins(n, q, same) \/ awaits_timeout[n][q]]]
ChooseRuns ==
    held_run' = [n \in Nodes |->
                   IF ~is_running'[n] THEN NoRequest
                   ELSE LET to_compute == ToCompute(n, headers[n])' IN
                        IF to_compute # {} THEN RequestToComputeHolding(headers'[n], to_compute, awaits_timeout'[n],
                                                                        held_run[n])
                        ELSE IF \E q \in Requesters : headers'[n][q].tokens >= 0
                                                      /\ NameOf(headers'[n], q) = held_run[n] THEN held_run[n]
                        ELSE NoRequest]
\* the runs after an act that leaves some nodes (without_run) none
UpdateRuns(without_run) ==
    IF HearsCompletionLater THEN MarkAwaitingTimeout /\ ChooseRuns
    ELSE held_run' = [n \in Nodes |-> IF n \in without_run THEN NoRequest ELSE held_run[n]] /\ UNCHANGED awaits_timeout

NoCompletionHeard == [m \in Nodes |-> [q \in Requesters |-> 0]]
NoNode == [m \in Nodes |-> FALSE]

-----------------------------------------------------------------------------
Init ==
    /\ is_running = [n \in Nodes |-> TRUE]
    /\ side = [n \in Nodes |-> 0]
    /\ headers = [n \in Nodes |-> EmptyHeaders]
    /\ written_headers = [n \in Nodes |-> EmptyHeaders]
    /\ held_run = [n \in Nodes |-> NoRequest]
    /\ heard_complete = [n \in Nodes |-> NoCompletionHeard] /\ declared_failed = [n \in Nodes |-> NoNode]
    /\ completion_heard_since = [n \in Nodes |-> NoNode]
    /\ awaits_timeout = [n \in Nodes |-> [q \in Requesters |-> FALSE]]
    /\ has_heard_node = [n \in Nodes |-> FALSE]
    /\ reported_number = [n \in Nodes |-> 0]
    /\ highest_ended_number = [n \in Nodes |-> [q \in Requesters |-> 0]]
    /\ request_number = [q \in Requesters |-> 0]
    /\ request_index = [q \in Requesters |-> 0]
    /\ is_number_empty = [q \in Requesters |-> FALSE]
    /\ is_talking = [q \in Requesters |-> FALSE]
    /\ writers_of_announced = [q \in Requesters |-> {}]
    /\ is_accepted = [q \in Requesters |-> FALSE]
    /\ tokens_taken = [r \in Requests |-> 0]
    /\ got_wrong_token = FALSE
    /\ number_known_everywhere = 0
    /\ kills = 0 /\ cuts = 0 /\ wipes = 0

\* n hears a word of m: of q's request, its entry and, with HearsCompletionLater, whether m has every token; or of none
\* (-1); and the greatest number m knows. echo: the word echoes one of n's, so n takes m as failed no more. The request
\* itself is asked for and given: it comes with an echo
Hear(n, m) ==
    /\ n # m /\ CanHear(n, m)
    /\ \E q \in Requesters \cup {-1}, itself \in MayComeItself, echo \in (IF declared_failed[n][m] THEN BOOLEAN
                                                                          ELSE {FALSE}) :
       LET new_headers == IF q \in TellableRequests(m) \cup AnsweredRequests(n, m)
                          THEN [headers[n] EXCEPT ![q] = JoinedEntry(@, HeardEntry(SaidHeaders(m)[q], itself))]
                          ELSE headers[n]
           new_complete == IF q = -1 \/ ~HearsCompletionLater THEN heard_complete[n]
                           ELSE [x \in Nodes |->
                                   IF x = m THEN [heard_complete[n][m] EXCEPT ![q] = CompletionSaid(m, q)]
                                   ELSE IF x # n
                                   THEN [heard_complete[n][x] EXCEPT ![q] =
                                            HeardThroughThird(@, heard_complete[m][x][q])]
                                   ELSE heard_complete[n][x]]
           still_failed == declared_failed[n][m] /\ ~echo
           still_heard_since == still_failed /\ (completion_heard_since[n][m] \/ (q # -1 /\ CompletionSaid(m, q) > 0))
           request_came == q # -1 /\ new_headers[q].tokens >= 0
           /\ (headers[n][q].tokens = -1 \/ headers[n][q].number # new_headers[q].number)
       IN
       /\ q = -1 => itself
       /\ request_came => ~still_failed
       /\ \/ new_headers # headers[n] \/ new_complete # heard_complete[n] \/ still_failed # declared_failed[n][m]
          \/ still_heard_since # completion_heard_since[n][m]
          \/ q = -1 /\ (~has_heard_node[n] \/ GreatestKnownNumber(m) > GreatestKnownNumber(n))
       /\ PutHeaders([headers EXCEPT ![n] = new_headers],
                     [reported_number EXCEPT ![n] = Max(@, GreatestKnownNumber(m))])
       /\ heard_complete' = [heard_complete EXCEPT ![n] = new_complete]
       /\ declared_failed' = [declared_failed EXCEPT ![n][m] = still_failed]
       /\ completion_heard_since' = [completion_heard_since EXCEPT ![n][m] = still_heard_since]
    /\ has_heard_node' = [has_heard_node EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<world, requester>> /\ UpdateRuns({})

\* what every node says that n hears came to n, and n takes none of them as failed: the timeout is longer than that
\* takes
AllWordsArrived(n) ==
    \A m \in Nodes \ {n} :
        CanHear(n, m) => ~declared_failed[n][m] /\ \A q \in Requesters : heard_complete[n][m][q] = CompletionSaid(m, q)
\* the timeout went by since n last heard m: n takes it as failed. The same for what m said since it was so taken
DeclareFailed(n, m) ==
    /\ HearsCompletionLater /\ n # m /\ is_running[n] /\ ~CanHear(n, m) /\ ~declared_failed[n][m] /\ AllWordsArrived(n)
    /\ declared_failed' = [declared_failed EXCEPT ![n][m] = TRUE]
    /\ UNCHANGED <<world, node_state, requester, heard_complete, completion_heard_since>> /\ UpdateRuns({})
ForgetCompletionHeard(n, m) ==
    /\ completion_heard_since[n][m] /\ is_running[n] /\ ~CanHear(n, m)
    /\ completion_heard_since' = [completion_heard_since EXCEPT ![n][m] = FALSE]
    /\ UNCHANGED <<world, node_state, requester, heard_complete, declared_failed>> /\ UpdateRuns({})
\* the timeout went by since it began for a request at n
TimeoutElapsed(n) == AllWordsArrived(n)
TimeoutPasses(n, q) ==
    /\ awaits_timeout[n][q] /\ is_running[n] /\ TimeoutElapsed(n)
    /\ awaits_timeout' = [awaits_timeout EXCEPT ![n][q] = FALSE]
    /\ UNCHANGED <<world, node_state, requester, hearing>> /\ ChooseRuns

\* n, which has q's request, takes the tokens of it that m has: asked for by name
TakeTokens(n, m, q) ==
    /\ n # m /\ CanHear(n, m) /\ headers[n][q].tokens >= 0
    /\ SaidHeaders(m)[q].number = headers[n][q].number /\ SaidHeaders(m)[q].tokens > headers[n][q].tokens
    /\ PutHeaders([headers EXCEPT ![n][q].tokens = SaidHeaders(m)[q].tokens], reported_number)
    /\ UNCHANGED <<world, has_heard_node, requester, hearing>> /\ UpdateRuns({})

\* of a header h, on what is written so far, d: a number new to d is written first, the request that came with it not
\* yet
NumbersWrittenFirst(d, h) ==
    [q \in Requesters |-> IF h[q].number > d[q].number /\ h[q].tokens >= 0
                          THEN [h[q] EXCEPT !.tokens = -1, !.index = 0] ELSE h[q]]
\* what n put is written: its storage answers; all of it, or the numbers before the requests that came with them
Write(n) ==
    /\ WritesLater /\ is_running[n] /\ written_headers[n] # headers[n]
    /\ \E d \in {headers[n], NumbersWrittenFirst(written_headers[n], headers[n])} :
       /\ written_headers' = [written_headers EXCEPT ![n] = d]
       /\ reported_number' = [reported_number EXCEPT ![n] = ReportedIfGreater(d, @)]
       /\ highest_ended_number' = [highest_ended_number EXCEPT ![n] = HighestEndedNumbers(n, d)]
    /\ UNCHANGED <<world, headers, has_heard_node, requester, hearing>> /\ UpdateRuns({})

\* with NodesPerToken > 1: n takes up the run of the request it is to compute, dropping the run it held; with none
\* to compute it keeps that
SwitchRun(n) ==
    /\ NodesPerToken > 1 /\ is_running[n] /\ RequestToCompute(n, headers[n]) \notin {NoRequest, held_run[n]}
    /\ held_run' = [held_run EXCEPT ![n] = RequestToCompute(n, headers[n])]
    /\ PutHeaders([headers EXCEPT ![n] = IF \E q \in Queued(@) : NameOf(@, q) = held_run[n]
                                         THEN HeadersAfterDisplacing(@, held_run[n][1]) ELSE @], reported_number)
    /\ UNCHANGED <<world, has_heard_node, requester, hearing, awaits_timeout>>

\* the producers, running, on one side, each computing q's request, produce its next token, into their headers
ProduceToken(producers, q) ==
    /\ \A producer \in producers : is_running[producer] /\ q \in Queued(headers[producer])
                             /\ headers[producer][q].tokens >= 0
                             /\ Computing(producer) = NameOf(headers[producer], q)
    /\ \A producer, other \in producers : side[producer] = side[other]
                                    /\ headers[producer][q].number = headers[other][q].number
                                    /\ headers[producer][q].tokens = headers[other][q].tokens
    /\ PutHeaders([n \in Nodes |-> IF n \in producers THEN [headers[n] EXCEPT ![q].tokens = @ + 1] ELSE headers[n]],
                  reported_number)
    /\ UNCHANGED <<world, has_heard_node, requester, hearing>> /\ UpdateRuns({})

-----------------------------------------------------------------------------
(* The requester: nothing it does is taken to happen                         *)

\* the number q takes, having heard x reported: greater than x, and than any it used
ChosenNumber(q, x) == Max(x, request_number[q]) + 1

\* requester q tells its number to node n: to one after another, in an order of its own, leaving one that told it that
\* it wrote it, and passing over one that does not answer. (An empty number goes round among the nodes only to those
\* that have a request of q's: that enough of them write it is q's own doing)
TalksTo(q, n) ==
    LET turn(m) == (m - q) % N IN
    TellsAnyNode \/ (n \notin writers_of_announced[q]
                     /\ \A m \in Nodes : turn(m) < turn(n) => m \in writers_of_announced[q] \/ ~is_running[m])

\* q says a number of its own: whatever it asked for before has ended
AnnounceNumber(q, number, index, is_empty) ==
    /\ request_number' = [request_number EXCEPT ![q] = number] /\ request_index' = [request_index EXCEPT ![q] = index]
    /\ is_number_empty' = [is_number_empty EXCEPT ![q] = is_empty]
    /\ is_talking' = [is_talking EXCEPT ![q] = TRUE]
    /\ writers_of_announced' = [writers_of_announced EXCEPT ![q] = {}]
    /\ is_accepted' = [is_accepted EXCEPT ![q] = FALSE]

\* q has its next request, and hears node n report a number: it takes its own. When the nodes come to hear of it is
\* HearRequester's: soon, or long after
StartRequest(q, n) ==
    /\ request_index[q] < MaxRequests /\ is_running[n] /\ MayReport(n)
    /\ ChosenNumber(q, GreatestKnownNumber(n)) <= MaxNumber
    /\ AnnounceNumber(q, ChosenNumber(q, GreatestKnownNumber(n)), request_index[q] + 1, FALSE)
    /\ UNCHANGED <<world, node_state, hearing, received>> /\ UpdateRuns({})

\* q, which took its last token, says so by its chosen number, with no request behind it: it need hear no node for that
EndRequest(q) ==
    /\ RequestersEnd /\ TookAllTokens(q) /\ ~is_number_empty[q] /\ request_number[q] < MaxNumber
    /\ AnnounceNumber(q, request_number[q] + 1, request_index[q], TRUE)
    /\ UNCHANGED <<world, node_state, hearing, received>> /\ UpdateRuns({})

\* q falls silent, at any time; or talks again, while there is something it wants
FallSilent(q) ==
    /\ is_talking[q]
    /\ is_talking' = [is_talking EXCEPT ![q] = FALSE]
    /\ UNCHANGED <<world, node_state, hearing, saying, acceptance, received>> /\ UpdateRuns({})
TalkAgain(q) ==
    /\ request_number[q] > 0 /\ ~is_talking[q] /\ IF is_number_empty[q] THEN ~is_accepted[q] ELSE ~TookAllTokens(q)
    /\ is_talking' = [is_talking EXCEPT ![q] = TRUE]
    /\ UNCHANGED <<world, node_state, hearing, saying, acceptance, received>> /\ UpdateRuns({})

\* q takes the next token of its request, of a node that is running and has it written; with the last it has done
\* talking
TakeToken(q) ==
    /\ RequestersEnd /\ request_number[q] > 0 /\ ~is_number_empty[q] /\ ~TookAllTokens(q)
    /\ LET r == <<q, request_index[q]>> IN
       \E n \in Nodes :
          /\ is_running[n] /\ SaidHeaders(n)[q].number = request_number[q] /\ SaidHeaders(n)[q].tokens > tokens_taken[r]
          /\ tokens_taken' = [tokens_taken EXCEPT ![r] = @ + 1]
          /\ is_talking' = [is_talking EXCEPT ![q] = @ /\ tokens_taken[r] + 1 < TokenCount]
          /\ got_wrong_token' = (got_wrong_token \/ SaidHeaders(n)[q].index # request_index[q])
    /\ UNCHANGED <<world, node_state, hearing, saying, acceptance>> /\ UpdateRuns({})

\* a node takes a request it hears of, whoever told what of it before
Admits(q) == TRUE

\* n hears requester q, which says its number, and the request itself with it or not yet
HearRequester(n, q) ==
    /\ is_running[n] /\ TalksTo(q, n) /\ is_talking[q] /\ Admits(q)
    /\ \E itself \in (IF is_number_empty[q] THEN {FALSE} ELSE MayComeItself) :
       LET w == [number |-> request_number[q], tokens |-> IF itself THEN 0
                                                          ELSE -1, index |-> IF itself THEN request_index[q] ELSE 0] IN
       /\ JoinedEntry(headers[n][q], w) # headers[n][q]
       /\ PutHeaders([headers EXCEPT ![n][q] = JoinedEntry(@, w)], reported_number)
    /\ UNCHANGED <<world, has_heard_node, requester, hearing>> /\ UpdateRuns({})

\* the nodes that told a requester that they wrote its number are enough
EnoughWriters(X) == Cardinality(X) >= RequiredWriters

\* q hears node n say that it wrote q's number, with the request itself if there is one. With the last it needs q was
\* told: the network relies on it no more, and it falls silent
HearWrote(q, n) ==
    /\ is_running[n] /\ is_talking[q] /\ ~is_accepted[q] /\ n \notin writers_of_announced[q]
    /\ SaidHeaders(n)[q].number = request_number[q] /\ (is_number_empty[q] \/ SaidHeaders(n)[q].tokens >= 0)
    /\ LET writers == writers_of_announced[q] \cup {n} IN
       /\ writers_of_announced' = [writers_of_announced EXCEPT ![q] = IF EnoughWriters(writers) THEN {} ELSE writers]
       /\ is_accepted' = [is_accepted EXCEPT ![q] = EnoughWriters(writers)]
       /\ is_talking' = [is_talking EXCEPT ![q] = ~EnoughWriters(writers)]
    /\ UNCHANGED <<world, node_state, hearing, saying, received>> /\ UpdateRuns({})

-----------------------------------------------------------------------------
(* Faults                                                                    *)

\* n is killed: what it put and did not write is lost, its run, and what it had in memory of others' reports
Kill(n) ==
    /\ n \in NodesThatMayBeKilled /\ is_running[n] /\ kills < MaxKills
    /\ is_running' = [is_running EXCEPT ![n] = FALSE]
    /\ kills' = kills + 1
    /\ headers' = [headers EXCEPT ![n] = HeadersAfterRestart(written_headers[n])]
    /\ written_headers' = [written_headers EXCEPT ![n] = HeadersAfterRestart(written_headers[n])]
    /\ heard_complete' = [heard_complete EXCEPT ![n] = NoCompletionHeard]
    /\ declared_failed' = [declared_failed EXCEPT ![n] = NoNode]
    /\ completion_heard_since' = [completion_heard_since EXCEPT ![n] = NoNode]
    /\ has_heard_node' = [has_heard_node EXCEPT ![n] = FALSE] /\ reported_number' = [reported_number EXCEPT ![n] = 0]
    /\ UNCHANGED <<side, number_known_everywhere, cuts, wipes, highest_ended_number, requester>> /\ UpdateRuns({n})

\* n restarts, with what its storage holds
Restart(n) ==
    /\ KilledRestart /\ ~is_running[n]
    /\ is_running' = [is_running EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<side, number_known_everywhere, kills, cuts, wipes, node_state, requester, hearing>> /\ UpdateRuns({})

\* the greatest number that came to every node: each wrote that number of its requester, or a greater one; now, or as a
\* storage was wiped before
NumberKnownEverywhere ==
    Max(number_known_everywhere, MaxOf({MinOf({written_headers[n][q].number : n \in Nodes}) : q \in Requesters}))

\* n's storage is wiped, n running or down: n has nothing of any header
Wipe(n) ==
    /\ wipes < MaxWipes /\ (headers[n] # EmptyHeaders \/ written_headers[n] # EmptyHeaders)
    /\ headers' = [headers EXCEPT ![n] = EmptyHeaders]
    /\ written_headers' = [written_headers EXCEPT ![n] = EmptyHeaders]
    /\ heard_complete' = [heard_complete EXCEPT ![n] = NoCompletionHeard]
    /\ declared_failed' = [declared_failed EXCEPT ![n] = NoNode]
    /\ completion_heard_since' = [completion_heard_since EXCEPT ![n] = NoNode]
    /\ has_heard_node' = [has_heard_node EXCEPT ![n] = FALSE] /\ reported_number' = [reported_number EXCEPT ![n] = 0]
    /\ highest_ended_number' = [highest_ended_number EXCEPT ![n] = [q \in Requesters |-> 0]]
    /\ wipes' = wipes + 1 /\ number_known_everywhere' = NumberKnownEverywhere
    /\ UNCHANGED <<is_running, side, kills, cuts, requester>> /\ UpdateRuns({n})

\* the nodes of cut_off are parted from the others
CutInTwo(cut_off) ==
    /\ cuts < MaxCuts /\ \A n \in Nodes : side[n] = 0
    /\ side' = [n \in Nodes |-> IF n \in cut_off THEN 1 ELSE 0]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<is_running, number_known_everywhere, kills, wipes, node_state, requester, hearing>> /\ UpdateRuns({})

Heal ==
    /\ \E n \in Nodes : side[n] # 0
    /\ side' = [n \in Nodes |-> 0]
    /\ UNCHANGED <<is_running, number_known_everywhere, kills, cuts, wipes, node_state, requester, hearing>>
    /\ UpdateRuns({})

-----------------------------------------------------------------------------
\* what the network does by itself, including that a node that was killed restarts (KilledRestart) and a cut heals
NetworkActs ==
    \/ \E n, m \in Nodes : Hear(n, m) \/ DeclareFailed(n, m) \/ ForgetCompletionHeard(n, m)
    \/ \E n \in Nodes, q \in Requesters : TimeoutPasses(n, q)
    \/ \E n, m \in Nodes, q \in Requesters : TakeTokens(n, m, q)
    \/ \E n \in Nodes : Write(n) \/ SwitchRun(n) \/ Restart(n)
    \/ \E producers \in TokenProducerGroups, q \in Requesters : ProduceToken(producers, q)
    \/ \E n \in Nodes, q \in Requesters : HearRequester(n, q) \/ HearWrote(q, n)
    \/ Heal

Next ==
    \/ NetworkActs
    \/ \E n \in Nodes : Kill(n) \/ Wipe(n)
    \* node 0 stays on side 0: a cut is a set of the other nodes (the same cut with the sides named the other way round
    \* is the same world)
    \/ \E cut_off \in (SUBSET (Nodes \ {0})) \ {{}} : CutInTwo(cut_off)
    \/ \E q \in Requesters : EndRequest(q) \/ FallSilent(q) \/ TalkAgain(q) \/ TakeToken(q)
                             \/ \E n \in Nodes : StartRequest(q, n)

\* the network's acts are taken when they go on being possible. Nothing of the requester's is, and no fault.
\*
\* Every behavior has finitely many acts of the network's: what a node holds only grows, to a bound (an entry's number,
\* then the request itself, then its tokens; what others reported), a node's run follows from what the nodes hold, a
\* requester has at most MaxRequests requests and counts at most RequiredWriters nodes for each number, and the faults
\* are bounded. So one weak fairness for all the network's acts is the same as one for each: from some time on the
\* network does nothing more, and what it could do whatever the requesters do is done (a requester may go on falling
\* silent and talking again for ever)
Fairness == WF_vars(NetworkActs)

Spec == Init /\ [][Next]_vars /\ Fairness

\* the network can do nothing more
AtRest == ~ENABLED NetworkActs

-----------------------------------------------------------------------------
(* Properties                                                                *)

PossibleHeaders == [Requesters -> [number : 0 .. MaxNumber, tokens : -1 .. TokenCount, index : 0 .. MaxRequests]]

TypeOK ==
    /\ is_running \in [Nodes -> BOOLEAN] /\ side \in [Nodes -> {0, 1}] /\ number_known_everywhere \in 0 .. MaxNumber
    /\ headers \in [Nodes -> PossibleHeaders] /\ written_headers \in [Nodes -> PossibleHeaders]
    /\ held_run \in [Nodes -> (Requesters \X (1 .. MaxNumber)) \cup {NoRequest}]
    /\ has_heard_node \in [Nodes -> BOOLEAN]
    /\ heard_complete \in [Nodes -> [Nodes -> [Requesters -> 0 .. MaxNumber]]]
    /\ declared_failed \in [Nodes -> [Nodes -> BOOLEAN]]
    /\ completion_heard_since \in [Nodes -> [Nodes -> BOOLEAN]] /\ awaits_timeout \in [Nodes -> [Requesters -> BOOLEAN]]
    /\ reported_number \in [Nodes -> 0 .. MaxNumber]
    /\ highest_ended_number \in [Nodes -> [Requesters -> 0 .. MaxNumber]]
    /\ request_number \in [Requesters -> 0 .. MaxNumber] /\ request_index \in [Requesters -> 0 .. MaxRequests]
    /\ is_number_empty \in [Requesters -> BOOLEAN]
    /\ is_talking \in [Requesters -> BOOLEAN] /\ is_accepted \in [Requesters -> BOOLEAN]
    /\ writers_of_announced \in [Requesters -> SUBSET Nodes] /\ tokens_taken \in [Requests -> 0 .. TokenCount]
    /\ got_wrong_token \in BOOLEAN
    /\ kills \in 0 .. MaxKills /\ cuts \in 0 .. MaxCuts /\ wipes \in 0 .. MaxWipes

\* r is its requester's request now
IsCurrent(r) == request_index[r[1]] = r[2] /\ ~is_number_empty[r[1]]
\* ... and was accepted
IsAccepted(r) == IsCurrent(r) /\ is_accepted[r[1]]
\* r is computed to its last token, which is written in the storage of a node that is running
IsComplete(r) ==
    IsCurrent(r) /\ \E n \in Nodes : is_running[n] /\ written_headers[n][r[1]].number = request_number[r[1]]
                                              /\ written_headers[n][r[1]].tokens = TokenCount

\* an accepted request is computed to its last token, or its requester ends it: whether the requester speaks or not
AcceptedIsCompleteOrEnded == \A r \in Requests : IsAccepted(r) ~> (IsComplete(r) \/ IsEnded(r))

\* no lane is taken for ever: in the end nothing is queued at any node that is running (a request queued is computed to
\* its last token or ended; requests are finitely many)
QueuesDrain == <>[](\A n \in Nodes : is_running[n] => Queued(headers[n]) = {})

\* what a node has written only grows (unless its storage is wiped): a requester's number; of the same number, the
\* request itself, then its tokens
WrittenGrows ==
    [][\A n \in Nodes, q \in Requesters : wipes' = wipes =>
         \/ written_headers[n][q].number < written_headers'[n][q].number
         \/ written_headers[n][q].number = written_headers'[n][q].number
            /\ written_headers[n][q].tokens <= written_headers'[n][q].tokens]_vars

\* an ended request is not brought back to life: a node that has written that a requester is at a number has it so ever
\* after (unless its storage is wiped)
EndedStays == [][\A n \in Nodes, q \in Requesters :
                    wipes' = wipes => written_headers[n][q].number <= written_headers'[n][q].number]_vars

\* the same as it is seen: a node has no request that it learned had ended (one that forgets so would take it up again
\* of one that comes back holding it, and compute it once more)
NoEndedRequestRevived ==
    \A n \in Nodes, q \in Requesters : headers[n][q].tokens >= 0 => headers[n][q].number > highest_ended_number[n][q]

\* a request keeps its place: once a number came to every node, any number a requester takes on hearing a node report is
\* greater. So of a request that came to all, what is before it is what was there, and of each requester at the most the
\* one request it had taken a number for by then: it only grows less. (The premise, where storages are wiped: the
\* first word a node hears after it is not of another that was wiped and heard none since. Checked with one wiped)
RequestKeepsItsPlace == \A q \in Requesters, n \in Nodes : is_running[n] /\ MayReport(n)
                                                           => ChosenNumber(q, GreatestKnownNumber(n))
                                                              > NumberKnownEverywhere

\* a node is taken off a request it is still to compute for another it is to compute, never for one a node it hears says
\* it holds every token of: it would drop its run, and take up in its place one of which it only wants the tokens
NoNeedlessSwitch ==
    [][\A n \in Nodes :
         (/\ is_running[n] /\ is_running'[n] /\ Computing(n)' \notin {NoRequest, Computing(n)}
          /\ \E q \in ToCompute(n, headers[n])' : NameOf(headers'[n], q) = Computing(n))
         => Computing(n)'[1] \notin CompleteElsewhere(n, headers[n])']_vars

RunningNodes == {n \in Nodes : is_running[n]}
\* The same at rest. As every behavior comes to what the network does no more, and may stay there for good (the
\* requesters silent, no more faults), AcceptedIsCompleteOrEnded and QueuesDrain hold if and only if what they ask for
\* holds in every state at rest (AcceptedIsCompleteOrEnded: given that what is written of an accepted request's tokens
\* is not wiped after it is done, else
\* AcceptedCompleteAtRest asks more). These are invariants, and are checked far faster (what each asks for is looked at
\* first: whether a state is at rest takes longest to tell)
AcceptedAreCompleteOrEnded == \A r \in Requests : IsAccepted(r) => IsComplete(r) \/ IsEnded(r)
AcceptedCompleteAtRest == AcceptedAreCompleteOrEnded \/ ~AtRest
IsDrained == \A n \in Nodes : is_running[n] => Queued(headers[n]) = {}
DrainedAtRest == IsDrained \/ ~AtRest
\* a requester that goes on talking is told, while there are as many nodes as must tell it; and its request is computed,
\* while there are as many as a token takes
TalkersAreServed ==
    \A q \in Requesters : is_talking[q] =>
        /\ is_accepted[q] \/ Cardinality(RunningNodes) < RequiredWriters
        /\ is_number_empty[q] \/ IsComplete(<<q, request_index[q]>>) \/ Cardinality(RunningNodes) < NodesPerToken
TalkersServedAtRest == TalkersAreServed \/ ~AtRest
\* the three in one, so that whether a state is at rest is asked once
AllAtRest == (AcceptedAreCompleteOrEnded /\ IsDrained /\ TalkersAreServed) \/ ~AtRest
\* a request that ended is dropped: no node has a request of a requester that some node knows to be at a greater
\* number. (That it ended need not come to a node that has nothing of it)
EndedDroppedAtRest ==
    \/ \A q \in Requesters, n, m \in Nodes : is_running[n] /\ is_running[m] /\ written_headers[n][q].tokens >= 0
                                             => written_headers[m][q].number <= written_headers[n][q].number
    \/ ~AtRest

\* With HearsCompletionLater. n drops a request it is still to compute, for another
SwitchesFromUnfinishedRun(n) ==
    /\ is_running[n] /\ is_running'[n] /\ held_run'[n] \notin {NoRequest, held_run[n]}
    /\ \E q \in ToCompute(n, headers[n])' : NameOf(headers'[n], q) = held_run[n]
RequestNames == Requesters \X (1 .. MaxNumber)
\* a node that n can hear holds every token of request r, whether n heard so or not
CompleteAtHeardNode(n, r) == \E m \in Nodes \ {n} : CanHear(n, m) /\ written_headers[m][r[1]].number = r[2]
                                                    /\ written_headers[m][r[1]].tokens = TokenCount
\* ... n heard it say so, since it took it as failed, and takes it so still
CompletionHeardFromFailed(n, r) ==
    \E m \in Nodes \ {n} : /\ CanHear(n, m) /\ written_headers[m][r[1]].number = r[2]
                           /\ written_headers[m][r[1]].tokens = TokenCount
                           /\ heard_complete[n][m][r[1]] = r[2] /\ declared_failed[n][m]
                           /\ completion_heard_since[n][m]
\* a node does not go back to a request that is done
NoSwitchToComplete ==
    [][\A n \in Nodes, r \in RequestNames :
           SwitchesFromUnfinishedRun(n) /\ held_run'[n] = r
               => ~(CompleteAtHeardNode(n, r) /\ CompleteAtHeardNode(n, r)')]_vars
NoSwitchToSaidComplete ==
    [][\A n \in Nodes, r \in RequestNames :
           SwitchesFromUnfinishedRun(n) /\ held_run'[n] = r => ~CompletionHeardFromFailed(n, r)']_vars

\* What the requester of a request may observe (Ideal, ../../observed/ideal/): it gets the request's tokens one after
\* another, and no other request's; and every one of them if it goes on wanting that request, says so until it is told,
\* and takes the tokens there are. That a request's token is the right one is not this model's: a value's name fixes its
\* bits
AsIdeal(r) == INSTANCE Ideal WITH TokenCount <- TokenCount, delivered <- tokens_taken[r], correct <- ~got_wrong_token
IdealSafe == \A r \in Requests : AsIdeal(r)!SafeSpec
IdealLive ==
    \A r \in Requests :
        (<>[](request_index[r[1]] = r[2] /\ (is_talking[r[1]] \/ is_accepted[r[1]] \/ TookAllTokens(r[1])))
         /\ WF_vars(TakeToken(r[1])))
        => AsIdeal(r)!AllDelivered

=============================================================================
