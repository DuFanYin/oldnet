----------------------------- MODULE FetchSeveral -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - the round is the value's own; whether a node answers is the node's,     *)
(*   one for all the values                                                  *)
(* In worlds of: one fetcher that lacks two values, two nodes that may hold  *)
(* them, one kill.                                                           *)
(* Checked: two worlds to the end, the largest of 48,373 distinct states;    *)
(* two broken rules, each caught. All of it takes less than a minute on      *)
(* eight CPUs, four at a time (../../expected.tsv).                          *)
(*                                                                           *)
(* A node that lacks several values at once asks the same candidates for     *)
(* them. Fetch checks how one value is taken; this module checks what        *)
(* belongs to the value and what to the node when there are several.         *)
(*                                                                           *)
(*   - The round is the value's. Each value is asked of the candidate after  *)
(*     the one it was itself asked of last, whatever the candidates were     *)
(*     asked for other values meanwhile.                                     *)
(*   - Whether a node answers is the node's. One that did not answer an      *)
(*     ask for any value is passed over by every value's round; an answer    *)
(*     to any ask says it answers again.                                     *)
(*   - How long a value has gone by a node is the value's: a node that       *)
(*     does not answer is passed over a bounded number of that value's own   *)
(*     rounds running, counted from when that value last asked it.           *)
(*                                                                           *)
(* No value is known to be held (what a node said it holds is Fetch's):      *)
(* every ask here is the search in turn, and a node asked provides the value *)
(* if it holds it. The values' holders are fixed from the start; a node may  *)
(* be killed. Datagrams are not lost here (Fetch loses them): what this      *)
(* module is about is which state an ask reads and writes.                   *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Search, FetchGuarantee

CONSTANTS
    ValueCount,  \* the values the fetcher lacks
    Holdings,    \* who holds which value: v * CandidateCount + x for each node x that holds value v (a value held by
                 \* none is asked for without end)
    MaxKills     \* at most MaxKills nodes are killed
\* (and Search's: CandidateCount, the candidates, the same for every value; MaxSkips)

ASSUME ValueCount \in Nat \ {0} /\ Holdings \subseteq 0 .. ValueCount * CandidateCount - 1 /\ MaxKills \in Nat

Nodes == 0 .. CandidateCount - 1
Values == 0 .. ValueCount - 1
None == -1
HoldersOf(v) == {x \in Nodes : v * CandidateCount + x \in Holdings}

VARIABLES
    is_running,       \* [x]: the node runs (the world's)
    is_unresponsive,  \* [x]: asked, x has not answered for long (the node's: one for all values)
    awaiting_answer,  \* [x]: asked, and not answered since (the node's)
    last_asked,       \* [v]: the node value v was asked of last (the value's)
    skipped_rounds,   \* [v][x]: the rounds of v that passed x over, running (the value's)
    asks,             \* the asks on their way: <<v, x>>
    answers,          \* [v][x]: x's answer for v on its way: "none", "holds", "not-held"
    has_value,        \* [v]: the fetcher has value v
    kills

\* what is each node's, one for all the values; and what is each value's own
answering == <<is_unresponsive, awaiting_answer>>
rounds == <<last_asked, skipped_rounds>>
in_flight == <<asks, answers>>
vars == <<is_running, answering, rounds, in_flight, has_value, kills>>

\* rule: an ask for v takes v's own round on, and no other value's
RoundsAdvanced(v) == {v}
\* rule: how long a value has gone by x is counted from when that value last asked it: an answer of x's changes nothing
SkipsAfterAnswer(x) == skipped_rounds

Init ==
    /\ is_running = [x \in Nodes |-> TRUE]
    /\ is_unresponsive = [x \in Nodes |-> FALSE]
    /\ awaiting_answer = [x \in Nodes |-> FALSE]
    /\ last_asked = [v \in Values |-> None]
    /\ skipped_rounds = [v \in Values |-> [x \in Nodes |-> 0]]
    /\ asks = {}
    /\ answers = [v \in Values |-> [x \in Nodes |-> "none"]]
    /\ has_value = [v \in Values |-> FALSE]
    /\ kills = 0

\* The fetcher asks x for value v: the next in v's own round, a candidate that does not answer passed over while it has
\* been fewer than MaxSkips of v's rounds. (An ask to a node that was killed is lost at once)
Ask(v, x) ==
    /\ ~has_value[v]
    /\ IsNextInRound(Nodes, last_asked[v], x, is_unresponsive, skipped_rounds[v])
    /\ skipped_rounds' = [w \in Values |-> IF w \in RoundsAdvanced(v)
                                          THEN SkipsAfterAsking(Nodes, last_asked[v], x, skipped_rounds[v])
                                          ELSE skipped_rounds[w]]
    /\ last_asked' = [w \in Values |-> IF w \in RoundsAdvanced(v) THEN x ELSE last_asked[w]]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = TRUE]
    /\ asks' = IF is_running[x] THEN asks \cup {<<v, x>>} ELSE asks
    /\ UNCHANGED <<is_running, is_unresponsive, answers, has_value, kills>>

\* an answer's time goes by with none: x is taken as not answering, for every value (it may yet answer)
Unanswered(x) ==
    /\ awaiting_answer[x] /\ ~is_unresponsive[x]
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<is_running, awaiting_answer, rounds, in_flight, has_value, kills>>

\* the ask comes to x, which answers by what it holds
AskArrives(v, x) ==
    /\ <<v, x>> \in asks
    /\ asks' = asks \ {<<v, x>>}
    /\ answers' = [answers EXCEPT ![v][x] = IF x \in HoldersOf(v) THEN "holds" ELSE "not-held"]
    /\ UNCHANGED <<is_running, answering, rounds, has_value, kills>>

\* x's answer for v comes to the fetcher: x answers (the node's, whatever value the ask was for), and provides v if it
\* holds it. How many of a value's rounds passed x over is that value's, and stands until the value itself asks x: an
\* answer to another value's ask does not begin the count again (it would, each time, and a value's round could go by
\* the one node that holds it for ever)
AnswerArrives(v, x) ==
    /\ answers[v][x] # "none"
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = FALSE]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = FALSE]
    /\ skipped_rounds' = SkipsAfterAnswer(x)
    /\ has_value' = [has_value EXCEPT ![v] = has_value[v] \/ answers[v][x] = "holds"]
    /\ answers' = [answers EXCEPT ![v][x] = "none"]
    /\ UNCHANGED <<is_running, last_asked, asks, kills>>

\* a node is killed: what is on its way to it or from it is lost with it
Kill(x) ==
    /\ kills < MaxKills /\ is_running[x]
    /\ is_running' = [is_running EXCEPT ![x] = FALSE]
    /\ asks' = {a \in asks : a[2] # x}
    /\ answers' = [v \in Values |-> [answers[v] EXCEPT ![x] = "none"]]
    /\ kills' = kills + 1
    /\ UNCHANGED <<answering, rounds, has_value>>

Next ==
    \/ \E v \in Values, x \in Nodes : Ask(v, x) \/ AskArrives(v, x) \/ AnswerArrives(v, x)
    \/ \E x \in Nodes : Unanswered(x) \/ Kill(x)

\* each value that is lacked is asked for; a datagram on its way arrives; a node that does not answer is found so
Fairness ==
    /\ \A v \in Values : WF_vars(\E x \in Nodes : Ask(v, x))
    /\ \A v \in Values, x \in Nodes : WF_vars(AskArrives(v, x)) /\ WF_vars(AnswerArrives(v, x))
    /\ \A x \in Nodes : WF_vars(Unanswered(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_running \in [Nodes -> BOOLEAN] /\ is_unresponsive \in [Nodes -> BOOLEAN]
    /\ awaiting_answer \in [Nodes -> BOOLEAN]
    /\ last_asked \in [Values -> Nodes \cup {None}]
    /\ skipped_rounds \in [Values -> [Nodes -> 0 .. MaxSkips]]
    /\ asks \subseteq (Values \X {x \in Nodes : is_running[x]})
    /\ answers \in [Values -> [Nodes -> {"none", "holds", "not-held"}]]
    /\ has_value \in [Values -> BOOLEAN] /\ kills \in 0 .. MaxKills

\* a value a running node goes on holding is taken, whatever else the fetcher asks for meanwhile
Fetched == \A v \in Values : FetchedWhenHeld(\E x \in HoldersOf(v) : is_running[x], has_value[v])

=============================================================================
