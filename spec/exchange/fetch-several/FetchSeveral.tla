----------------------------- MODULE FetchSeveral -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - the turn is the value's own; whether a node answers is the node's,      *)
(*   one for all the values                                                  *)
(* In worlds of: one fetcher that lacks two values, two nodes that may hold  *)
(* them, one stop.                                                           *)
(* Checked: two worlds to the end, the largest of 48,373 distinct states;    *)
(* two broken rules, each caught. All of it takes less than a minute on      *)
(* eight CPUs, four at a time (../../expected.tsv).                          *)
(*                                                                           *)
(* A node that lacks several values at once asks the same candidates for     *)
(* them. Fetch checks how one value is taken; this module checks what        *)
(* belongs to the value and what to the node when there are several.         *)
(*                                                                           *)
(*   - The turn is the value's. Each value is asked of the candidate after   *)
(*     the one it was itself asked of last, whatever the candidates were     *)
(*     asked for other values meanwhile.                                     *)
(*   - Whether a node answers is the node's. One that did not answer an      *)
(*     ask for any value is passed over by every value's turn; an answer     *)
(*     to any ask says it answers again.                                     *)
(*   - How long a value has gone by a node is the value's: a node that       *)
(*     does not answer is passed over a bounded number of that value's own   *)
(*     turns running, counted from when that value last asked it.            *)
(*                                                                           *)
(* No value is known to be held (what a node said it holds is Fetch's):      *)
(* every ask here is the search in turn, and a node asked gives the value if *)
(* it holds it. The values' holders are fixed from the start; a node may     *)
(* stop. Datagrams are not lost here (Fetch loses them): what this module is *)
(* about is which state an ask reads and writes.                             *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Search, FetchGuarantee

CONSTANTS
    ValueCount,  \* the values the fetcher lacks
    Holdings,    \* who holds which value: v * CandidateCount + x for each node x that holds value v (a value held by
                 \* none is asked for without end)
    MaxStops     \* at most MaxStops nodes stop
\* (and Search's: CandidateCount, the candidates, the same for every value; MaxSkips)

ASSUME ValueCount \in Nat \ {0} /\ Holdings \subseteq 0 .. ValueCount * CandidateCount - 1 /\ MaxStops \in Nat

Nodes == 0 .. CandidateCount - 1
Values == 0 .. ValueCount - 1
None == -1
HoldersOf(v) == {x \in Nodes : v * CandidateCount + x \in Holdings}

VARIABLES
    is_up,            \* [x]: the node runs (the world's)
    is_unresponsive,  \* [x]: asked, x has not answered for long (the node's: one for all values)
    awaiting_answer,  \* [x]: asked, and not answered since (the node's)
    last_asked,       \* [v]: the node value v was asked of last (the value's)
    skipped_turns,    \* [v][x]: the turns of v that passed x over, running (the value's)
    asks,             \* the asks on their way: <<v, x>>
    answers,          \* [v][x]: x's answer for v on its way: "none", "holds", "lacks"
    has_value,        \* [v]: the fetcher has value v
    stops

\* what is each node's, one for all the values; and what is each value's own
answering == <<is_unresponsive, awaiting_answer>>
turns == <<last_asked, skipped_turns>>
in_flight == <<asks, answers>>
vars == <<is_up, answering, turns, in_flight, has_value, stops>>

\* rule: an ask for v takes v's own turn on, and no other value's
TurnsAdvanced(v) == {v}
\* rule: how long a value has gone by x is counted from when that value last asked it: an answer of x's changes nothing
SkipsAfterAnswer(x) == skipped_turns

Init ==
    /\ is_up = [x \in Nodes |-> TRUE]
    /\ is_unresponsive = [x \in Nodes |-> FALSE]
    /\ awaiting_answer = [x \in Nodes |-> FALSE]
    /\ last_asked = [v \in Values |-> None]
    /\ skipped_turns = [v \in Values |-> [x \in Nodes |-> 0]]
    /\ asks = {}
    /\ answers = [v \in Values |-> [x \in Nodes |-> "none"]]
    /\ has_value = [v \in Values |-> FALSE]
    /\ stops = 0

\* The fetcher asks x for value v: the next in v's own turn, a candidate that does not answer passed over while it has
\* been fewer than MaxSkips of v's turns. (An ask to a node that stopped is lost at once)
Ask(v, x) ==
    /\ ~has_value[v]
    /\ IsNextInTurn(Nodes, last_asked[v], x, is_unresponsive, skipped_turns[v])
    /\ skipped_turns' = [w \in Values |-> IF w \in TurnsAdvanced(v)
                                          THEN SkipsAfterAsking(Nodes, last_asked[v], x, skipped_turns[v])
                                          ELSE skipped_turns[w]]
    /\ last_asked' = [w \in Values |-> IF w \in TurnsAdvanced(v) THEN x ELSE last_asked[w]]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = TRUE]
    /\ asks' = IF is_up[x] THEN asks \cup {<<v, x>>} ELSE asks
    /\ UNCHANGED <<is_up, is_unresponsive, answers, has_value, stops>>

\* an answer's time goes by with none: x is taken as not answering, for every value (it may yet answer)
Unanswered(x) ==
    /\ awaiting_answer[x] /\ ~is_unresponsive[x]
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<is_up, awaiting_answer, turns, in_flight, has_value, stops>>

\* the ask comes to x, which answers by what it holds
AskArrives(v, x) ==
    /\ <<v, x>> \in asks
    /\ asks' = asks \ {<<v, x>>}
    /\ answers' = [answers EXCEPT ![v][x] = IF x \in HoldersOf(v) THEN "holds" ELSE "lacks"]
    /\ UNCHANGED <<is_up, answering, turns, has_value, stops>>

\* x's answer for v comes to the fetcher: x answers (the node's, whatever value the ask was for), and gives v if it
\* holds it. How many of a value's turns passed x over is that value's, and stands until the value itself asks x: an
\* answer to another value's ask does not begin the count again (it would, each time, and a value's turn could go by the
\* one node that holds it for ever)
AnswerArrives(v, x) ==
    /\ answers[v][x] # "none"
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = FALSE]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = FALSE]
    /\ skipped_turns' = SkipsAfterAnswer(x)
    /\ has_value' = [has_value EXCEPT ![v] = has_value[v] \/ answers[v][x] = "holds"]
    /\ answers' = [answers EXCEPT ![v][x] = "none"]
    /\ UNCHANGED <<is_up, last_asked, asks, stops>>

\* a node stops: what is on its way to it or from it is lost with it
Stop(x) ==
    /\ stops < MaxStops /\ is_up[x]
    /\ is_up' = [is_up EXCEPT ![x] = FALSE]
    /\ asks' = {a \in asks : a[2] # x}
    /\ answers' = [v \in Values |-> [answers[v] EXCEPT ![x] = "none"]]
    /\ stops' = stops + 1
    /\ UNCHANGED <<answering, turns, has_value>>

Next ==
    \/ \E v \in Values, x \in Nodes : Ask(v, x) \/ AskArrives(v, x) \/ AnswerArrives(v, x)
    \/ \E x \in Nodes : Unanswered(x) \/ Stop(x)

\* each value that is lacked is asked for; a datagram on its way arrives; a node that does not answer is found so
Fairness ==
    /\ \A v \in Values : WF_vars(\E x \in Nodes : Ask(v, x))
    /\ \A v \in Values, x \in Nodes : WF_vars(AskArrives(v, x)) /\ WF_vars(AnswerArrives(v, x))
    /\ \A x \in Nodes : WF_vars(Unanswered(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_up \in [Nodes -> BOOLEAN] /\ is_unresponsive \in [Nodes -> BOOLEAN] /\ awaiting_answer \in [Nodes -> BOOLEAN]
    /\ last_asked \in [Values -> Nodes \cup {None}]
    /\ skipped_turns \in [Values -> [Nodes -> 0 .. MaxSkips]]
    /\ asks \subseteq (Values \X {x \in Nodes : is_up[x]})
    /\ answers \in [Values -> [Nodes -> {"none", "holds", "lacks"}]]
    /\ has_value \in [Values -> BOOLEAN] /\ stops \in 0 .. MaxStops

\* a value an up node goes on holding is taken, whatever else the fetcher asks for meanwhile
Fetched == \A v \in Values : FetchedWhenHeld(\E x \in HoldersOf(v) : is_up[x], has_value[v])

=============================================================================
