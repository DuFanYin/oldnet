------------------------------- MODULE Turns -------------------------------
(***************************************************************************)
(* A node that lacks several values at once asks the same candidates for   *)
(* them. Taking checks how one value is taken; this module checks what     *)
(* belongs to the value and what to the node when there are several.       *)
(*                                                                         *)
(*   - The turn is the value's. Each value is asked of the candidate after *)
(*     the one it was itself asked of last, whatever the candidates were   *)
(*     asked for other values meanwhile.                                   *)
(*   - Whether a node answers is the node's. One that did not answer an    *)
(*     ask for any value is passed over by every value's turn; an answer   *)
(*     to any ask says it answers again.                                   *)
(*   - How long a value has gone by a node is the value's: a node that     *)
(*     does not answer is passed over a bounded number of that value's own *)
(*     turns running, counted from when that value last asked it.          *)
(*                                                                         *)
(* No value is known to be held (what a node said it holds is Taking's):   *)
(* every ask here is the search in turn, and a node asked gives the value  *)
(* if it holds it. The values' holders are fixed from the start; a node    *)
(* may stop. Datagrams are not lost here (Taking loses them): what this    *)
(* module is about is which state an ask reads and writes.                 *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Search, Take

CONSTANTS
    V,        \* the values the asker lacks
    HELD,     \* who holds which value: v * N + x for each node x that holds value v (a value held by none is asked
              \* for without end)
    F         \* at most F nodes stop
\* (and Search's: N, the candidates, the same for every value; SKIPS)

Nodes == 0 .. N - 1
Values == 0 .. V - 1
NONE == -1
Held(v) == {x \in Nodes : v * N + x \in HELD}

VARIABLES
    up,       \* up[x]: the node runs                                          (the world's)
    quiet,    \* quiet[x]: asked, x has not answered for long                  (the node's: one for all values)
    waiting,  \* waiting[x]: asked, and not answered since                     (the node's)
    last,     \* last[v]: the node value v was asked of last                   (the value's)
    skipped,  \* skipped[v][x]: the turns of v that passed x over, running     (the value's)
    asks,     \* the asks on their way: <<v, x>>
    answers,  \* answers[v][x]: x's answer for v on its way: "none", "holds", "lacks"
    has,      \* has[v]: the asker has value v
    stops

vars == <<up, quiet, waiting, last, skipped, asks, answers, has, stops>>


Init ==
    /\ up = [x \in Nodes |-> TRUE]
    /\ quiet = [x \in Nodes |-> FALSE]
    /\ waiting = [x \in Nodes |-> FALSE]
    /\ last = [v \in Values |-> NONE]
    /\ skipped = [v \in Values |-> [x \in Nodes |-> 0]]
    /\ asks = {}
    /\ answers = [v \in Values |-> [x \in Nodes |-> "none"]]
    /\ has = [v \in Values |-> FALSE]
    /\ stops = 0

\* The asker asks x for value v: the next in v's own turn, a candidate that does not answer passed over while it has
\* been fewer than SKIPS of v's turns. (An ask to a node that stopped is lost at once)
Ask(v, x) ==
    /\ ~has[v]
    /\ TurnNext(Nodes, last[v], x, quiet, skipped[v])
    /\ skipped' = [skipped EXCEPT ![v] = TurnCounted(Nodes, last[v], x, skipped[v])]
    /\ last' = [last EXCEPT ![v] = x]
    /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ asks' = IF up[x] THEN asks \cup {<<v, x>>} ELSE asks
    /\ UNCHANGED <<up, quiet, answers, has, stops>>

\* an answer's time goes by with none: x is taken as not answering, for every value (it may yet answer)
Unanswered(x) ==
    /\ waiting[x] /\ ~quiet[x]
    /\ quiet' = [quiet EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<up, waiting, last, skipped, asks, answers, has, stops>>

\* the ask comes to x, which answers by what it holds
AskArrives(v, x) ==
    /\ <<v, x>> \in asks
    /\ asks' = asks \ {<<v, x>>}
    /\ answers' = [answers EXCEPT ![v][x] = IF x \in Held(v) THEN "holds" ELSE "lacks"]
    /\ UNCHANGED <<up, quiet, waiting, last, skipped, has, stops>>

\* x's answer for v comes to the asker: x answers (the node's, whatever value the ask was for), and gives v if it
\* holds it. How many of a value's turns passed x over is that value's, and stands until the value itself asks x: an
\* answer to another value's ask does not begin the count again (it would, each time, and a value's turn could go by
\* the one node that holds it for ever)
AnswerArrives(v, x) ==
    /\ answers[v][x] # "none"
    /\ quiet' = [quiet EXCEPT ![x] = FALSE]
    /\ waiting' = [waiting EXCEPT ![x] = FALSE]
    /\ has' = [has EXCEPT ![v] = has[v] \/ answers[v][x] = "holds"]
    /\ answers' = [answers EXCEPT ![v][x] = "none"]
    /\ UNCHANGED <<up, last, skipped, asks, stops>>

\* a node stops: what is on its way to it or from it is lost with it
Stop(x) ==
    /\ stops < F /\ up[x]
    /\ up' = [up EXCEPT ![x] = FALSE]
    /\ asks' = {a \in asks : a[2] # x}
    /\ answers' = [v \in Values |-> [answers[v] EXCEPT ![x] = "none"]]
    /\ stops' = stops + 1
    /\ UNCHANGED <<quiet, waiting, last, skipped, has>>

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
(* Properties                                                              *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ quiet \in [Nodes -> BOOLEAN] /\ waiting \in [Nodes -> BOOLEAN]
    /\ last \in [Values -> Nodes \cup {NONE}]
    /\ skipped \in [Values -> [Nodes -> 0 .. SKIPS]]
    /\ asks \subseteq (Values \X {x \in Nodes : up[x]})
    /\ answers \in [Values -> [Nodes -> {"none", "holds", "lacks"}]]
    /\ has \in [Values -> BOOLEAN]

\* a value an up node goes on holding is taken, whatever else the asker asks for meanwhile
Taken == \A v \in Values : TakenOf(\E x \in Held(v) : up[x], has[v])

=============================================================================
