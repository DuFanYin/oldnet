------------------------------ MODULE Awaiting ------------------------------
(***************************************************************************)
(* How a node takes a value before it is made: what it says it awaits of   *)
(* another, and what that one does with it. Taking and Turns check the     *)
(* core, where every ask is of a node that may hold the value now and      *)
(* nothing of an ask is kept. This module checks what is put on top of it  *)
(* so that a value costs no trip once it is made, for one value and one    *)
(* node that lacks it (the taker).                                         *)
(*                                                                         *)
(* The plan. The layout names the nodes that make the value (PLANNED), the *)
(* first of them the taker's counterpart (OWN). That a planned node gives  *)
(* the value needs no evidence; it is only ever refuted: the node does not *)
(* answer the taker's own asks, or it said, after the taker began to lack  *)
(* the value, that it neither holds it nor is to make it. What it said     *)
(* before that is older than the question and refutes nothing. Another     *)
(* node holding the value is no reason to leave the plan.                  *)
(*                                                                         *)
(* The list. What the taker awaits of a node is something the taker says   *)
(* of itself, whole: each time it says it, the node keeps that and nothing *)
(* of what it kept before (by the list's version). A node gives a value on *)
(* the list once it holds it; said the same list again it gives nothing    *)
(* again, unless the taker has heard the node since the node gave and      *)
(* still awaits the value: then what was given was lost.                   *)
(*                                                                         *)
(* The core stays. With no source, or the value holding the taker up for   *)
(* a period, the taker asks its candidates in turn by name (Find): a node  *)
(* that holds the value gives it, and nothing is kept of such an ask. So a *)
(* plan that fails costs time, never the value.                            *)
(*                                                                         *)
(* Each piece of state has one owner:                                      *)
(*   the world's:   up, holds, makes                                       *)
(*   the taker's need: want, has, blocked                                  *)
(*   the taker's evidence of a node: view, since, quiet, waiting, heardgen *)
(*   the taker's list to a node: said, saidver, heardver                   *)
(*   the taker's search: last, skipped                                     *)
(*   a node's copy of the taker's list: glist, gver                        *)
(*   a node's giving: gen                                                  *)
(* The rest (gave, wasted, lostgive, ownfault, wasblocked, the counts) is  *)
(* history kept for the properties.                                        *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Sequences, Search, Take

CONSTANTS
    P,        \* the first P of them are planned: the layout has them make the value (node 0: the counterpart)
    F,        \* at most F nodes stop
    SLOW,     \* at most SLOW times a node that is up is taken as not answering (its answer was slow)
    LOSSES,   \* at most LOSSES datagrams are lost
    DROPS     \* at most DROPS times the taker wants the value no more (it came another way)
\* (and Search's: N, the nodes that may give the value; SKIPS)

Nodes == 0 .. N - 1
Planned == 0 .. P - 1
OWN == 0
NONE == -1

VARIABLES
    up, holds, makes,
    want, has, blocked,
    view, since, quiet, waiting, heardgen,
    said, saidver, heardver,
    last, skipped,
    glist, gver,
    gen,
    lists,      \* on their way to a node: [to, ver, names, heard]: the taker's list to it (names: it awaits the value
                \* of it), and the latest of the node's gives the taker had heard past when it said so
    finds,      \* on their way to a node: [to, heard]: an ask by name, and the latest of the node's gives the taker had
                \* heard past when it asked
    answers,    \* answers[x]: x's datagrams on their way to the taker, in the order sent: [rec, ver, gives, gen]. They
                \* come in that order or are lost: one that overtakes another counts as the other lost until it comes
    gave, wasted, lostgive, ownfault, wasblocked, hist,
    stops, slows, losses, drops

world == <<up, holds, makes>>
need == <<want, has, blocked>>
evidence == <<view, since, quiet, waiting, heardgen>>
list == <<said, saidver, heardver>>
search == <<last, skipped>>
copy == <<glist, gver>>
flight == <<lists, finds, answers>>
history == <<gave, wasted, lostgive, ownfault, wasblocked, hist>>
counts == <<stops, slows, losses, drops>>
vars == <<world, need, evidence, list, search, copy, gen, flight, history, counts>>

\* what a node says of the value, as it is
Rec(x) == IF holds[x] THEN "holds" ELSE IF makes[x] THEN "makes" ELSE "neither"

Lacks == want /\ ~has
\* a node is refuted: it does not answer the taker's own asks; or it said, since the taker began to lack the value,
\* that it neither holds it nor is to make it
Refuted(x) == quiet[x] \/ (since[x] /\ view[x] = "neither")
\* the planned nodes not refuted, and the nodes that said they hold the value and answer
Plan == {x \in Planned : ~Refuted(x)}
Holders == {x \in Nodes : view[x] = "holds" /\ since[x] /\ ~quiet[x]}
Least(S) == CHOOSE x \in S : \A y \in S : x <= y
\* The node the value is awaited of: the first planned node not refuted (the counterpart while it is one); with none,
\* a node that said it holds the value; else none
Source == IF ~Lacks THEN NONE
          ELSE IF Plan # {} THEN Least(Plan)
          ELSE IF Holders # {} THEN Least(Holders)
          ELSE NONE
Names(x) == Source = x


Init ==
    /\ up = [x \in Nodes |-> TRUE]
    /\ makes \in [Nodes -> BOOLEAN] /\ \A x \in Nodes \ Planned : ~makes[x]
    /\ holds \in [Nodes -> BOOLEAN] /\ \A x \in Planned : ~holds[x]   \* (a planned node makes it later, or never)
    /\ want = TRUE /\ has = FALSE /\ blocked = FALSE
    \* what the taker heard of each before it began to lack the value: nothing, or that it is not to make it (it was
    \* not loaded then, or another request's): older than the question
    /\ view \in [Nodes -> {"none", "neither"}]
    /\ since = [x \in Nodes |-> FALSE]
    /\ quiet = [x \in Nodes |-> FALSE]
    /\ waiting = [x \in Nodes |-> FALSE]
    /\ heardgen = [x \in Nodes |-> 0]
    /\ said = [x \in Nodes |-> FALSE]
    /\ saidver = [x \in Nodes |-> 0]
    /\ heardver = [x \in Nodes |-> 0]
    /\ last = NONE
    /\ skipped = [x \in Nodes |-> 0]
    /\ glist = [x \in Nodes |-> FALSE]
    /\ gver = [x \in Nodes |-> 0]
    /\ gen = [x \in Nodes |-> 0]
    /\ lists = {} /\ finds = {} /\ answers = [x \in Nodes |-> <<>>]
    /\ gave = {} /\ wasted = 0 /\ lostgive = [x \in Nodes |-> 0]
    /\ ownfault = FALSE /\ wasblocked = FALSE
    /\ hist = [x \in Nodes |-> <<FALSE>>]
    /\ stops = 0 /\ slows = 0 /\ losses = 0 /\ drops = 0

-----------------------------------------------------------------------------
(* The taker                                                               *)

\* The taker says its list to x: when what it awaits of x is other than what it last said (a new version), or when x
\* has not answered the version it said. Whole each time. It does not tell a node that does not answer that it awaits
\* nothing of it more (that node's copy goes by itself)
Say(x) ==
    /\ \A m \in lists : m.to # x
    /\ answers[x] = <<>>     \* (the answer to what it said before has come, or its time has gone by)
    /\ LET new == said[x] # Names(x)
           ver == IF new THEN saidver[x] + 1 ELSE saidver[x]
       IN /\ new \/ (heardver[x] < saidver[x] /\ ~quiet[x])
          /\ ~(quiet[x] /\ ~Names(x))
          /\ said' = [said EXCEPT ![x] = Names(x)]
          /\ saidver' = [saidver EXCEPT ![x] = ver]
          /\ hist' = IF new THEN [hist EXCEPT ![x] = Append(hist[x], Names(x))] ELSE hist
          /\ lists' = IF up[x] THEN lists \cup {[to |-> x, ver |-> ver, names |-> Names(x), heard |-> heardgen[x]]}
                      ELSE lists
          /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, need, view, since, quiet, heardgen, heardver, search, copy, gen, finds, answers,
                   gave, wasted, lostgive, ownfault, wasblocked, counts>>

\* an answer's time goes by with none: x is taken as not answering (a node that is up: its answer was slow)
Unanswered(x) ==
    /\ waiting[x] /\ ~quiet[x]
    /\ up[x] => slows < SLOW
    /\ quiet' = [quiet EXCEPT ![x] = TRUE]
    /\ slows' = IF up[x] THEN slows + 1 ELSE slows
    /\ ownfault' = (ownfault \/ x = OWN)
    /\ UNCHANGED <<world, need, view, since, waiting, heardgen, list, search, copy, gen, flight,
                   gave, wasted, lostgive, wasblocked, hist, stops, losses, drops>>

\* the value has held the taker up for a period
Block ==
    /\ Lacks /\ ~blocked
    /\ blocked' = TRUE /\ wasblocked' = TRUE
    /\ UNCHANGED <<world, want, has, evidence, list, search, copy, gen, flight, gave, wasted, lostgive, ownfault,
                   hist, counts>>

\* The search, the core's: with no source, or held up for a period, the taker asks x for the value by name, the
\* next in turn; a candidate that does not answer is passed over while it has been fewer than SKIPS turns
Find(x) ==
    /\ Lacks /\ (Source = NONE \/ blocked)
    /\ \A f \in finds : f.to # x
    /\ answers[x] = <<>>
    /\ TurnNext(Nodes, last, x, quiet, skipped)
    /\ skipped' = TurnCounted(Nodes, last, x, skipped)
    /\ last' = x
    /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ finds' = IF up[x] THEN finds \cup {[to |-> x, heard |-> heardgen[x]]} ELSE finds
    /\ UNCHANGED <<world, need, view, since, quiet, heardgen, list, copy, gen, lists, answers, history, counts>>

\* an answer comes: what x says of the value, which version of the list it has, the value if it gives it
AnswerArrives(x) ==
    /\ answers[x] # <<>>
    /\ LET a == Head(answers[x])
       IN /\ view' = [view EXCEPT ![x] = a.rec]
          /\ heardgen' = [heardgen EXCEPT ![x] = IF a.gen > @ THEN a.gen ELSE @]
          /\ heardver' = [heardver EXCEPT ![x] = IF a.ver > @ THEN a.ver ELSE @]
          /\ has' = (has \/ (a.gives /\ want))
    /\ answers' = [answers EXCEPT ![x] = Tail(@)]
    /\ since' = [since EXCEPT ![x] = TRUE]
    /\ quiet' = [quiet EXCEPT ![x] = FALSE]
    /\ waiting' = [waiting EXCEPT ![x] = FALSE]
    /\ UNCHANGED <<world, want, blocked, said, saidver, search, copy, gen, lists, finds, history, counts>>

\* the taker wants the value no more: it came another way
Drop ==
    /\ drops < DROPS /\ Lacks
    /\ want' = FALSE
    /\ drops' = drops + 1
    /\ UNCHANGED <<world, has, blocked, evidence, list, search, copy, gen, flight, history, stops, slows, losses>>

-----------------------------------------------------------------------------
(* A node                                                                  *)

\* x gives the value: its answer carries it, and counts as one more of x's gives
Gives(x, ver) ==
    /\ gen' = [gen EXCEPT ![x] = @ + 1]
    /\ answers' = [answers EXCEPT ![x] = Append(@, [rec |-> "holds", ver |-> ver, gives |-> TRUE, gen |-> gen[x] + 1])]
    /\ gave' = gave \cup {x}
    /\ wasted' = IF Lacks THEN wasted ELSE wasted + 1

\* The taker's list comes to x. One no older than the copy x has takes its place, whole. x answers with what it says
\* of the value; and gives it if the list names it and x holds it and has not given it, or gave it and the taker,
\* having heard x since, awaits it still (what was given was lost)
ListArrives(m) ==
    /\ m \in lists
    /\ lists' = lists \ {m}
    /\ LET x == m.to
           newer == m.ver >= gver[x]
           names == IF newer THEN m.names ELSE glist[x]
           ver == IF newer THEN m.ver ELSE gver[x]
       IN /\ glist' = [glist EXCEPT ![x] = names]
          /\ gver' = [gver EXCEPT ![x] = ver]
          /\ IF newer /\ names /\ holds[x] /\ (gen[x] = 0 \/ m.heard >= gen[x])
             THEN Gives(x, ver)
             ELSE /\ answers' = [answers EXCEPT ![x] = Append(@, [rec |-> Rec(x), ver |-> ver, gives |-> FALSE, gen |-> gen[x]])]
                  /\ UNCHANGED <<gen, gave, wasted>>
    /\ UNCHANGED <<world, need, evidence, list, search, finds, lostgive, ownfault, wasblocked, hist, counts>>

\* a planned node makes the value: it holds it, and gives it if the taker's list, as x has it, names it
Make(x) ==
    /\ up[x] /\ makes[x] /\ ~holds[x]
    /\ holds' = [holds EXCEPT ![x] = TRUE]
    /\ IF glist[x] /\ gen[x] = 0
       THEN Gives(x, gver[x])
       ELSE UNCHANGED <<gen, answers, gave, wasted>>
    /\ UNCHANGED <<up, makes, need, evidence, list, search, copy, lists, finds, lostgive, ownfault, wasblocked,
                   hist, counts>>

\* An ask by name comes to x: it gives the value if it holds it, and has not given it or the taker, having heard x
\* since x gave, asks still (what was given was lost: else it is on its way, and the ask crossed it). Nothing is kept
\* of the ask
FindArrives(f) ==
    /\ f \in finds
    /\ finds' = finds \ {f}
    /\ LET x == f.to
       IN IF holds[x] /\ (gen[x] = 0 \/ f.heard >= gen[x])
          THEN Gives(x, gver[x])
          ELSE /\ answers' = [answers EXCEPT ![x] = Append(@, [rec |-> Rec(x), ver |-> gver[x], gives |-> FALSE, gen |-> gen[x]])]
               /\ UNCHANGED <<gen, gave, wasted>>
    /\ UNCHANGED <<world, need, evidence, list, search, copy, lists, lostgive, ownfault, wasblocked, hist, counts>>

-----------------------------------------------------------------------------
(* The world                                                               *)

Stop(x) ==
    /\ stops < F /\ up[x]
    /\ up' = [up EXCEPT ![x] = FALSE]
    /\ lists' = {m \in lists : m.to # x}
    /\ finds' = {f \in finds : f.to # x}
    /\ answers' = [answers EXCEPT ![x] = <<>>]
    /\ stops' = stops + 1
    /\ ownfault' = (ownfault \/ x = OWN)
    /\ UNCHANGED <<holds, makes, need, evidence, list, search, copy, gen, gave, wasted, lostgive, wasblocked, hist,
                   slows, losses, drops>>

ListLost(m) ==
    /\ m \in lists /\ losses < LOSSES
    /\ lists' = lists \ {m}
    /\ losses' = losses + 1
    /\ ownfault' = (ownfault \/ m.to = OWN)
    /\ UNCHANGED <<world, need, evidence, list, search, copy, gen, finds, answers, gave, wasted, lostgive,
                   wasblocked, hist, stops, slows, drops>>

AnswerLost(x) ==
    /\ answers[x] # <<>> /\ losses < LOSSES
    /\ answers' = [answers EXCEPT ![x] = Tail(@)]
    /\ losses' = losses + 1
    /\ lostgive' = IF Head(answers[x]).gives THEN [lostgive EXCEPT ![x] = @ + 1] ELSE lostgive
    /\ ownfault' = (ownfault \/ x = OWN)
    /\ UNCHANGED <<world, need, evidence, list, search, copy, gen, lists, finds, gave, wasted, wasblocked, hist,
                   stops, slows, drops>>

Next ==
    \/ \E x \in Nodes : Say(x) \/ Unanswered(x) \/ Find(x) \/ Make(x) \/ Stop(x) \/ AnswerArrives(x) \/ AnswerLost(x)
    \/ \E m \in lists : ListArrives(m) \/ ListLost(m)
    \/ \E f \in finds : FindArrives(f)
    \/ Block \/ Drop

Fairness ==
    /\ \A x \in Nodes : WF_vars(Say(x)) /\ WF_vars(Unanswered(x)) /\ WF_vars(Make(x)) /\ WF_vars(AnswerArrives(x))
    /\ \A x \in Nodes : WF_vars(\E m \in lists : m.to = x /\ ListArrives(m))
    /\ \A x \in Nodes : WF_vars(\E f \in finds : f.to = x /\ FindArrives(f))
    /\ WF_vars(\E x \in Nodes : Find(x))
    /\ WF_vars(Block)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

\* a value that an up node holds, or is to make, is taken (or wanted no more): whatever the plan came to
Taken == TakenOf(\E x \in Nodes : up[x] /\ (holds[x] \/ makes[x]), has \/ ~want)

\* While nothing befell the counterpart (it did not stop, no datagram between the two was lost, it was never taken as
\* not answering) and it is to make the value, and the value has not held the taker up for a period, no other node
\* gave it: the taker stayed on the plan, whatever it heard of the others
Matched == (makes[OWN] /\ ~ownfault /\ ~wasblocked) => gave \subseteq {OWN}

\* a node's copy of the taker's list is what the taker said in that version: nothing is added to it, nothing stays
\* of a version before
Copy == \A x \in Nodes : glist[x] = hist[x][gver[x] + 1]

\* a node gives the value once, and again only as often as what it gave was lost: saying the list again, or asking
\* by name while what was given is on its way, brings nothing twice
GivenOnce == \A x \in Nodes : gen[x] <= 1 + lostgive[x]

=============================================================================
