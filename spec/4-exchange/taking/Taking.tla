------------------------------- MODULE Taking -------------------------------
(***************************************************************************)
(* How a node takes a value of another, by datagrams. Integrated has no    *)
(* datagrams: there a step is enabled once an up node holds its input, and *)
(* the coordinator judges a value lost by what the believed nodes hold.    *)
(* This module checks the two things that takes for granted, for one value *)
(* and one node that lacks it (the asker):                                 *)
(*                                                                         *)
(*   - a value an up node within reach goes on holding is taken;           *)
(*   - while the coordinator believes the value held, the asker comes to   *)
(*     have it, or the coordinator comes to believe it held no more. So a  *)
(*     value is never both counted as held and out of the asker's reach    *)
(*     for good, which would leave its shard waiting and never recompute.  *)
(*                                                                         *)
(* The asker's rule is the protocol's core, with no optimization: of its   *)
(* candidates, a node that answers and said it holds the value is asked,   *)
(* and the one asked last as long as it is such a one (a value comes of    *)
(* one node); with none, the candidates are asked in turn, one that does   *)
(* not answer passed over a bounded number of turns. Its candidates are    *)
(* the nodes the layout names for the value and those the coordinator      *)
(* told it hold the value off the layout (a node moved to another shard    *)
(* keeps what it made). The layout names the nodes of the shard that makes *)
(* the value and of the shards that use it: a node comes to hold a value   *)
(* by making it or by taking it for its own step. The value is of several  *)
(* pieces. An answer says whether the node holds the value, and carries a  *)
(* piece of it if so: whoever gives a piece, it is the value's, so pieces  *)
(* of several nodes make it up. A node answers by what it holds, not by    *)
(* what its record says: a record may say less (what a node took of        *)
(* another is not in it).                                                  *)
(*                                                                         *)
(* What a node says to the coordinator is the truth as it is said, and the *)
(* coordinator keeps the latest (a datagram's stamp orders them), so its   *)
(* record of a node is modelled as the node's state at some time before:   *)
(* no datagram is modelled between them. Between the asker and a node the  *)
(* asks and the answers are datagrams: a path may be cut (both ways: the   *)
(* asker takes a node as answering by the echo of its own datagrams), and  *)
(* on a path that is not cut a bounded number are lost.                    *)
(*                                                                         *)
(* The premise is the paths': a cut heals (Fairness). It is the one place  *)
(* that says datagrams between two nodes that are up get through in the    *)
(* end; a world where a path stays cut is not one the protocol is said to  *)
(* finish in (broken/cut-for-good shows what fails there).                 *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Search, Take

CONSTANTS
    HOME,     \* those of them the layout names for the value (the nodes of the shards that make it or use it): the
              \* asker's candidates from the start
    PIECES,   \* the value's pieces
    F,        \* at most F of them stop
    CUTS,     \* at most CUTS times the path between the asker and one of them is cut
    MIS,      \* at most MIS times the coordinator takes one that is up as absent
    TURNS,    \* at most TURNS times one comes to hold the value or lets it go
    LOSSES    \* at most LOSSES datagrams are lost on a path that is not cut
\* (and Search's: N, the nodes that may hold the value, the asker and the coordinator not among them; SKIPS)

Nodes == 0 .. N - 1
NONE == -1

VARIABLES
    up,       \* up[x]: the node runs
    holds,    \* holds[x]: it holds the value
    path,     \* path[x]: datagrams pass between the asker and x
    said,     \* said[x]: what the coordinator heard x say last: it holds the value
    absent,   \* absent[x]: the coordinator takes x as absent
    told,     \* the nodes off the layout that the asker was told hold the value
    view,     \* view[x]: what the asker heard x say last of the value: "none", "holds", "lacks"
    quiet,    \* quiet[x]: asked, x has not answered for long
    waiting,  \* waiting[x]: asked, and not answered since
    skipped,  \* skipped[x]: the turns x was passed over, running
    last,     \* the node the value was asked of last
    asks,     \* the nodes an ask is on its way to
    answers,  \* answers[x]: x's answer on its way: "none"; "holds", a piece with it; "lacks"
              \* ("claims": it says it holds the value and gives nothing, a broken variant's alone)
    got,      \* the pieces the asker has
    stops, cuts, misjudged, turns, losses

world == <<up, holds, path>>
coordinator == <<said, absent, told>>
counts == <<stops, cuts, misjudged, turns, losses>>
vars == <<up, holds, path, said, absent, told, view, quiet, waiting, skipped, last, asks, answers, got,
          stops, cuts, misjudged, turns, losses>>

\* the asker has the value
Has == got = PIECES
\* whom the asker may ask
Candidates == HOME \cup told
\* ... and those of them taken to give the value: one that answers and said it holds it
Givers == {x \in Candidates : view[x] = "holds" /\ ~quiet[x]}
\* what a node answers
Answer(x) == IF holds[x] THEN "holds" ELSE "lacks"
\* the coordinator believes the value held
BelievedHeld == \E x \in Nodes : said[x] /\ ~absent[x]
\* those it would tell the asker of: off the layout, and believed to hold the value
HeldOff == {x \in Nodes \ HOME : said[x] /\ ~absent[x]}

Init ==
    /\ up = [x \in Nodes |-> TRUE]
    /\ holds \in [Nodes -> BOOLEAN]
    /\ path = [x \in Nodes |-> TRUE]
    /\ said = holds                     \* (it comes to be old as the nodes turn and stop)
    /\ absent = [x \in Nodes |-> FALSE]
    /\ told = {}
    /\ view = [x \in Nodes |-> "none"]
    /\ quiet = [x \in Nodes |-> FALSE]
    /\ waiting = [x \in Nodes |-> FALSE]
    /\ skipped = [x \in Nodes |-> 0]
    /\ last = NONE
    /\ asks = {}
    /\ answers = [x \in Nodes |-> "none"]
    /\ got = 0
    /\ stops = 0 /\ cuts = 0 /\ misjudged = 0 /\ turns = 0 /\ losses = 0

\* the asker asks x for the value: a giver, the one asked last while it is one; with no giver the next in turn, a
\* candidate that does not answer passed over while it has been fewer than SKIPS turns. (An ask to a node that
\* stopped, or over a cut path, is lost at once)
Ask(x) ==
    /\ x \in Candidates
    /\ IF Givers # {}
       THEN /\ x \in Givers /\ (last \in Givers => x = last)
            /\ skipped' = skipped
       ELSE /\ TurnNext(Candidates, last, x, quiet, skipped)
            /\ skipped' = TurnCounted(Candidates, last, x, skipped)
    /\ last' = x
    /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ asks' = IF up[x] /\ path[x] THEN asks \cup {x} ELSE asks
    /\ UNCHANGED <<world, coordinator, view, quiet, answers, got, counts>>

\* an answer's time goes by with none: x is taken as not answering (it may yet: the answer is slow)
Unanswered(x) ==
    /\ waiting[x] /\ ~quiet[x]
    /\ quiet' = [quiet EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, coordinator, view, waiting, skipped, last, asks, answers, got, counts>>

\* the ask comes to x, which answers
AskArrives(x) ==
    /\ x \in asks
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = Answer(x)]
    /\ UNCHANGED <<world, coordinator, view, quiet, waiting, skipped, last, got, counts>>

\* ... or is lost, one of the LOSSES
AskLost(x) ==
    /\ x \in asks /\ losses < LOSSES
    /\ asks' = asks \ {x}
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, coordinator, view, quiet, waiting, skipped, last, answers, got, stops, cuts, misjudged, turns>>

\* x's answer comes to the asker: what x said of the value, and a piece if it holds it
AnswerArrives(x) ==
    /\ answers[x] # "none"
    /\ view' = [view EXCEPT ![x] = IF answers[x] = "lacks" THEN "lacks" ELSE "holds"]
    /\ quiet' = [quiet EXCEPT ![x] = FALSE]
    /\ waiting' = [waiting EXCEPT ![x] = FALSE]
    /\ got' = IF answers[x] = "holds" THEN got + 1 ELSE got
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ UNCHANGED <<world, coordinator, skipped, last, asks, counts>>

AnswerLost(x) ==
    /\ answers[x] # "none" /\ losses < LOSSES
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, coordinator, view, quiet, waiting, skipped, last, asks, got, stops, cuts, misjudged, turns>>

\* the coordinator hears x: what it holds now, and that it is there
Says(x) ==
    /\ up[x] /\ (said[x] # holds[x] \/ absent[x])
    /\ said' = [said EXCEPT ![x] = holds[x]]
    /\ absent' = [absent EXCEPT ![x] = FALSE]
    /\ UNCHANGED <<world, told, view, quiet, waiting, skipped, last, asks, answers, got, counts>>

\* ... takes one that stopped as absent, once its timeout has run out
TakenAbsent(x) ==
    /\ ~up[x] /\ ~absent[x]
    /\ absent' = [absent EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, said, told, view, quiet, waiting, skipped, last, asks, answers, got, counts>>

\* ... or one that is up, by mistake (its datagrams were late)
Misjudged(x) ==
    /\ misjudged < MIS /\ up[x] /\ ~absent[x]
    /\ absent' = [absent EXCEPT ![x] = TRUE]
    /\ misjudged' = misjudged + 1
    /\ UNCHANGED <<world, said, told, view, quiet, waiting, skipped, last, asks, answers, got, stops, cuts, turns, losses>>

\* ... and tells the asker who holds the value off the layout, as it believes
Tell ==
    /\ told # HeldOff
    /\ told' = HeldOff
    /\ UNCHANGED <<world, said, absent, view, quiet, waiting, skipped, last, asks, answers, got, counts>>

\* faults and the world. What is on its way to a node that stops, or over a path that is cut, is lost with it
Stop(x) ==
    /\ stops < F /\ up[x]
    /\ up' = [up EXCEPT ![x] = FALSE]
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ stops' = stops + 1
    /\ UNCHANGED <<holds, path, coordinator, view, quiet, waiting, skipped, last, got, cuts, misjudged, turns, losses>>

Cut(x) ==
    /\ cuts < CUTS /\ path[x]
    /\ path' = [path EXCEPT ![x] = FALSE]
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, holds, coordinator, view, quiet, waiting, skipped, last, got, stops, misjudged, turns, losses>>

Heal(x) ==
    /\ ~path[x]
    /\ path' = [path EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<up, holds, coordinator, view, quiet, waiting, skipped, last, asks, answers, got, counts>>

\* x comes to hold the value (it makes it, or takes it), or lets it go (it is kept no more)
Turn(x) ==
    /\ turns < TURNS /\ up[x]
    /\ holds' = [holds EXCEPT ![x] = ~holds[x]]
    /\ turns' = turns + 1
    /\ UNCHANGED <<up, path, coordinator, view, quiet, waiting, skipped, last, asks, answers, got, stops, cuts, misjudged, losses>>

\* (until the asker has the value: what happens after is nothing of this module's)
Next ==
    /\ ~Has
    /\ \/ \E x \in Nodes : Ask(x) \/ Unanswered(x) \/ AskArrives(x) \/ AskLost(x) \/ AnswerArrives(x) \/ AnswerLost(x)
       \/ \E x \in Nodes : Says(x) \/ TakenAbsent(x) \/ Misjudged(x)
       \/ Tell
       \/ \E x \in Nodes : Stop(x) \/ Cut(x) \/ Heal(x) \/ Turn(x)

\* the protocol's own acts are taken when they can be; a datagram on its way arrives unless it is lost; a cut heals
Fairness ==
    /\ WF_vars(\E x \in Nodes : Ask(x))
    /\ \A x \in Nodes : WF_vars(Unanswered(x)) /\ WF_vars(AskArrives(x)) /\ WF_vars(AnswerArrives(x))
    /\ \A x \in Nodes : WF_vars(Says(x)) /\ WF_vars(TakenAbsent(x))
    /\ WF_vars(Tell)
    /\ \A x \in Nodes : WF_vars(Heal(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ holds \in [Nodes -> BOOLEAN] /\ path \in [Nodes -> BOOLEAN]
    /\ said \in [Nodes -> BOOLEAN] /\ absent \in [Nodes -> BOOLEAN] /\ told \subseteq Nodes \ HOME
    /\ view \in [Nodes -> {"none", "holds", "lacks"}]
    /\ quiet \in [Nodes -> BOOLEAN] /\ waiting \in [Nodes -> BOOLEAN] /\ skipped \in [Nodes -> 0 .. SKIPS]
    /\ last \in Nodes \cup {NONE}
    /\ asks \subseteq {x \in Nodes : up[x] /\ path[x]}
    /\ answers \in [Nodes -> {"none", "holds", "lacks", "claims"}]
    /\ \A x \in Nodes : answers[x] # "none" => up[x] /\ path[x]
    /\ got \in 0 .. PIECES

\* a value an up node within reach goes on holding is taken (Integrated: an up node holds a step's input, so the
\* step is enabled)
Taken == TakenOf(\E x \in Nodes : up[x] /\ holds[x] /\ path[x], Has)

\* while the coordinator believes the value held, the asker comes to have it or the coordinator to believe it held
\* no more (Integrated: a shard that waits for a value no believed node holds is stalled, and one that waits for a
\* value a believed node holds is not, so it must get it)
Known == BelievedHeld ~> (Has \/ ~BelievedHeld)

=============================================================================
