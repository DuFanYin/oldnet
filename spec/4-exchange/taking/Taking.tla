------------------------------- MODULE Taking -------------------------------
(***************************************************************************)
(* How a node takes a value of another, by datagrams. The models of the    *)
(* decisions have none: there a step is enabled once an up node holds its  *)
(* input. This module checks what that takes for granted, for one value    *)
(* and one node that lacks it (the asker): a value an up node within reach *)
(* goes on holding is taken.                                               *)
(*                                                                         *)
(* The asker's rule is the protocol's core, with no optimization: of its   *)
(* candidates, a node that answers and said it holds the value is asked,   *)
(* and the one asked last as long as it is such a one (a value comes of    *)
(* one node); with none, the candidates are asked in turn, one that does   *)
(* not answer passed over a bounded number of turns. A node that answered  *)
(* that it lacks the value is asked again when the turn comes round to it, *)
(* and sooner: the answer is for now alone, and once the node says in a    *)
(* word of its own that it holds the value, it is asked at once, out of    *)
(* turn. One that said it holds the value and gave nothing is not: it is   *)
(* moved to the end of the turn whatever it says. A node answers one of    *)
(* three: it lacks the value; it holds it and so much is queued before it  *)
(* on its uplink; it holds it and is sending it. The asker holds to no     *)
(* node: one                                                               *)
(* that says it holds the value twice running, and between the two gave no *)
(* piece of it and said no less queued before it, is moved to the end of   *)
(* the turn, and the next is asked (a node may answer and say it holds the *)
(* value, and not give it: it never sends, or what it sends never gets     *)
(* through). And it moves on from no node that gives: one whose queue goes *)
(* down is stayed with. Asking again and moving on are two things, each    *)
(* with a time of its own. The asker asks again as often as it likes (an   *)
(* ask makes up for a datagram lost). Two answers are compared only if     *)
(* they were given far enough apart, and an answer too soon after the one  *)
(* it would be compared with says nothing. This stands on one premise of   *)
(* the device's, which no rule here makes: far enough apart is longer than *)
(* a datagram of the value's class takes on the node's uplink, so between  *)
(* two answers of a node that sends, its queue went down or a piece came.  *)
(* Its candidates are the nodes the layout names for the value and those   *)
(* the roster has hold the value off the layout (a node moved to another   *)
(* shard keeps what it made). The layout names the nodes of the shard that *)
(* makes the value and of the shards that use it: a node comes to hold a   *)
(* value by making it or by taking it for its own step. The value is of    *)
(* several pieces. An answer says whether the node holds the value, and    *)
(* carries a piece of it if so: whoever gives a piece, it is the value's,  *)
(* so pieces of several nodes make it up. A node answers by what it holds, *)
(* not by what its record says: a record may say less (what a node took of *)
(* another is not in it). A piece on its way comes to the asker whatever   *)
(* its node says after it: what that node says later takes the place of    *)
(* what it said, not of what it gave. The words that a node is sending and *)
(* the piece after them are two datagrams; here the two come together, or  *)
(* are lost together, and two answers are compared as the second is heard. *)
(* One lost without the other, and answers compared only when the asker is *)
(* to ask again, which is the rule, are ../reading's: where nothing is     *)
(* lost it makes no difference.                                            *)
(*                                                                         *)
(* What a node says of itself in the roster is the truth as it is said,    *)
(* and the latest stands (a datagram's stamp orders them), so its entry is *)
(* modelled as the node's state at some time before: no datagram is        *)
(* modelled for it (../roster/). Between the asker and a node the asks and *)
(* the answers are datagrams: a path may be cut (both ways: the asker      *)
(* takes a node as answering by the echo of its own datagrams), and on a   *)
(* path that is not cut a bounded number are lost.                         *)
(*                                                                         *)
(* An uplink sends by classes: what a step waits for first, what is asked  *)
(* for many at once (a shard's weights, the values a log is to be filled   *)
(* with) only when none of that waits, and within a class in the order     *)
(* asked. So of a value of a lower class, things of a higher class may     *)
(* come to be queued before it at any time, and what is queued before it   *)
(* may grow; of the highest class, nothing comes before it anew. What a    *)
(* node says is queued before the value is what is queued before it of its *)
(* own class, which only goes down; the asker moves on as above by that    *)
(* count. That stands on two premises: (a) the higher class is bounded, so *)
(* the lower one is sent in the end (a step's values are so many, and the  *)
(* uplink sends a step's in less than a step's time); and (b) of two       *)
(* answers compared, the node's uplink sent one thing of the value's class *)
(* in between (or it is the value's turn), the higher class sent first.    *)
(*                                                                         *)
(* The premise is the paths': a cut heals (Fairness). It is the one place  *)
(* that says datagrams between two nodes that are up get through in the    *)
(* end; a world where a path stays cut is not one the protocol is said to  *)
(* finish in.                                                              *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Search, Take

CONSTANTS
    HOME,     \* those of them the layout names for the value (the nodes of the shards that make it or use it): the
              \* asker's candidates from the start
    PIECES,   \* the value's pieces
    F,        \* at most F of them stop
    CUTS,     \* at most CUTS times the path between the asker and one of them is cut
    MIS,      \* at most MIS times one that is up is taken as absent
    TURNS,    \* at most TURNS times one comes to hold the value or lets it go
    LOSSES,   \* at most LOSSES datagrams are lost on a path that is not cut
    WH,       \* at most WH of them come to withhold the value: up, answering, holding it, and giving nothing
    Q,        \* at most so much is queued on a node's uplink before the asker's value, given to others first
    HIGH,     \* 0: the value is of the highest class, nothing comes before it anew. Else it is of a lower class, and at
              \* most HIGH things of a higher class are queued before it on a node's uplink: anew, at any time
    RENEW     \* how the higher class is bounded: FALSE, at most HIGH come in all; TRUE, at most HIGH between two things
              \* of the value's class a node sends (a step's are so many), for ever; a node that withholds the value
              \* sends what it has of the higher class, for ever too
\* (and Search's: N, the nodes that may hold the value, the asker not among them; SKIPS)

Nodes == 0 .. N - 1
NONE == -1

VARIABLES
    up,       \* up[x]: the node runs
    holds,    \* holds[x]: it holds the value
    withholds, \* withholds[x]: it says it holds the value and gives nothing of it, for good
    path,     \* path[x]: datagrams pass between the asker and x
    ahead,    \* ahead[x]: what of the value's class is queued on x's uplink before the asker's value; who asks later
              \* queues behind it
    sent,     \* sent[x]: x's uplink sent something of the value's class since the answer of x's the next is compared
              \* with, or nothing of its class was queued before it then
    hi,       \* hi[x]: what of a higher class is queued on x's uplink (all of it before the asker's value)
    since,    \* since[x]: how many of the higher class were queued on x's uplink since it last sent of the value's class
    hiOut,    \* hiOut[x]: x's uplink sent something of the higher class since that answer
    said,    \* said[x]: x's entry of the roster: it holds the value
    absent,   \* absent[x]: x is taken as absent
    told,     \* the nodes off the layout that hold the value, as the asker's roster has it
    view,     \* view[x]: what the asker heard x say last of the value: "none", "holds", "lacks"; "spoke": in a word of
              \* its own, that it holds it (not asked since)
    still,    \* still[x]: x said it holds the value in its last two answers, and between them gave no piece of it and
              \* said no less queued before it
    heard,    \* heard[x]: how much x said was queued before the value in its last answer, of the value's class (0:
              \* none, or not said)
    heardHi,  \* heardHi[x]: ... and of the higher class
    quiet,    \* quiet[x]: asked, x has not answered for long
    waiting,  \* waiting[x]: asked, and not answered since
    skipped,  \* skipped[x]: the turns x was passed over, running
    last,     \* the node the value was asked of last
    asks,     \* the nodes an ask is on its way to
    answers,  \* answers[x]: x's answer on its way: "none"; "holds": it is sending, a piece after it; "queued": it
              \* holds the value, so much queued before it; "lacks"; "stale": it says it is sending and nothing comes
    piece,    \* piece[x]: a piece of x's is on its way, with that answer or with one whose place it took
    carried,  \* carried[x]: how much that answer says is queued before the value, of the value's class
    carriedHi, \* carriedHi[x]: ... and of the higher class
    carriedOut, \* carriedOut[x]: whether it says x's uplink sent something of the higher class since the answer before
    apart,    \* apart[x]: that answer was given far enough from the one it is compared with
    got,      \* the pieces the asker has
    needless, \* a ghost: the asker once moved to the end of the turn a node that would give it the value
    stops, cuts, misjudged, turns, losses, withheld, arrived

world == <<up, holds, withholds, path, ahead, sent, hi, since, hiOut>>
roster == <<said, absent, told>>
counts == <<stops, cuts, misjudged, turns, losses, withheld, arrived>>
notes == <<heard, heardHi, piece, carried, carriedHi, carriedOut, apart, needless>>
vars == <<up, holds, withholds, path, ahead, sent, hi, since, hiOut, said, absent, told, view, still, heard, heardHi,
          quiet, waiting, skipped, last, asks, answers, piece, carried, carriedHi, carriedOut, apart, got, needless,
          stops, cuts, misjudged, turns, losses, withheld, arrived>>

\* the asker has the value
Has == got = PIECES
\* whom the asker may ask
Candidates == HOME \cup told
\* ... and those of them taken to give the value: one that answers and said it holds it, and gave a piece of it or
\* said less queued before it since the answer before
Givers == {x \in Candidates : view[x] = "holds" /\ ~quiet[x] /\ ~still[x]}
\* rule: the candidates a turn goes through: all of them, whatever they answered before
InTurn == Candidates
\* rule: whose word of its own, that it holds the value, the asker goes by at once: one that answered that it lacks it
\* ("lacks" is for now alone). Not one that said it holds it, which is asked on its answers, and one of which that gave
\* nothing (still) is passed by the turn whatever it says. (Whom the asker asks first of those that said nothing yet
\* orders the asks alone: ../pairing/)
HeedsWord(x) == view[x] = "lacks"
\* ... and those it asks so, before the turn: they said so, were not asked since, and answer (one asked that does not
\* answer is passed over as by the turn: it may have stopped since it spoke)
Spoke == {x \in Candidates : view[x] = "spoke" /\ ~quiet[x]}
\* rule: what a node answers, by what it holds: it lacks the value; it holds it, with so much queued before it; it holds
\* it and sends it
Answer(x) == IF ~holds[x] THEN "lacks" ELSE IF ahead[x] > 0 \/ hi[x] > 0 THEN "queued" ELSE "holds"
\* ... and what comes of it: a node that withholds the value says it is sending it and nothing comes (its queue does
\* not go down either)
Sent(x) == IF Answer(x) = "holds" /\ withholds[x] THEN "stale" ELSE Answer(x)
\* rule: x's answer, after one that said it holds the value, shows it goes on to give it: a piece comes, or it says
\* less queued before the value of the value's class (what is of a higher class is not counted: it may grow)
Onward(x) == piece[x] \/ (answers[x] = "queued" /\ carried[x] < heard[x])
\* a node that would give the asker the value, asked on: up, within reach, holding it and not withholding it
Gives(x) == up[x] /\ path[x] /\ holds[x] /\ ~withholds[x]
\* those the asker is to hear of: off the layout, and believed to hold the value
HeldOff == {x \in Nodes \ HOME : said[x] /\ ~absent[x]}

Init ==
    /\ up = [x \in Nodes |-> TRUE]
    /\ holds \in [Nodes -> BOOLEAN]
    /\ withholds = [x \in Nodes |-> FALSE]
    /\ path = [x \in Nodes |-> TRUE]
    /\ ahead \in {a \in [Nodes -> 0 .. Q] : \A x \in Nodes : ~holds[x] => a[x] = 0}
    /\ sent = [x \in Nodes |-> TRUE]
    /\ hi = [x \in Nodes |-> 0]
    /\ since = [x \in Nodes |-> 0]
    /\ hiOut = [x \in Nodes |-> FALSE]
    /\ said = holds                  \* (it comes to be old as the nodes turn and stop)
    /\ absent = [x \in Nodes |-> FALSE]
    /\ told = {}
    /\ view = [x \in Nodes |-> "none"]
    /\ still = [x \in Nodes |-> FALSE]
    /\ heard = [x \in Nodes |-> 0]
    /\ heardHi = [x \in Nodes |-> 0]
    /\ quiet = [x \in Nodes |-> FALSE]
    /\ waiting = [x \in Nodes |-> FALSE]
    /\ skipped = [x \in Nodes |-> 0]
    /\ last = NONE
    /\ asks = {}
    /\ answers = [x \in Nodes |-> "none"]
    /\ piece = [x \in Nodes |-> FALSE]
    /\ carried = [x \in Nodes |-> 0]
    /\ carriedHi = [x \in Nodes |-> 0]
    /\ carriedOut = [x \in Nodes |-> FALSE]
    /\ apart = [x \in Nodes |-> TRUE]
    /\ got = 0
    /\ needless = FALSE
    /\ stops = 0 /\ cuts = 0 /\ misjudged = 0 /\ turns = 0 /\ losses = 0 /\ withheld = 0 /\ arrived = 0

\* the asker asks x for the value: a giver, the one asked last while it is one; with no giver one that said in a word of
\* its own that it holds the value; with none the next in turn, a candidate that does not answer passed over while it
\* has been fewer than SKIPS turns. (An ask to a node that stopped, or over a cut path, is lost at once)
Ask(x) ==
    /\ x \in Candidates
    /\ IF Givers # {}
       THEN /\ x \in Givers /\ (last \in Givers => x = last)
            /\ skipped' = skipped
       ELSE IF Spoke # {}
       THEN /\ x \in Spoke
            /\ skipped' = skipped
       ELSE /\ x \in InTurn /\ TurnNext(InTurn, last, x, quiet, skipped)
            /\ skipped' = TurnCounted(InTurn, last, x, skipped)
    /\ last' = x
    /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ asks' = IF up[x] /\ path[x] THEN asks \cup {x} ELSE asks
    /\ UNCHANGED <<world, roster, view, still, quiet, answers, got, counts, notes>>

\* an answer's time goes by with none: x is taken as not answering (it may yet: the answer is slow)
Unanswered(x) ==
    /\ waiting[x] /\ ~quiet[x]
    /\ quiet' = [quiet EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, roster, view, still, waiting, skipped, last, asks, answers, got, counts, notes>>

\* the device's premise: two answers of a node's are far enough apart to be compared once the node's uplink sent
\* something of the value's class between them, what is of a higher class sent first, or nothing is queued before the
\* value any more (a node that withholds the value sends nothing of it, and time goes by all the same). It is the
\* asker's clock, taken at its soonest: later, no more is queued before the value.
\* (sent[x] with nothing of the value's class queued at the answer before says nothing of the higher class)
Apart(x) == (sent[x] /\ (hi[x] = 0 \/ carried[x] > 0)) \/ withholds[x]

\* the answer the next is compared with is this one: it was compared, or there is none before it to compare it with (x
\* said nothing to the asker yet, or that it lacks the value)
Stands(x) == Apart(x) \/ (view[x] # "holds" /\ answers[x] \in {"none", "lacks"})

\* the ask comes to x, however soon after the one before; x answers, saying how much is queued before the value, of its
\* class and of a higher one. A piece that goes with the answer is of the value's class. (Of two answers on their way
\* the later stands; it is as far from the one compared with as the one whose place it takes, and a piece that went with
\* that one comes all the same)
AskArrives(x) ==
    /\ x \in asks
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = Sent(x)]
    /\ piece' = [piece EXCEPT ![x] = @ \/ Sent(x) = "holds"]
    /\ carried' = [carried EXCEPT ![x] = ahead[x]]
    /\ carriedHi' = [carriedHi EXCEPT ![x] = hi[x]]
    /\ carriedOut' = [carriedOut EXCEPT ![x] = hiOut[x]]
    /\ apart' = [apart EXCEPT ![x] = Apart(x) \/ (answers[x] # "none" /\ apart[x])]
    /\ sent' = [sent EXCEPT ![x] = IF Stands(x) THEN ahead[x] = 0 ELSE sent[x]]
    /\ hiOut' = [hiOut EXCEPT ![x] = IF Stands(x) THEN FALSE ELSE hiOut[x]]
    /\ since' = IF Sent(x) = "holds" THEN [since EXCEPT ![x] = 0] ELSE since
    /\ UNCHANGED <<up, holds, withholds, path, ahead, hi, roster, view, still, heard, heardHi, quiet, waiting,
                   skipped, last, got, needless, counts>>

\* ... or is lost, one of the LOSSES
AskLost(x) ==
    /\ x \in asks /\ losses < LOSSES
    /\ asks' = asks \ {x}
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, roster, view, still, quiet, waiting, skipped, last, answers, got, stops, cuts, misjudged,
                   turns, withheld, arrived, notes>>

\* x's answer comes to the asker: what x said of the value, and the piece on its way if there is one. One that says it
\* holds the value, said so in the answer it is compared with too, and between the two gave nothing and said no less
\* queued before it of its class (Onward), is still: the asker moves it to the end of the turn. One given too soon after
\* the answer it would be compared with is not compared, and that answer stands
AnswerArrives(x) ==
    /\ answers[x] # "none"
    /\ LET a == answers[x]
           before == view[x] = "holds"
           soon == before /\ a \in {"queued", "stale"} /\ ~apart[x]
           idle == before /\ a \in {"queued", "stale"} /\ apart[x] /\ ~Onward(x)
       IN /\ view' = [view EXCEPT ![x] = IF a = "lacks" THEN "lacks" ELSE "holds"]
          /\ still' = [still EXCEPT ![x] = IF soon THEN still[x] ELSE idle]
          /\ heard' = [heard EXCEPT ![x] = IF soon THEN heard[x] ELSE IF a = "queued" THEN carried[x] ELSE 0]
          /\ heardHi' = [heardHi EXCEPT ![x] = IF soon THEN heardHi[x] ELSE IF a = "queued" THEN carriedHi[x] ELSE 0]
          /\ needless' = (needless \/ (idle /\ Gives(x)))
          /\ got' = IF piece[x] THEN got + 1 ELSE got
    /\ quiet' = [quiet EXCEPT ![x] = FALSE]
    /\ waiting' = [waiting EXCEPT ![x] = FALSE]
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece' = [piece EXCEPT ![x] = FALSE]
    /\ apart' = [apart EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, roster, skipped, last, asks, carried, carriedHi, carriedOut, counts>>

AnswerLost(x) ==
    /\ answers[x] # "none" /\ losses < LOSSES
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece' = [piece EXCEPT ![x] = FALSE]
    /\ apart' = [apart EXCEPT ![x] = TRUE]
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, roster, view, still, quiet, waiting, skipped, last, asks, got, stops, cuts, misjudged,
                   turns, withheld, arrived, heard, heardHi, carried, carriedHi, carriedOut, needless>>

\* x's entry is as x is now: what it holds, and that it is there
Says(x) ==
    /\ up[x] /\ (said[x] # holds[x] \/ absent[x])
    /\ said' = [said EXCEPT ![x] = holds[x]]
    /\ absent' = [absent EXCEPT ![x] = FALSE]
    /\ UNCHANGED <<world, told, view, still, quiet, waiting, skipped, last, asks, answers, got, counts, notes>>

\* x says in a word of its own (its record) that it holds the value, and the asker hears it. Nothing makes x say so: a
\* record may say less (what a node took of another is not in it), and the word may be lost
Speaks(x) ==
    /\ up[x] /\ path[x] /\ holds[x] /\ HeedsWord(x)
    /\ view' = [view EXCEPT ![x] = "spoke"]
    /\ UNCHANGED <<world, roster, still, quiet, waiting, skipped, last, asks, answers, got, counts, notes>>

\* one that stopped is taken as absent, once its timeout has run out
TakenAbsent(x) ==
    /\ ~up[x] /\ ~absent[x]
    /\ absent' = [absent EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, said, told, view, still, quiet, waiting, skipped, last, asks, answers, got, counts, notes>>

\* ... or one that is up, by mistake (its datagrams were late)
Misjudged(x) ==
    /\ misjudged < MIS /\ up[x] /\ ~absent[x]
    /\ absent' = [absent EXCEPT ![x] = TRUE]
    /\ misjudged' = misjudged + 1
    /\ UNCHANGED <<world, said, told, view, still, quiet, waiting, skipped, last, asks, answers, got, stops, cuts, turns,
                   losses, withheld, arrived, notes>>

\* the asker's roster comes to say who holds the value off the layout, as believed
Tell ==
    /\ told # HeldOff
    /\ told' = HeldOff
    /\ UNCHANGED <<world, said, absent, view, still, quiet, waiting, skipped, last, asks, answers, got, counts, notes>>

\* faults and the world. What is on its way to a node that stops, or over a path that is cut, is lost with it
Stop(x) ==
    /\ stops < F /\ up[x]
    /\ up' = [up EXCEPT ![x] = FALSE]
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece' = [piece EXCEPT ![x] = FALSE]
    /\ apart' = [apart EXCEPT ![x] = TRUE]
    /\ stops' = stops + 1
    /\ UNCHANGED <<holds, withholds, path, ahead, sent, hi, since, hiOut, roster, view, still, quiet, waiting,
                   skipped, last, got, cuts, misjudged, turns, losses, withheld, arrived, heard, heardHi, carried,
                   carriedHi, carriedOut, needless>>

Cut(x) ==
    /\ cuts < CUTS /\ path[x]
    /\ path' = [path EXCEPT ![x] = FALSE]
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece' = [piece EXCEPT ![x] = FALSE]
    /\ apart' = [apart EXCEPT ![x] = TRUE]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, holds, withholds, ahead, sent, hi, since, hiOut, roster, view, still, quiet, waiting,
                   skipped, last, got, stops, misjudged, turns, losses, withheld, arrived, heard, heardHi, carried,
                   carriedHi, carriedOut, needless>>

Heal(x) ==
    /\ ~path[x]
    /\ path' = [path EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<up, holds, withholds, ahead, sent, hi, since, hiOut, roster, view, still, quiet, waiting,
                   skipped, last, asks, answers, got, counts, notes>>

\* x's uplink sends something of the value's class queued before the asker's value, to another, once nothing of a
\* higher class is queued (a node that withholds the value sends nothing of its class). Nothing of the value's class
\* is queued anew before the value: who asks later queues behind it
Serve(x) ==
    /\ up[x] /\ ~withholds[x] /\ ahead[x] > 0 /\ hi[x] = 0
    /\ ahead' = [ahead EXCEPT ![x] = @ - 1]
    /\ sent' = [sent EXCEPT ![x] = TRUE]
    /\ since' = [since EXCEPT ![x] = 0]
    /\ UNCHANGED <<up, holds, withholds, path, hi, hiOut, roster, view, still, quiet, waiting, skipped, last, asks,
                   answers, got, counts, notes>>

\* x's uplink sends something of a higher class (a node that withholds the value sends this all the same)
ServeHigh(x) ==
    /\ up[x] /\ hi[x] > 0
    /\ hi' = [hi EXCEPT ![x] = @ - 1]
    /\ hiOut' = [hiOut EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<up, holds, withholds, path, ahead, sent, since, roster, view, still, quiet, waiting, skipped,
                   last, asks, answers, got, counts, notes>>

\* the premise that bounds the higher class: at most HIGH come in all, or (RENEW) between two things of the value's
\* class the node sends; a node that withholds the value, which sends nothing of its class, goes on sending the
\* higher class for ever
HighBound(x) == IF RENEW THEN withholds[x] \/ since[x] < HIGH ELSE arrived < HIGH

\* something of a higher class comes to be queued on x's uplink, before the asker's value (a value of the highest
\* class, HIGH = 0, has nothing come before it)
ArriveHigh(x) ==
    /\ up[x] /\ holds[x] /\ hi[x] < HIGH /\ HighBound(x)
    /\ hi' = [hi EXCEPT ![x] = @ + 1]
    /\ since' = [since EXCEPT ![x] = IF @ < HIGH THEN @ + 1 ELSE @]
    /\ arrived' = IF RENEW \/ arrived = HIGH THEN arrived ELSE arrived + 1
    /\ UNCHANGED <<up, holds, withholds, path, ahead, sent, hiOut, roster, view, still, quiet, waiting, skipped,
                   last, asks, answers, got, stops, cuts, misjudged, turns, losses, withheld, notes>>

\* x comes to hold the value (it makes it, or takes it), or lets it go (it is kept no more)
Turn(x) ==
    /\ turns < TURNS /\ up[x]
    /\ holds' = [holds EXCEPT ![x] = ~holds[x]]
    /\ turns' = turns + 1
    /\ UNCHANGED <<up, withholds, path, ahead, sent, hi, since, hiOut, roster, view, still, quiet, waiting, skipped,
                   last, asks, answers, got, stops, cuts, misjudged, losses, withheld, arrived, notes>>

\* x, up and holding the value, comes to withhold it for good: it goes on answering, and says it holds the value (its
\* record says so), and gives nothing of it: it never sends, or what it sends never gets through
Withhold(x) ==
    /\ withheld < WH /\ up[x] /\ holds[x] /\ ~withholds[x]
    /\ withholds' = [withholds EXCEPT ![x] = TRUE]
    /\ withheld' = withheld + 1
    /\ UNCHANGED <<up, holds, path, ahead, sent, hi, since, hiOut, roster, view, still, quiet, waiting, skipped,
                   last, asks, answers, got, stops, cuts, misjudged, turns, losses, arrived, notes>>

\* (until the asker has the value: what happens after is nothing of this module's)
Next ==
    /\ ~Has
    /\ \/ \E x \in Nodes : Ask(x) \/ Unanswered(x) \/ AskArrives(x) \/ AskLost(x) \/ AnswerArrives(x) \/ AnswerLost(x)
       \/ \E x \in Nodes : Says(x) \/ TakenAbsent(x) \/ Misjudged(x) \/ Speaks(x)
       \/ Tell
       \/ \E x \in Nodes : Stop(x) \/ Cut(x) \/ Heal(x) \/ Turn(x) \/ Withhold(x) \/ Serve(x)
       \/ \E x \in Nodes : ServeHigh(x) \/ ArriveHigh(x)

\* the protocol's own acts are taken when they can be; a datagram on its way arrives unless it is lost; a cut heals;
\* an uplink that has something queued sends it
Fairness ==
    /\ WF_vars(\E x \in Nodes : Ask(x))
    /\ \A x \in Nodes : WF_vars(Unanswered(x)) /\ WF_vars(AskArrives(x)) /\ WF_vars(AnswerArrives(x))
    /\ \A x \in Nodes : WF_vars(Says(x)) /\ WF_vars(TakenAbsent(x))
    /\ WF_vars(Tell)
    /\ \A x \in Nodes : WF_vars(Heal(x)) /\ WF_vars(Serve(x)) /\ WF_vars(ServeHigh(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ holds \in [Nodes -> BOOLEAN] /\ path \in [Nodes -> BOOLEAN]
    /\ withholds \in [Nodes -> BOOLEAN] /\ withheld \in 0 .. WH
    /\ said \in [Nodes -> BOOLEAN] /\ absent \in [Nodes -> BOOLEAN] /\ told \subseteq Nodes \ HOME
    /\ view \in [Nodes -> {"none", "holds", "lacks", "spoke"}] /\ still \in [Nodes -> BOOLEAN]
    /\ quiet \in [Nodes -> BOOLEAN] /\ waiting \in [Nodes -> BOOLEAN] /\ skipped \in [Nodes -> 0 .. SKIPS]
    /\ last \in Nodes \cup {NONE}
    /\ asks \subseteq {x \in Nodes : up[x] /\ path[x]}
    /\ answers \in [Nodes -> {"none", "holds", "queued", "lacks", "stale"}]
    /\ \A x \in Nodes : answers[x] # "none" => up[x] /\ path[x]
    /\ got \in 0 .. PIECES
    /\ ahead \in [Nodes -> 0 .. Q] /\ sent \in [Nodes -> BOOLEAN]
    /\ heard \in [Nodes -> 0 .. Q] /\ carried \in [Nodes -> 0 .. Q] /\ needless \in BOOLEAN
    /\ hi \in [Nodes -> 0 .. HIGH] /\ since \in [Nodes -> 0 .. HIGH] /\ hiOut \in [Nodes -> BOOLEAN]
    /\ heardHi \in [Nodes -> 0 .. HIGH] /\ carriedHi \in [Nodes -> 0 .. HIGH] /\ carriedOut \in [Nodes -> BOOLEAN]
    /\ arrived \in 0 .. HIGH
    /\ apart \in [Nodes -> BOOLEAN] /\ \A x \in Nodes : answers[x] = "none" => apart[x]
    /\ piece \in [Nodes -> BOOLEAN] /\ \A x \in Nodes : /\ answers[x] = "holds" => piece[x]
                                                       /\ piece[x] => answers[x] # "none" /\ apart[x]

\* a value an up node within reach goes on holding, and gives, is taken, whatever a node that withholds it says
Taken == TakenOf(\E x \in Nodes : Gives(x), Has)

\* the asker moves no node that would give it the value to the end of the turn: one whose queue goes down, or that
\* sends it, is asked on. Moving on from such a node is what the asks cost: the next candidates are asked, each queues
\* the ask too, and the value may come of several at once
NoNeedlessMove == ~needless

=============================================================================
