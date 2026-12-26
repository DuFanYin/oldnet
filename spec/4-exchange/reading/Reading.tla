------------------------------- MODULE Reading -------------------------------
(***************************************************************************)
(* How a node gives a value that is in its storage, and how the asker goes *)
(* by what it says meanwhile. Taking checks whom the asker asks and when   *)
(* it moves on, with the value in the givers' memory; this module checks   *)
(* what a read adds: it takes time, more than any number of asks and       *)
(* answers.                                                                *)
(*                                                                         *)
(*   - The value goes in pieces, each a datagram by itself, with no        *)
(*     words, and a datagram may be lost: the words and not the piece      *)
(*     after them, or the piece and not the words. The asker asks again as *)
(*     often as it likes, for the pieces it lacks alone, and a lost piece  *)
(*     is sent again right after the next words.                           *)
(*   - A node reads for others within a bound (here: one thing at a time). *)
(*     With no room it reads nothing, and says how much is before the      *)
(*     value. The ask is kept meanwhile, and what is read goes to whoever  *)
(*     has an ask kept, whether it asked again since or not.               *)
(*   - A node answers one of four: it lacks the value; it holds it, and so *)
(*     much is before it; it holds it, and what goes out next is still     *)
(*     being read; it is sending it.                                       *)
(*   - An answer that says "being read" is not compared, nor is another    *)
(*     compared with it: a read comes to an end by itself, and until then  *)
(*     the uplink has nothing of it to send. Of the other answers, two     *)
(*     that say the value is held, between which the node gave no piece    *)
(*     and said no less before the value, move the node to the end of the  *)
(*     turn. The asker compares them when it is to ask again, not as it    *)
(*     hears the second: what the first was followed by may be lost, and   *)
(*     is sent again after the second, and has come by then. So one        *)
(*     datagram lost moves no node that gives; two may. A piece the node   *)
(*     gave counts though another's came first, and what a node said       *)
(*     before the asker went elsewhere is not compared.                    *)
(*   - What was read is kept, once its last piece is sent, until the       *)
(*     asker's next ask would have come: a lost piece is asked for by then *)
(*     and is given from memory.                                           *)
(*                                                                         *)
(* A read that fails makes the node say it lacks the value. A node may     *)
(* withhold the value: it reads it and says it is sending it, and nothing  *)
(* gets through; to the asker that is one with a node that never sends.    *)
(* How long is nowhere here: that two answers compared are far enough      *)
(* apart for the uplink to have sent something is Taking's premise, taken  *)
(* as it is there.                                                         *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Search, Take

CONSTANTS
    PIECES,   \* the value's pieces
    WINDOW,   \* the pieces a node sends on one ask, at most: the first of those the asker lacks
    Q,        \* at most so many things others asked for wait for a node's room before the value
    LOSSES,   \* at most LOSSES datagrams are lost
    WH,       \* at most WH nodes come to withhold the value
    BREAKS    \* at most BREAKS reads fail
\* (and Search's: N, the nodes that hold the value in their storages from the start, the asker not among them; SKIPS,
\* of no use here: every node answers)

Nodes == 0 .. N - 1
NONE == -1
Pieces == 1 .. PIECES

VARIABLES
    holds,    \* holds[x]: the value is in x's storage
    withholds, \* withholds[x]: nothing x sends of the value gets through, for good
    before,   \* before[x]: the things others asked for that x reads before the value
    room,     \* room[x]: what x's room for reading for others has in it: "empty"; "other-reading", "other-ready":
              \* another's thing, being read or read and going out; "reading", "ready": the value
    place,    \* place[x]: x keeps the asker's ask until the value is read
    out,      \* out[x]: the pieces queued on x's uplink for the asker
    asks,     \* the nodes an ask is on its way to
    answers,  \* answers[x]: x's answer on its way (of two, the later stands)
    asked,    \* asked[x]: the asker asked x since x last sent the last of the pieces it was asked for
    last,     \* the node the value was asked of last
    view,     \* view[x]: what the asker heard x say last: "none", "holds", "lacks"
    base,     \* base[x]: how much was before the value in the answer x's next one is compared with (NONE: no answer)
    word,     \* word[x]: ... and in the one after it, heard and not compared yet (NONE: there is none)
    gave,     \* gave[x]: 0: x gave no piece since the answer of base; 1: it did; 2: since the one of word too
    mark,     \* a ghost: mark[x]: how many datagrams were lost by the time x gave the answer of base (where two may be)
    wordMark, \* a ghost: wordMark[x]: ... and that of word
    still,    \* still[x]: x gave nothing between two answers compared: the asker moved it to the end of the turn
    got,      \* the pieces the asker has
    needless, \* a ghost: the asker once moved to the end of the turn a node that would give it the value
    losses, withheld, breaks

world == <<holds, withholds>>
giver == <<before, room, place, out>>
notes == <<view, base, word, gave, mark, wordMark, still>>
counts == <<losses, withheld, breaks>>
vars == <<holds, withholds, before, room, place, out, asks, answers, asked, last, view, base, word, gave, mark,
          wordMark, still, got, needless, losses, withheld, breaks>>

Has == got = Pieces
Lacking == Pieces \ got
\* what a node sends on an ask
Window == {p \in Lacking : Cardinality({q \in Lacking : q < p}) < WINDOW}
Least(S) == CHOOSE p \in S : \A q \in S : p <= q
NoAnswer == [says |-> "none", n |-> 0, reading |-> FALSE, queue |-> FALSE, at |-> 0]
Gives(x) == holds[x] /\ ~withholds[x]

\* what is before the value at x: what waits, and another's thing in the room
Count(x) == before[x] + (IF room[x] \in {"other-reading", "other-ready"} THEN 1 ELSE 0)
\* rule: x says "being read" while what goes out next is not read yet, the value or what is before it
SaysReading(x) == room[x] \in {"empty", "other-reading", "reading"}
\* rule: two answers are compared when the asker is to ask again, not as it hears the second
AtNextAsk == TRUE
\* the premise that goes with it (as Taking's of its two answers): the next ask is late enough for what x sends right
\* after its words to have come, or it is lost
Late(x) == out[x] = {}
\* the asker, about to ask, is to compare what it heard of x last
Due(x) == word[x] # NONE /\ Late(x)
\* the datagrams lost so far, for the ghost (where at most one is, none needs telling apart)
Mark == IF LOSSES < 2 THEN 0 ELSE losses
\* with nothing given since the answer it is compared with, and no less than n before the value, x is moved to the end of
\* the turn
Idle(x, n) == gave[x] = 0 /\ n >= base[x]
\* a move is needless when x would give the value, and no two datagrams were lost since the answer of base: with two, x
\* may look like a node that withholds it
Needless(x, n) == Idle(x, n) /\ Gives(x) /\ Mark - mark[x] < 2
\* rule: what a node gave is any piece of the value, one that came of another node first too
Gave(p) == TRUE
\* rule: what is read is sent to the asker if its ask is kept, whether it asked again since or not
ReadFor(x) == TRUE
\* the asker's givers, as Taking has them: a node that said it holds the value and is not still. It stays with the one
\* asked last while that is one
GiversOf(moved) == {x \in Nodes : view[x] = "holds" /\ ~moved[x]}
StaysWith(x) == LET G == GiversOf(still) IN x \in G /\ (last \in G => x = last)
\* rule: what is read is kept, all its pieces sent, until the asker's next ask would have come: the asker asks a node
\* it stays with again in that time (that ask may be lost)
Over(x) == x \notin asks /\ answers[x].says = "none" /\ (asked[x] \/ ~StaysWith(x))
\* rule: two answers compared are of one stay: coming to another node than the one asked last, the asker compares
\* nothing with what that node said before (it may have let the value go since, and have others before it)
Anew(x) == last # x

Init ==
    /\ holds = [x \in Nodes |-> TRUE]
    /\ withholds = [x \in Nodes |-> FALSE]
    /\ before \in [Nodes -> 0 .. Q]
    /\ room = [x \in Nodes |-> "empty"]
    /\ place = [x \in Nodes |-> FALSE]
    /\ out = [x \in Nodes |-> {}]
    /\ asks = {}
    /\ answers = [x \in Nodes |-> NoAnswer]
    /\ asked = [x \in Nodes |-> FALSE]
    /\ last = NONE
    /\ view = [x \in Nodes |-> "none"]
    /\ base = [x \in Nodes |-> NONE] /\ word = [x \in Nodes |-> NONE]
    /\ gave = [x \in Nodes |-> 0]
    /\ mark = [x \in Nodes |-> 0] /\ wordMark = [x \in Nodes |-> 0]
    /\ still = [x \in Nodes |-> FALSE]
    /\ got = {}
    /\ needless = FALSE
    /\ losses = 0 /\ withheld = 0 /\ breaks = 0

\* the asker asks x, as Taking has it: one it stays with; with none, the next in turn. It is now that it compares what it
\* heard last with the answer before, and moves on: the next is asked at once, whatever comes late of the one it leaves.
\* (An answer compared is the one the next is compared with, and what came since it counts for that)
Ask(x) ==
    LET moved == [y \in Nodes |-> IF Due(y) THEN Idle(y, word[y]) ELSE still[y]]
        G == GiversOf(moved)
    IN /\ IF G # {}
          THEN x \in G /\ (last \in G => x = last)
          ELSE TurnNext(Nodes, last, x, [y \in Nodes |-> FALSE], [y \in Nodes |-> 0])
       /\ still' = moved
       /\ needless' = (needless \/ \E y \in Nodes : Due(y) /\ Needless(y, word[y]))
       /\ base' = [y \in Nodes |-> IF y = x /\ Anew(x) THEN NONE ELSE IF Due(y) THEN word[y] ELSE base[y]]
       /\ mark' = [y \in Nodes |-> IF y = x /\ Anew(x) THEN 0 ELSE IF Due(y) THEN wordMark[y] ELSE mark[y]]
       /\ word' = [y \in Nodes |-> IF Due(y) \/ (y = x /\ Anew(x)) THEN NONE ELSE word[y]]
       /\ wordMark' = [y \in Nodes |-> IF Due(y) \/ (y = x /\ Anew(x)) THEN 0 ELSE wordMark[y]]
       /\ gave' = [y \in Nodes |-> IF y = x /\ Anew(x) THEN 0
                                   ELSE IF Due(y) THEN IF gave[y] = 2 THEN 1 ELSE 0 ELSE gave[y]]
    /\ last' = x
    /\ asks' = asks \cup {x}
    /\ asked' = [asked EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, giver, answers, view, got, counts>>

\* the ask comes to x, for the pieces the asker lacks. What was read is in x's memory: x answers, and sends the pieces
\* right after. Else the ask is kept till the value is read
AskArrives(x) ==
    /\ x \in asks
    /\ asks' = asks \ {x}
    /\ IF ~holds[x]
       THEN /\ answers' = [answers EXCEPT ![x] = [NoAnswer EXCEPT !.says = "lacks"]]
            /\ UNCHANGED <<place, out, asked>>
       ELSE IF room[x] = "ready"
       THEN LET given == IF withholds[x] THEN {} ELSE Window
            IN /\ answers' = [answers EXCEPT ![x] = [says |-> "holds", n |-> 0, reading |-> SaysReading(x),
                                                     queue |-> out[x] # {}, at |-> Mark]]
               /\ out' = [out EXCEPT ![x] = given]
               /\ asked' = [asked EXCEPT ![x] = IF given = {} THEN FALSE ELSE asked[x]]
               /\ UNCHANGED place
       ELSE /\ answers' = [answers EXCEPT ![x] = [says |-> "holds", n |-> Count(x), reading |-> SaysReading(x),
                                                  queue |-> room[x] = "other-ready", at |-> Mark]]
            /\ place' = [place EXCEPT ![x] = TRUE]
            /\ UNCHANGED <<out, asked>>
    /\ UNCHANGED <<world, before, room, last, notes, got, needless, counts>>

AskLost(x) ==
    /\ x \in asks /\ losses < LOSSES
    /\ asks' = asks \ {x}
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, giver, answers, asked, last, notes, got, needless, withheld, breaks>>

\* x's answer comes to the asker. (soon: when x gave this answer the uplink still had something of what was before the
\* value to send, or pieces it was asked for before, and since the answer it would be compared with it sent none:
\* Taking's premise says that the asker does not compare the two yet. queue tells it, no word of the answer's)
AnswerArrives(x) ==
    LET a == answers[x]
        soon == base[x] # NONE /\ gave[x] = 0 /\ a.queue /\ a.n = base[x]
    IN /\ a.says # "none"
       /\ view' = [view EXCEPT ![x] = a.says]
       /\ IF a.says = "lacks"
          THEN /\ still' = [still EXCEPT ![x] = FALSE]
               /\ base' = [base EXCEPT ![x] = NONE] /\ mark' = [mark EXCEPT ![x] = 0]
               /\ word' = [word EXCEPT ![x] = NONE] /\ wordMark' = [wordMark EXCEPT ![x] = 0]
               /\ gave' = [gave EXCEPT ![x] = 0]
               /\ UNCHANGED needless
          ELSE IF a.reading \/ soon
          THEN UNCHANGED <<still, base, word, gave, mark, wordMark, needless>>
          ELSE IF base[x] = NONE
          THEN /\ still' = [still EXCEPT ![x] = FALSE]
               /\ base' = [base EXCEPT ![x] = a.n] /\ mark' = [mark EXCEPT ![x] = a.at]
               /\ UNCHANGED <<word, gave, wordMark, needless>>
          ELSE IF AtNextAsk
          THEN /\ word' = [word EXCEPT ![x] = a.n] /\ wordMark' = [wordMark EXCEPT ![x] = a.at]
               /\ gave' = [gave EXCEPT ![x] = IF @ = 2 THEN 1 ELSE @]
               /\ UNCHANGED <<still, base, mark, needless>>
          ELSE /\ still' = [still EXCEPT ![x] = Idle(x, a.n)]
               /\ base' = [base EXCEPT ![x] = a.n] /\ mark' = [mark EXCEPT ![x] = a.at]
               /\ gave' = [gave EXCEPT ![x] = 0]
               /\ needless' = (needless \/ Needless(x, a.n))
               /\ UNCHANGED <<word, wordMark>>
       /\ answers' = [answers EXCEPT ![x] = NoAnswer]
       /\ UNCHANGED <<world, giver, asks, asked, last, got, counts>>

AnswerLost(x) ==
    /\ answers[x].says # "none" /\ losses < LOSSES
    /\ answers' = [answers EXCEPT ![x] = NoAnswer]
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, giver, asks, asked, last, notes, got, needless, withheld, breaks>>

\* x's storage, a thing at a time: what is before the value first, then the value if the asker's ask is kept
Begin(x) ==
    /\ room[x] = "empty" /\ (before[x] > 0 \/ place[x])
    /\ room' = [room EXCEPT ![x] = IF before[x] > 0 THEN "other-reading" ELSE "reading"]
    /\ before' = [before EXCEPT ![x] = IF @ > 0 THEN @ - 1 ELSE 0]
    /\ UNCHANGED <<world, place, out, asks, answers, asked, last, notes, got, needless, counts>>

\* the read ends, after any time
Read(x) ==
    \/ /\ room[x] = "other-reading"
       /\ room' = [room EXCEPT ![x] = "other-ready"]
       /\ UNCHANGED <<world, before, place, out, asks, answers, asked, last, notes, got, needless, counts>>
    \/ /\ room[x] = "reading"
       /\ place' = [place EXCEPT ![x] = FALSE]
       /\ room' = [room EXCEPT ![x] = IF ReadFor(x) THEN "ready" ELSE "empty"]
       /\ out' = [out EXCEPT ![x] = IF ReadFor(x) /\ ~withholds[x] THEN Window ELSE {}]
       /\ asked' = [asked EXCEPT ![x] = FALSE]
       /\ UNCHANGED <<world, before, asks, answers, last, notes, got, needless, counts>>

\* ... or fails: the value is not in x's storage any more
ReadFails(x) ==
    /\ room[x] = "reading" /\ breaks < BREAKS
    /\ holds' = [holds EXCEPT ![x] = FALSE]
    /\ room' = [room EXCEPT ![x] = "empty"]
    /\ place' = [place EXCEPT ![x] = FALSE]
    /\ breaks' = breaks + 1
    /\ UNCHANGED <<withholds, before, out, asks, answers, asked, last, notes, got, needless, losses, withheld>>

\* another's thing has gone out: the room is empty again
OtherSent(x) ==
    /\ room[x] = "other-ready"
    /\ room' = [room EXCEPT ![x] = "empty"]
    /\ UNCHANGED <<world, before, place, out, asks, answers, asked, last, notes, got, needless, counts>>

\* a piece goes out, and comes to the asker or is lost
Send(x) ==
    /\ out[x] # {}
    /\ LET p == Least(out[x])
       IN /\ out' = [out EXCEPT ![x] = @ \ {p}]
          /\ asked' = [asked EXCEPT ![x] = IF out[x] = {p} THEN FALSE ELSE asked[x]]
          /\ \/ /\ got' = got \cup {p}
                /\ gave' = [gave EXCEPT ![x] = IF base[x] = NONE \/ ~Gave(p) THEN @
                                                ELSE IF word[x] = NONE THEN 1 ELSE 2]
                /\ UNCHANGED losses
             \/ /\ losses < LOSSES
                /\ losses' = losses + 1
                /\ UNCHANGED <<got, gave>>
    /\ UNCHANGED <<world, before, room, place, asks, answers, last, view, base, word, mark, wordMark,
                   still, needless, withheld, breaks>>

\* what was read of the value is let go
LetGo(x) ==
    /\ room[x] = "ready" /\ out[x] = {} /\ Over(x)
    /\ room' = [room EXCEPT ![x] = "empty"]
    /\ UNCHANGED <<world, before, place, out, asks, answers, asked, last, notes, got, needless, counts>>

\* another asks x for something in its storage: before the value, unless the asker's ask is kept already. (For ever:
\* others go on asking)
OtherAsks(x) ==
    /\ ~place[x] /\ before[x] < Q
    /\ before' = [before EXCEPT ![x] = @ + 1]
    /\ UNCHANGED <<world, room, place, out, asks, answers, asked, last, notes, got, needless, counts>>

\* x comes to withhold the value for good
Withhold(x) ==
    /\ withheld < WH /\ holds[x] /\ ~withholds[x]
    /\ withholds' = [withholds EXCEPT ![x] = TRUE]
    /\ out' = [out EXCEPT ![x] = {}]
    /\ withheld' = withheld + 1
    /\ UNCHANGED <<holds, before, room, place, asks, answers, asked, last, notes, got, needless, losses, breaks>>

\* what x does by itself, one thing after another
Works(x) == Begin(x) \/ Read(x) \/ OtherSent(x) \/ Send(x) \/ LetGo(x)

\* (until the asker has the value: what happens after is nothing of this module's)
Next ==
    /\ ~Has
    /\ \E x \in Nodes :
          \/ Ask(x) \/ AskArrives(x) \/ AskLost(x) \/ AnswerArrives(x) \/ AnswerLost(x)
          \/ Works(x) \/ ReadFails(x) \/ OtherAsks(x) \/ Withhold(x)

Fairness ==
    /\ WF_vars(\E x \in Nodes : Ask(x))
    /\ \A x \in Nodes : WF_vars(AskArrives(x)) /\ WF_vars(AnswerArrives(x)) /\ WF_vars(Works(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ holds \in [Nodes -> BOOLEAN] /\ withholds \in [Nodes -> BOOLEAN]
    /\ before \in [Nodes -> 0 .. Q] /\ place \in [Nodes -> BOOLEAN]
    /\ room \in [Nodes -> {"empty", "other-reading", "other-ready", "reading", "ready"}]
    /\ out \in [Nodes -> SUBSET Pieces] /\ \A x \in Nodes : out[x] # {} => room[x] = "ready"
    /\ asks \subseteq Nodes /\ asked \in [Nodes -> BOOLEAN] /\ last \in Nodes \cup {NONE}
    /\ answers \in [Nodes -> [says : {"none", "holds", "lacks"}, n : 0 .. Q + 1, reading : BOOLEAN,
                              queue : BOOLEAN, at : 0 .. LOSSES]]
    /\ view \in [Nodes -> {"none", "holds", "lacks"}] /\ base \in [Nodes -> NONE .. Q + 1]
    /\ word \in [Nodes -> NONE .. Q + 1] /\ \A x \in Nodes : word[x] # NONE => base[x] # NONE
    /\ gave \in [Nodes -> 0 .. 2] /\ \A x \in Nodes : gave[x] = 2 => word[x] # NONE
    /\ mark \in [Nodes -> 0 .. LOSSES] /\ wordMark \in [Nodes -> 0 .. LOSSES] /\ still \in [Nodes -> BOOLEAN]
    /\ got \subseteq Pieces /\ needless \in BOOLEAN
    /\ losses \in 0 .. LOSSES /\ withheld \in 0 .. WH /\ breaks \in 0 .. BREAKS

\* a value a node goes on holding in its storage, and gives, is taken, however long the reads
Taken == TakenOf(\E x \in Nodes : Gives(x), Has)

\* the asker moves no node that would give it the value to the end of the turn, but where two datagrams were lost since
\* the first of the two answers it compares
NoNeedlessMove == ~needless

=============================================================================
