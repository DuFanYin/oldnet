-------------------------------- MODULE Slots --------------------------------
(***************************************************************************)
(* How many nodes have pieces on their way to one asker at once. A value   *)
(* fetched in bulk comes from a node window by window; the asker asks at   *)
(* most M nodes at a time, a slot each. A node it left (it moved on, or    *)
(* has the value) may still be sending what it was asked for: it keeps its *)
(* slot until its window is void. This module checks when that may be      *)
(* said: void too early, and more than M nodes send at once; never, and    *)
(* the slots leak and the value is not taken.                              *)
(*                                                                         *)
(* What a node was asked for is void, whichever comes first,               *)
(*   - VOID after the asker last asked it: STILL (as long as a node keeps  *)
(*     an ask that is not repeated) and two trips;                         *)
(*   - once every piece asked of it has come from it.                      *)
(* The first is what the bound and the freeing stand on; the second frees  *)
(* a slot sooner. The other side of the first: a node that has not been    *)
(* asked again for STILL sends nothing more of what it has queued.         *)
(*                                                                         *)
(* Time is in ticks, all clocks together, as in Hearsay. A datagram takes  *)
(* at most D ticks: no tick goes by while one is due. TRIP is the trip the *)
(* rules reckon with; the premise is D <= TRIP.                            *)
(*                                                                         *)
(* The asker. It lacks one value of PIECES pieces and asks for the first   *)
(* AHEAD it lacks: AHEAD is the window. It asks one node at a time, again  *)
(* and again, and leaves it when nothing came of it for STILL (Passes), or *)
(* at any time at all, at most MOVES times (Moves stands for the rules     *)
(* that compare two answers: Taking, Crowd). It then asks the next in      *)
(* turn; one with no slot only if a slot is free.                          *)
(*                                                                         *)
(* A node. The pieces asked for queue in the order they were asked for;    *)
(* one asked for again keeps its place, and one it sent less than a round  *)
(* trip ago is not queued again. One leaves a tick, unless the node sends  *)
(* something of others' first, at most Q times (slow). A node of MUTE      *)
(* holds the value and nothing it is asked comes to it. A node may stop,   *)
(* and starts again no sooner than DOWN ticks later: what it had queued    *)
(* and what it knew it sent are gone, its storage is not. A node may come  *)
(* to hold the value or lose it (Turn).                                    *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, Take

CONSTANTS
    N,         \* nodes 0 .. N - 1
    HOLD,      \* those that hold the value at first
    MUTE,      \* those that hold it and to which no ask comes
    PIECES,    \* the pieces of the value
    AHEAD,     \* a window: as many pieces are asked for at once
    M,         \* slots
    D,         \* a datagram takes at most D ticks
    TRIP,      \* ... as the rules reckon with
    STILL,     \* a node not asked again for so long drops what it queued; the asker leaves one that gave nothing so long
    Q,         \* a node sends others' things first at most so many times
    MOVES,     \* at most so many times the asker leaves a node for no reason seen here
    LOSSES,    \* datagrams lost
    TURNS,     \* times a node comes to hold the value or loses it
    RESTARTS,  \* times a node stops
    DOWN,      \* ticks a node that stopped is down at the least
    REORDER    \* TRUE: of two datagrams of one node the later may come first

ASSUME STILL >= 2 /\ AHEAD >= 1 /\ M >= 1

VARIABLES
    \* the nodes
    holds,     \* holds[x]
    down,      \* down[x]: 0, or 1 + the ticks since x stopped
    slow,      \* slow[x]: how many more times x sends others' things first
    queue,     \* queue[x]: the pieces queued for the asker, the next first
    kept,      \* kept[x]: ticks since the asker's last ask came, while something is queued
    sent,      \* sent[x][p]: ticks since x sent piece p, as x remembers it
    \* on their way
    ask,       \* ask[x]: the pieces the ask on its way to x is for ({}: none is)
    askAge,    \* askAge[x]: ticks it has been on its way
    nay,       \* nay[x]: ticks x's answer that it does not hold the value has been on its way
    fly,       \* fly[x][p]: ticks piece p of x has been on its way
    \* the asker
    have,      \* the pieces that came
    cur,       \* the node it asks now
    last,      \* the one it asked last: the turn goes on from it
    since,     \* since[x]: ticks since it last asked x; NONE: x has no slot
    quiet,     \* quiet[x]: ticks with nothing from x
    owed,      \* owed[x]: the pieces asked of x that have not come from x since
    news,      \* news[x]: x started again and the asker has not heard so (OnRestart alone)
    \* records
    due,       \* due[x]: of a node left, how many pieces it was asked for and had not given then
    over,      \* a node left gave more than that
    moves, losses, turns, restarts

nodes == <<holds, down, slow, queue, kept, sent>>
way == <<ask, askAge, nay, fly>>
asker == <<have, cur, last, since, quiet, owed>>
counts == <<moves, losses, turns, restarts>>
vars == <<nodes, way, asker, news, due, over, counts>>

NONE == -1
Nodes == 0 .. N - 1
Pieces == 1 .. PIECES
Least(a, b) == IF a < b THEN a ELSE b
Range(s) == {s[i] : i \in 1 .. Len(s)}
None == [p \in Pieces |-> NONE]

VOID == STILL + 2 * TRIP
MEMO == 2 * TRIP

\* the pieces the asker asks for now: the first AHEAD it lacks
Wants == {p \in Pieces \ have : Cardinality({r \in Pieces \ have : r < p}) < AHEAD}
Slot(x) == since[x] # NONE
\* a node with a slot that is not asked now: the asker left it, or has the value
Left(x) == Slot(x) /\ cur # x
Flying(x) == {p \in Pieces : fly[x][p] # NONE}
OnWay(x) == Range(queue[x]) \cup Flying(x)

-----------------------------------------------------------------------------
(* The rules. The broken variants put others in their place                *)

\* the slots are all taken: no node without one is asked
Full == Cardinality({x \in Nodes : Slot(x)}) >= M
\* x was last asked so long ago that nothing of it can be on its way
Lapsed(x) == since[x] >= VOID
\* piece p comes from x: with it, has every piece asked of x come from x
Came(x, p) == owed[x] = {p}
\* x's answer that it does not hold the value frees its slot: no (a piece it sent before may come after it)
NayFrees == FALSE
\* that x started again frees its slot: no (the last ask may come to it after it did)
OnRestart == FALSE
\* a node drops what it queued, k ticks after it was last asked
Drops(k) == k >= STILL
\* a node does not queue a piece again that it sent less than a round trip ago
OnItsWay(x, p) == sent[x][p] # NONE
\* whose quiet is counted, and what it is as the asker leaves
Counted(x) == cur = x
QuietLeft(k) == 0
QuietMost == STILL

-----------------------------------------------------------------------------
Init ==
    /\ holds = [x \in Nodes |-> x \in HOLD]
    /\ down = [x \in Nodes |-> 0]
    /\ slow = [x \in Nodes |-> Q]
    /\ queue = [x \in Nodes |-> <<>>] /\ kept = [x \in Nodes |-> NONE]
    /\ sent = [x \in Nodes |-> None]
    /\ ask = [x \in Nodes |-> {}] /\ askAge = [x \in Nodes |-> 0]
    /\ nay = [x \in Nodes |-> NONE] /\ fly = [x \in Nodes |-> None]
    /\ have = {} /\ cur = NONE /\ last = N - 1
    /\ since = [x \in Nodes |-> NONE] /\ quiet = [x \in Nodes |-> 0] /\ owed = [x \in Nodes |-> {}]
    /\ news = [x \in Nodes |-> FALSE]
    /\ due = [x \in Nodes |-> 0] /\ over = FALSE
    /\ moves = 0 /\ losses = 0 /\ turns = 0 /\ restarts = 0

-----------------------------------------------------------------------------
(* The asker                                                               *)

\* x is asked for what is wanted now: again, a tick after the last time at the soonest; or the next in turn, with a slot
\* of its own already or a free one. Not before the ask before it and its answer are off the way (the asker asks again
\* no sooner than after a round trip)
Ask(x) ==
    /\ have # Pieces /\ ask[x] = {} /\ nay[x] = NONE
    /\ \/ cur = x /\ since[x] >= 1
       \/ cur = NONE /\ x = (last + 1) % N /\ (Slot(x) \/ ~Full)
    /\ cur' = x /\ last' = x
    /\ since' = [since EXCEPT ![x] = 0]
    /\ quiet' = [quiet EXCEPT ![x] = IF cur = x THEN @ ELSE 0]
    /\ owed' = [owed EXCEPT ![x] = @ \cup Wants]
    /\ due' = [due EXCEPT ![x] = 0]
    /\ IF x \in MUTE THEN UNCHANGED <<ask, askAge>>
       ELSE ask' = [ask EXCEPT ![x] = Wants] /\ askAge' = [askAge EXCEPT ![x] = 0]
    /\ UNCHANGED <<nodes, nay, fly, have, news, over, counts>>

\* the asker leaves x
Leaves(x) ==
    /\ cur' = NONE
    /\ quiet' = [quiet EXCEPT ![x] = QuietLeft(@)]
    /\ due' = [due EXCEPT ![x] = Cardinality(owed[x])]
    /\ UNCHANGED <<nodes, way, have, last, since, owed, news, over, losses, turns, restarts>>
Passes(x) == cur = x /\ quiet[x] >= STILL /\ Leaves(x) /\ UNCHANGED moves
Moves(x) == cur = x /\ moves < MOVES /\ Leaves(x) /\ moves' = moves + 1

\* what x was asked for is void: its slot is free
Void(x) ==
    /\ Left(x) /\ Lapsed(x)
    /\ since' = [since EXCEPT ![x] = NONE] /\ quiet' = [quiet EXCEPT ![x] = 0] /\ owed' = [owed EXCEPT ![x] = {}]
    /\ UNCHANGED <<nodes, way, have, cur, last, news, due, over, counts>>

-----------------------------------------------------------------------------
(* What is on its way comes, or is lost                                    *)

RECURSIVE InOrder(_)
InOrder(X) == IF X = {} THEN <<>> ELSE LET p == CHOOSE p \in X : \A r \in X : p <= r IN <<p>> \o InOrder(X \ {p})

AskArrives(x) ==
    /\ ask[x] # {}
    /\ ask' = [ask EXCEPT ![x] = {}] /\ askAge' = [askAge EXCEPT ![x] = 0]
    /\ IF down[x] > 0 THEN UNCHANGED <<nay, queue, kept>>
       ELSE IF ~holds[x] THEN nay' = [nay EXCEPT ![x] = 0] /\ UNCHANGED <<queue, kept>>
       ELSE LET line == queue[x] \o InOrder({p \in ask[x] \ Range(queue[x]) : ~OnItsWay(x, p)}) IN
            /\ queue' = [queue EXCEPT ![x] = line]
            /\ kept' = [kept EXCEPT ![x] = IF line = <<>> THEN NONE ELSE 0]
            /\ UNCHANGED nay
    /\ UNCHANGED <<holds, down, slow, sent, fly, asker, news, due, over, counts>>

\* what x sent before comes before (a piece leaves as a tick ends, so one of the same age was sent before the answer)
NayArrives(x) ==
    /\ nay[x] # NONE
    /\ REORDER \/ \A p \in Flying(x) : fly[x][p] < nay[x]
    /\ nay' = [nay EXCEPT ![x] = NONE]
    /\ cur' = IF cur = x THEN NONE ELSE cur
    /\ due' = [due EXCEPT ![x] = IF cur = x THEN Cardinality(owed[x]) ELSE @]
    /\ IF NayFrees
       THEN /\ since' = [since EXCEPT ![x] = NONE] /\ quiet' = [quiet EXCEPT ![x] = 0]
            /\ owed' = [owed EXCEPT ![x] = {}]
       ELSE /\ quiet' = [quiet EXCEPT ![x] = IF cur = x THEN QuietLeft(@) ELSE @] /\ UNCHANGED <<since, owed>>
    /\ UNCHANGED <<nodes, ask, askAge, fly, have, last, news, over, counts>>

PieceArrives(x, p) ==
    /\ fly[x][p] # NONE
    /\ REORDER \/ (nay[x] <= fly[x][p] /\ \A r \in Flying(x) : fly[x][r] <= fly[x][p])
    /\ fly' = [fly EXCEPT ![x][p] = NONE]
    /\ have' = have \cup {p}
    /\ LET done == have' = Pieces
           frees == Slot(x) /\ (cur # x \/ done) /\ Came(x, p)
           left == [y \in Nodes |-> IF y = x THEN owed[y] \ {p} ELSE owed[y]]
       IN /\ cur' = IF done THEN NONE ELSE cur
          /\ since' = [since EXCEPT ![x] = IF frees THEN NONE ELSE @]
          /\ owed' = [left EXCEPT ![x] = IF frees THEN {} ELSE @]
          /\ quiet' = [quiet EXCEPT ![x] = 0]
          /\ over' = (over \/ (cur # x /\ due[x] = 0))
          /\ due' = [y \in Nodes |-> IF y = cur THEN IF done THEN Cardinality(left[y]) ELSE 0
                                     ELSE IF y = x /\ due[y] > 0 THEN due[y] - 1 ELSE due[y]]
    /\ UNCHANGED <<nodes, ask, askAge, nay, last, news, counts>>

Lose == losses < LOSSES /\ losses' = losses + 1 /\ UNCHANGED <<nodes, asker, news, due, over, moves, turns, restarts>>
AskLost(x) == ask[x] # {} /\ Lose /\ ask' = [ask EXCEPT ![x] = {}] /\ askAge' = [askAge EXCEPT ![x] = 0]
              /\ UNCHANGED <<nay, fly>>
NayLost(x) == nay[x] # NONE /\ Lose /\ nay' = [nay EXCEPT ![x] = NONE] /\ UNCHANGED <<ask, askAge, fly>>
PieceLost(x, p) == fly[x][p] # NONE /\ Lose /\ fly' = [fly EXCEPT ![x][p] = NONE] /\ UNCHANGED <<ask, askAge, nay>>

-----------------------------------------------------------------------------
(* The nodes and the world                                                 *)

\* x comes to hold the value, or its storage is emptied
Turn(x) ==
    /\ turns < TURNS /\ turns' = turns + 1 /\ x \notin MUTE
    /\ holds' = [holds EXCEPT ![x] = ~@]
    /\ queue' = [queue EXCEPT ![x] = <<>>] /\ kept' = [kept EXCEPT ![x] = NONE]
    /\ UNCHANGED <<down, slow, sent, way, asker, news, due, over, moves, losses, restarts>>

Stop(x) ==
    /\ restarts < RESTARTS /\ restarts' = restarts + 1 /\ x \notin MUTE /\ down[x] = 0
    /\ down' = [down EXCEPT ![x] = 1]
    /\ queue' = [queue EXCEPT ![x] = <<>>] /\ kept' = [kept EXCEPT ![x] = NONE] /\ sent' = [sent EXCEPT ![x] = None]
    /\ UNCHANGED <<holds, slow, way, asker, news, due, over, moves, losses, turns>>
Start(x) ==
    /\ down[x] > DOWN
    /\ down' = [down EXCEPT ![x] = 0] /\ news' = [news EXCEPT ![x] = OnRestart]
    /\ UNCHANGED <<holds, slow, queue, kept, sent, way, asker, due, over, counts>>
\* a word of x tells the asker that x started again
Learns(x) ==
    /\ news[x] /\ news' = [news EXCEPT ![x] = FALSE]
    /\ IF Left(x)
       THEN /\ since' = [since EXCEPT ![x] = NONE] /\ quiet' = [quiet EXCEPT ![x] = 0]
            /\ owed' = [owed EXCEPT ![x] = {}]
       ELSE UNCHANGED <<since, quiet, owed>>
    /\ UNCHANGED <<nodes, way, have, cur, last, due, over, counts>>

Older(a) == IF a = NONE THEN NONE ELSE a + 1

\* a tick goes by, once all that is due has come. The nodes of `others` send something of others' in it
Tick ==
    /\ \A x \in Nodes : /\ ask[x] # {} => askAge[x] < D
                        /\ nay[x] < D
                        /\ \A p \in Pieces : fly[x][p] < D
    /\ LET line == [x \in Nodes |-> IF kept[x] = NONE \/ Drops(kept[x] + 1) THEN <<>> ELSE queue[x]] IN
       \E others \in SUBSET {x \in Nodes : line[x] # <<>> /\ slow[x] > 0} :
       LET gives == [x \in Nodes |-> IF line[x] = <<>> \/ x \in others THEN NONE ELSE Head(line[x])]
           rest == [x \in Nodes |-> IF gives[x] = NONE THEN line[x] ELSE Tail(line[x])]
       IN
       /\ slow' = [x \in Nodes |-> IF x \in others THEN slow[x] - 1 ELSE slow[x]]
       /\ queue' = rest
       /\ kept' = [x \in Nodes |-> IF rest[x] = <<>> THEN NONE ELSE kept[x] + 1]
       /\ sent' = [x \in Nodes |-> [p \in Pieces |->
                      IF p = gives[x] THEN 0 ELSE IF sent[x][p] >= MEMO THEN NONE ELSE Older(sent[x][p])]]
       /\ fly' = [x \in Nodes |-> [p \in Pieces |-> IF p = gives[x] THEN 0 ELSE Older(fly[x][p])]]
    /\ down' = [x \in Nodes |-> IF down[x] = 0 THEN 0 ELSE Least(DOWN + 1, down[x] + 1)]
    /\ askAge' = [x \in Nodes |-> IF ask[x] = {} THEN 0 ELSE askAge[x] + 1]
    /\ nay' = [x \in Nodes |-> Older(nay[x])]
    /\ since' = [x \in Nodes |-> IF Slot(x) THEN Least(VOID, since[x] + 1) ELSE NONE]
    /\ quiet' = [x \in Nodes |-> IF Counted(x) THEN Least(QuietMost, quiet[x] + 1) ELSE quiet[x]]
    /\ UNCHANGED <<holds, ask, have, cur, last, owed, news, due, over, counts>>

-----------------------------------------------------------------------------
Arrives == \E x \in Nodes : AskArrives(x) \/ NayArrives(x) \/ \E p \in Pieces : PieceArrives(x, p)

Next ==
    \/ Tick \/ Arrives
    \/ \E x \in Nodes :
         \/ Ask(x) \/ Passes(x) \/ Moves(x) \/ Void(x)
         \/ AskLost(x) \/ NayLost(x) \/ \E p \in Pieces : PieceLost(x, p)
         \/ Turn(x) \/ Stop(x) \/ Start(x) \/ Learns(x)

\* finitely many datagrams come between two ticks, so one fairness for all of them does; so for asks, and for leaving
\* the one node asked
Fairness ==
    /\ WF_vars(Tick) /\ WF_vars(Arrives)
    /\ WF_vars(\E x \in Nodes : Ask(x)) /\ WF_vars(\E x \in Nodes : Passes(x))
    /\ WF_vars(\E x \in Nodes : Start(x))
    /\ \A x \in Nodes : WF_vars(Void(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

Ages(most) == NONE .. most

TypeOK ==
    /\ holds \in [Nodes -> BOOLEAN] /\ down \in [Nodes -> 0 .. DOWN + 1] /\ slow \in [Nodes -> 0 .. Q]
    /\ \A x \in Nodes : /\ Range(queue[x]) \subseteq Pieces /\ Len(queue[x]) = Cardinality(Range(queue[x]))
                        /\ (queue[x] = <<>>) = (kept[x] = NONE)
    /\ kept \in [Nodes -> Ages(STILL)] /\ sent \in [Nodes -> [Pieces -> Ages(MEMO)]]
    /\ ask \in [Nodes -> SUBSET Pieces] /\ askAge \in [Nodes -> 0 .. D] /\ nay \in [Nodes -> Ages(D)]
    /\ fly \in [Nodes -> [Pieces -> Ages(D)]]
    /\ have \subseteq Pieces /\ cur \in Nodes \cup {NONE} /\ last \in Nodes
    /\ since \in [Nodes -> Ages(VOID)] /\ quiet \in [Nodes -> 0 .. QuietMost] /\ owed \in [Nodes -> SUBSET Pieces]
    /\ cur # NONE => Slot(cur)

\* a value that a node goes on holding, up and within reach, is taken
Taken == TakenOf(\E x \in Nodes : holds[x] /\ x \notin MUTE /\ down[x] = 0, have = Pieces)
\* no slot is held for good by a node that is not asked
SlotsFreed == \A x \in Nodes : Left(x) ~> ~Left(x)
\* at most M nodes have pieces on their way: queued for the asker, or sent
OnWayBounded == Cardinality({x \in Nodes : OnWay(x) # {}}) <= M
\* ... for each of them has a slot
Covered == \A x \in Nodes : OnWay(x) # {} => Slot(x)
\* a node gives no more after the asker left it than it had been asked for and had not given: leaving costs that
OwedALeave == ~over
\* of what a node has on its way, at most a window is wanted still: the rest came of another meanwhile
WantedEach == \A x \in Nodes : Cardinality(OnWay(x) \ have) <= AHEAD
=============================================================================
