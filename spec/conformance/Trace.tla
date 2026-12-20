------------------------------ MODULE Trace ------------------------------
(* A run's trace of one request, checked against Integrated: each event, a transition of the code, must be a
   step Integrated allows from where the events before it left it, or leave Integrated's state as it is.
   TraceLog (written by trace.py) gives the events, Log, each a record [a: what, n, m: nodes, i: a step,
   p: a shard or a stage, c: a number, k: a kind], -1 where unused. TLC follows the trace; one that
   Integrated does not allow stops at the first event it cannot take: there is no step from that state, and
   TLC reports a deadlock in which l is that event. A trace taken to its end reaches Done, which repeats.

   The code is finer than Integrated in four ways, and the trace takes each the one way that keeps
   Integrated's rules:
   1. Reads are linearized at the taking. A node takes a value, a state or a checkpoint at one moment and
      uses it later; Integrated reads and uses in one step. A value taken is checked then (it is a value
      someone had, or a token collected) and kept as taken[n], which Integrated's "there" counts with what
      nodes that are up hold. A node's state, for catching up or a checkpoint, is checked when it is
      snapshot (snaps) and taken later.
   2. A step has several all-reduces and the head's, across stages. Integrated's Part(q, i) is shard q's
      share of step i: made with its first all-reduce of its stage's own (event MakePart). Its Output(g, i) is
      the last stage's token, and, to a node of stage g, every sum of step i's own all-reduces: taking any of
      them counts. A node makes its part even when it could finish at once (Integrated's MakePart then
      waits): a part made is harmless, and dropped once the node holds the sum. Before the last stage,
      Handed(g, i) is what the stage hands on besides its handoff; HandPart(q, i) is shard q's partial sum of
      the handoff, HandSum(g, i) their sum (a slice of either counts, as of an all-reduce of the stage's own).
   4. A node of a stage before the last hands on, and gives its part of the handoff, as soon as it made them,
      before the step's end (event Finish). Taking Handed(g, i) from a node that could finish step i (it
      holds the sums Finish needs) is checked as taken after that Finish; its part, as the other parts, is not
      checked when taken.
   3. Judgements are each observer's. Integrated's status follows those that act: the coordinator's of a
      node, a node's of the coordinator. The first that says a node is gone makes it gone (or hidden, if it
      is up), the first that hears a hidden node shows it.
   The prompt's chunks before the last give no token: the first event takes their tokens as collected. And
   the code keeps a chunk's values for a window of its own: the trace's InRetention, which stands for
   Integrated's, takes K for a step and ChunksKept for one of the first Chunks steps.                    *)
EXTENDS Integrated, Sequences, TraceLog

CONSTANTS Chunks,     \* the prompt's chunks: the first steps (0: none)
          ChunksKept  \* the window of a chunk's values

VARIABLES l,     \* the next event of the trace
          taken, \* taken[n]: the values node n took and keeps (Integrated's values are what it made)
          snaps  \* <<n, q, i, a>>: node n of shard q, in attempt a, snapshot its state after step i

tvars == <<vars, l, taken, snaps>>

TInRetention(lw, i) == i > lw - (IF i < Chunks THEN ChunksKept ELSE K)

\* A condition that only reads the state is written IF c THEN TRUE ELSE FALSE: TLC then evaluates it to a value,
\* where in an action it would try each disjunct and each witness of an existential as a way to the next state,
\* and reach the same state many times

TInit == Init /\ l = 1 /\ taken = [n \in Nodes |-> {}] /\ snaps = {}

Stay == UNCHANGED vars
NoTrace == UNCHANGED <<taken, snaps>>

\* the value of event e: a part of shard p (k = 0), what stage p hands on (k = 1: the token of the last stage), a
\* sum of stage p's own all-reduces (k = 2), shard p's part of its stage's handoff (k = 3), the handoff's sum of
\* stage p (k = 4)
V(e) == CASE e.k = 0 -> Part(e.p, e.i)
          [] e.k = 1 -> IF e.p = LAST THEN Output(LAST, e.i) ELSE Handed(e.p, e.i)
          [] e.k = 2 -> Output(e.p, e.i)
          [] e.k = 3 -> HandPart(e.p, e.i)
          [] e.k = 4 -> HandSum(e.p, e.i)

\* node n can have v: a node that is up holds it, or n took it
Avail(n, v) == HeldUp(W0, v) \/ v \in taken[n]

TInputThere(n, g, i) ==
    IF g = 0 THEN i = 0 \/ TokenCollected(W0, i - 1) \/ Avail(n, Output(LAST, i - 1))
    ELSE /\ Avail(n, Handed(g - 1, i))
         /\ P > 1 => Avail(n, HandSum(g - 1, i)) \/ \A q \in ShardsOf(g - 1) : Avail(n, HandPart(q, i))

TOutputThere(n, q, i) ==
    Avail(n, Output(StageOf(q), i)) \/ \A q2 \in ShardsOf(StageOf(q)) \ {q} : Avail(n, Part(q2, i))

\* what node n keeps of what it took, as it comes to the attempt (Integrated's ValuesFollowing)
TakenFollowing(n) == IF attempt[n] < current THEN {v \in taken[n] : IsToken(v)} ELSE taken[n]

Prompt(c) == l = 1 /\ collected' = c /\ UNCHANGED <<status, shard, cache, attempt, values, storage, completed, current, start, told, role, requestLocations,
                                             stops, restarts, wipes, misjudgements, misjudgedTakeOvers, since, moved>> /\ NoTrace

TMakePart(n, i) ==
    LET q == shard[n] IN
    /\ P > 1 /\ OnShard(n) /\ i \in Steps /\ cache[n] = i - 1
    /\ IF TInputThere(n, StageOf(q), i) THEN TRUE ELSE FALSE
    /\ IF Part(q, i) \in values[n] THEN Stay ELSE DropValues([W0 EXCEPT !.values[n] = @ \cup {Part(q, i)} \cup Took(q, i)]) /\ NoGhost
    /\ NoTrace

\* node n can finish step i: Integrated's Finish is enabled
TCanFinish(n, i) ==
    LET q == shard[n] IN
    /\ OnShard(n) /\ i \in Steps /\ cache[n] = i - 1
    /\ Part(q, i) \in values[n] \/ TInputThere(n, StageOf(q), i)
    /\ TOutputThere(n, q, i)

\* node n takes v from m (-1: the requester): m had it, or it is a token collected, or (what a stage before the last
\* hands on) m makes it at a step it can finish. Only what a stage hands on is checked: the other sums and parts are
\* made before Integrated's step that makes them
Take(n, e) ==
    LET v == V(e) IN
    /\ IsUp(W0, n)
    /\ IF e.k = 1 => \/ IsToken(v) /\ TokenCollected(W0, v[3])
                     \/ e.m >= 0 /\ v \in values[e.m] \cup taken[e.m]
                     \/ e.m >= 0 /\ e.p # LAST /\ StageOf(shard[e.m]) = e.p /\ TCanFinish(e.m, e.i)
       THEN TRUE ELSE FALSE
    /\ taken' = [taken EXCEPT ![n] = @ \cup {v}]
    /\ Stay /\ UNCHANGED snaps

\* a node finishes step i; once the request is answered, a node still computing finishes its step to no effect (every
\* value of the request is gone)
TFinish(n, i) ==
    LET q == shard[n] IN
    \/ /\ IF TCanFinish(n, i) THEN TRUE ELSE FALSE
       /\ DropValues([W0 EXCEPT !.cache[n] = i, !.values[n] = @ \cup Made(q, i) \cup (IF Part(q, i) \in values[n] THEN {} ELSE Took(q, i))])
       /\ NoGhost /\ NoTrace
    \/ Ended(W0) /\ Stay /\ NoTrace

\* the code drops what it took when it is used, and its own values by the window it was told, which is never
\* ahead of Integrated's: what a stage handed on is dropped only once Integrated dropped it
Drop(n, e) ==
    /\ e.k = 1 => V(e) \notin values[n]
    /\ taken' = [taken EXCEPT ![n] = IF e.k = 1 THEN @ \ {V(e)} ELSE @]
    /\ Stay /\ UNCHANGED snaps

\* a node follows attempt c: Integrated's Follow, or nothing if it follows it already (an assignment carried it)
TFollow(n, c) ==
    /\ c <= current
    /\ \/ Follow(n)
       \/ IsUp(W0, n) /\ attempt[n] = current /\ Stay
    /\ taken' = [taken EXCEPT ![n] = TakenFollowing(n)]
    /\ UNCHANGED snaps

\* Integrated's Follow takes the start at once if it can; the code then writes TakeStart
TTakeStart(n, i) ==
    /\ i = start
    /\ \/ TakeStart(n)
       \/ OnShard(n) /\ attempt[n] = current /\ cache[n] = start /\ Stay
    /\ NoTrace

\* k = 0: for a node of the same shard; k = 1: for a checkpoint
Snapshot(n, i, k) ==
    /\ OnShard(n) /\ cache[n] = i
    /\ k = 1 => i \in CP /\ i >= completed
    /\ snaps' = snaps \cup {<<n, shard[n], i, attempt[n]>>}
    /\ Stay /\ UNCHANGED taken

\* node n takes the state of node m after step i, snapshot in the attempt; m may have gone on since. A state one
\* step ahead is taken too (Integrated's CatchUp leaves that to Finish, which makes the same state)
TCatchUp(n, m, i) ==
    /\ <<m, shard[n], i, current>> \in snaps
    /\ OnShard(n) /\ m # n /\ attempt[n] = current
    /\ IF cache[n] = NONE \/ i > cache[n] THEN TRUE ELSE FALSE
    /\ DropValues([W0 EXCEPT !.cache[n] = i])
    /\ NoGhost /\ NoTrace

\* node n stores shard q's checkpoint after step i, snapshot by node m
TSave(n, m, q, i) ==
    /\ IF \E a \in 0 .. current : <<m, q, i, a>> \in snaps THEN TRUE ELSE FALSE
    /\ IsUp(W0, n)
    /\ IF <<q, i>> \in storage[n] THEN Stay ELSE DropValues([W0 EXCEPT !.storage[n] = @ \cup {<<q, i>>}]) /\ NoGhost
    /\ NoTrace

\* the coordinator collects the token of step c - 1, which a node had (it may have stopped since it gave it)
TCollectToken(c) ==
    /\ c = collected + 1 /\ collected < L
    /\ IF \E m \in Nodes : Output(LAST, collected) \in values[m] \cup taken[m] THEN TRUE ELSE FALSE
    /\ DropValues([W0 EXCEPT !.collected = collected + 1])
    /\ NoGhost /\ NoTrace

\* the observer that acts declares node n failed: Integrated's DeclareFailed if n has stopped, Misjudge if it is up
TDeclareFailed(n) ==
    /\ \/ status[n] = "stopped" /\ DeclareFailed(n) /\ taken' = [taken EXCEPT ![n] = {}]
       \/ status[n] = "up" /\ Misjudge(n) /\ UNCHANGED taken
       \/ status[n] \in {"failed", "misjudged"} /\ Stay /\ UNCHANGED taken
    /\ UNCHANGED snaps

\* the observer that acts hears node n again: Integrated's HeardAgain if n was misjudged
THeardAgain(n) ==
    /\ \/ status[n] = "misjudged" /\ HeardAgain(n)
       \/ status[n] # "misjudged" /\ Stay
    /\ UNCHANGED <<taken, snaps>>

Step(e) ==
    \/ e.a = "Prompt" /\ Prompt(e.c)
    \/ e.a = "MakePart" /\ TMakePart(e.n, e.i)
    \/ e.a = "Take" /\ Take(e.n, e)
    \/ e.a = "Finish" /\ TFinish(e.n, e.i)
    \/ e.a = "Drop" /\ Drop(e.n, e)
    \/ e.a = "Follow" /\ TFollow(e.n, e.c)
    \/ e.a = "TakeStart" /\ TTakeStart(e.n, e.i)
    \/ e.a = "Snapshot" /\ Snapshot(e.n, e.i, e.k)
    \/ e.a = "CatchUp" /\ TCatchUp(e.n, e.m, e.i)
    \/ e.a = "Save" /\ TSave(e.n, e.m, e.p, e.i)
    \/ e.a = "CollectToken" /\ (TCollectToken(e.c) \/ (e.c <= collected /\ Stay /\ NoTrace))
    \/ e.a = "Advance" /\ (Advance(e.c) \/ (e.c = completed /\ Stay)) /\ NoTrace
    \/ e.a = "Recompute" /\ Recompute /\ start' = e.c /\ NoTrace
    \/ e.a = "Assign" /\ Assign(e.n, e.p) /\ taken' = [taken EXCEPT ![e.n] = TakenFollowing(e.n)] /\ UNCHANGED snaps
    \/ e.a = "TakeOver" /\ (TakeOver(e.n) \/ EarlyTakeOver(e.n)) /\ NoTrace
    \/ e.a = "StepDown" /\ StepDown(e.n) /\ NoTrace
    \/ e.a = "PullRequest" /\ (PullRequest(e.n) \/ (e.n \in requestLocations /\ Stay)) /\ NoTrace
    \/ e.a = "Stop" /\ Stop(e.n) /\ NoTrace
    \/ e.a = "Restart" /\ Restart(e.n) /\ taken' = [taken EXCEPT ![e.n] = {}] /\ UNCHANGED snaps
    \/ e.a = "Wipe" /\ (Wipe(e.n) \/ (storage[e.n] = {} /\ Stay)) /\ NoTrace
    \/ e.a = "DeclareFailed" /\ TDeclareFailed(e.n)
    \/ e.a = "HeardAgain" /\ THeardAgain(e.n)

TNext == l <= Len(Log) /\ Step(Log[l]) /\ l' = l + 1

Done == l > Len(Log) /\ UNCHANGED tvars

TSpec == TInit /\ [][TNext \/ Done]_tvars
=============================================================================
