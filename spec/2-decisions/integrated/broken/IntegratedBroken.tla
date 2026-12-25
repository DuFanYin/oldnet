-------------------------- MODULE IntegratedBroken --------------------------
(***************************************************************************)
(* Integrated's broken variants: each breaks one rule, and a configuration *)
(* of this directory swaps it in ("Op <- Other") on a world. Each must be  *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Integrated

\* an answer older than the question is taken: j's answers stand while its attempt and shard stay, though it has
\* moved on since it asked (with Clamp <- ClampNone: how far the answerer was, as it answered)
QuestionOlder(w, j) == IF Key(w, j) = <<>> THEN <<>> ELSE <<w.attempt[j], w.shard[j]>>
SameQuestionOlder(w, j, k) == k # <<>> /\ k[1] = w.attempt[j] /\ k[2] = w.shard[j]
ClampNone(a, c) == a

\* an answer of an earlier attempt is taken as of j's
AnsAttemptAny(w, j, a) == w.attempt[j]

\* stuck is said before every believed node has answered: one with no answer is counted absent
AllAnsweredNever(w, n) == TRUE

\* a later life of the answerer heard does not void its answer
LaterLifeNever(w, j, x, l) == FALSE

\* a node of the last stage catches up past the tokens collected
CatchUpUnbounded(n, m) ==
    /\ OnShard(n) /\ OnShard(m) /\ m # n /\ shard[m] = shard[n]
    /\ attempt[n] = current /\ attempt[m] = current
    /\ cache[m] # NONE /\ (cache[n] = NONE \/ cache[m] > cache[n] + 1)
    /\ DropValues([W0 EXCEPT !.cache[n] = cache[m]])
    /\ NoGhost

\* a part nobody holds is lost even while its shard will make it
PartLostIgnoringWillMake(w, q, i, r) == ~HeldBelieved(w, Part(q, i, r))

\* a node before the step is counted as making it whatever it says: also one that says it is stuck
WillMakeThoughStuck(w, q, i) ==
    LET Q == {n \in Nodes : Believed(w, n) /\ Serves(w, n, q)}
    IN IF Q = {} THEN w.start < i ELSE \E n \in Q : WorksFrom(w, n) < i

\* a new attempt starts from the completed checkpoint whether or not every shard's is in storage
RecomputeFromCompletedAlways ==
    /\ RecomputeWanted
    /\ DropValues([W0 EXCEPT !.current = current + 1, !.start = completed, !.told = completed])
    /\ since' = since + 1 /\ UNCHANGED moved

\* the low watermark does not start again with a new attempt
RecomputeKeepingTold ==
    /\ RecomputeWanted /\ StorageAnswered
    /\ DropValues([W0 EXCEPT !.current = current + 1, !.start = NewStart])
    /\ since' = (IF StartGone THEN 0 ELSE since + 1) /\ UNCHANGED moved

\* a node that hears of a new attempt keeps its KV cache and goes on from it
FollowKeepingCache(n) ==
    /\ IsUp(W0, n) /\ attempt[n] < current
    /\ DropValues([W0 EXCEPT !.attempt[n] = current, !.values[n] = ValuesFollowing(W0, n),
                             !.cache[n] = IF cache[n] # NONE THEN cache[n]
                                       ELSE IF n \notin role /\ CacheAvailable(W0, shard[n], start) THEN start
                                       ELSE NONE])
    /\ NoGhost

\* a node leaves without checking (no guard)
LeaveUnchecked(n) == TRUE

\* a node assigned to another shard drops the values it holds but the tokens, also when it is in the current attempt
AssignDroppingValues(n, p) ==
    LET q == shard[n]
        w2 == [W0 EXCEPT !.shard[n] = p, !.cache[n] = NONE, !.values[n] = {v \in @ : IsToken(v)}, !.attempt[n] = current]
    IN /\ OnShard(n) /\ p # q
       /\ ~\E m \in Nodes : Believed(W0, m) /\ Serves(W0, m, p)
       /\ CoordinatorUp /\ LeaveOK(n)
       /\ DropValues(w2)
       /\ moved' = (moved \/ (Moves(q, w2) /\ ~LaterFault(n)))
       /\ UNCHANGED since

\* the steps toward what AssignDroppingValues breaks, some 30 of them, too many to come upon by chance: its configuration
\* allows only these (ACTION_CONSTRAINT), and a violation found among them is one of the whole world. Three stages, 4
\* nodes, nodes 0 and 3 on shard 0. Once every shard is at step 1, node 2 stops and is declared failed, then node 1
\* stops and starts again: a new attempt starts while shard 2 has no node. In it node 3 makes both steps, node 0
\* catches up with it, so it holds none of their values, and node 3 is assigned to shard 2; then node 1 follows, and
\* lacks what stage 0 handed on of step 0
AssignOnTheWay ==
    /\ stops = 0 /\ told < 1 => stops' = 0
    /\ status'[0] = "up" /\ status'[3] = "up" /\ (status[2] # "up" => status'[2] # "up")
    /\ (status'[1] # "up" => status[2] = "failed")
    /\ collected' <= 1 /\ (stops > 0 => collected' = collected)
    /\ (hl' # hl => ans' # ans \/ sans' # sans)
    /\ \A j \in {0, 2} : ans'[j] = ans[j] /\ cans'[j] = cans[j]
    /\ current = 0 => ans' = ans /\ cans' = cans /\ shard' = shard
    /\ current = 1 =>
        /\ (attempt'[0] = 1 => cache'[3] = 1 \/ shard'[3] = 2) /\ cache'[0] # 0
        /\ (shard' # shard \/ ans'[3] # ans[3] => cache[0] = 1) /\ cans'[3] = cans[3]
        /\ (attempt'[1] = 1 \/ ans'[1] # ans[1] \/ cans'[1] # cans[1] => shard'[3] = 2)

\* a coordinator never steps down
StepDownNever(c) == FALSE

\* only a node that keeps up behind a lower one can be spared: not one left behind, past the retention
SpareOnlyKeptUp(n) == \E m \in Nodes : m < n /\ Believed(W0, m) /\ Serves(W0, m, shard[n]) /\ attempt[m] = attempt[n] /\ cache[m] >= cache[n] - 1

\* a node goes on while its next step's input is kept, whatever became of the other shards' parts the step waits for
GoesOnByInput(w, n) ==
    \A v \in Input(StageOf(w.shard[n]), WorksFrom(w, n) + 1) : IsToken(v) \/ InRetention(LowWatermark(w), v[3])

\* storage keeps only the completed checkpoint and later ones, not the attempt's start
DropValuesNoStart(w) == LET lw == LowWatermark(w) IN
    /\ status' = w.status /\ shard' = w.shard /\ attempt' = w.attempt /\ collected' = w.collected /\ completed' = w.completed
    /\ current' = w.current /\ start' = w.start /\ requestLocations' = w.requestLocations
    /\ told' = lw
    /\ role' = w.role
    /\ stops' = w.stops /\ restarts' = w.restarts /\ wipes' = w.wipes /\ misjudgements' = w.misjudgements /\ misjudgedTakeOvers' = w.misjudgedTakeOvers
    /\ values' = [n \in Nodes |-> IF IsUp(w, n) THEN {v \in w.values[n] : Retains(w, lw, n, v)} ELSE w.values[n]]
    /\ cache' = [n \in Nodes |-> IF IsUp(w, n) /\ Ended(w) THEN NONE ELSE w.cache[n]]
    /\ storage' = [n \in Nodes |-> IF ~IsUp(w, n) THEN w.storage[n]
                              ELSE IF Ended(w) THEN {}
                              ELSE {qc \in w.storage[n] : qc[2] >= w.completed}]
    /\ life' = w.life /\ hl' = w.hl
    /\ ans' = [j \in Nodes |-> [x \in Nodes |->
                IF Question(w, j) # Question(W0, j) \/ ~Believed(w, x) \/ LaterLife(w, j, x, w.ans[j][x].life)
                THEN NOANS ELSE w.ans[j][x]]]
    /\ cans' = [j \in Nodes |-> IF Question(w, j) # Question(W0, j) THEN NOCANS ELSE w.cans[j]]
    /\ sans' = [x \in Nodes |-> IF w.current # current \/ ~Believed(w, x) \/ LaterLife(w, REQ, x, w.sans[x].life)
                               THEN NOSANS ELSE w.sans[x]]

\* a node drops a value once its own shard's progress is K steps past it, not once the lowest progress is
RetainsByOwnShard(w, lw, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.collected
       \/ /\ v[3] > ShardProgress(w, w.shard[n]) - K
          /\ v[1] = "part" => Sum(StageOf(v[2]), v[3], v[4]) \notin w.values[n]

\* a node keeps no part of the handoff: its shard's part of the sum the next stage adds goes at once, as if the node
\* held that sum
RetainsNoHandoffPart(w, lw, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.collected
       \/ /\ InRetention(lw, v[3])
          /\ v[1] = "part" => v[4] = 0 /\ Sum(StageOf(v[2]), v[3], 0) \notin w.values[n]

\* the only timeout never fires: a stopped node is never declared failed
FairSpecNoDeclareFailed == SpecOne /\ FairCoordinator /\ FairAsking /\ \A n \in Nodes : FairNode(n)

=============================================================================
