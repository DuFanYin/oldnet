-------------------------- MODULE IntegratedBroken --------------------------
(***************************************************************************)
(* Integrated's broken variants: each breaks one rule, and a configuration *)
(* of this directory swaps it in ("Op <- Other") on a world. Each must be  *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Integrated

\* the coordinator counts a shard stalled while some of its nodes have not heard of the attempt
StalledCountingUnheard(w, q) ==
    LET W == {i \in Steps : MustMake(w, q, i)}
        i0 == CHOOSE i \in W : \A j \in W : i <= j
        Q == {n \in Nodes : Believed(w, n) /\ Serves(w, n, q)}
    IN /\ ~Ended(w)
       /\ W # {}
       /\ Q # {}
       /\ ~\E n \in Q : w.attempt[n] = w.current /\ NodeCanProgress(w, n, q, i0)

\* a new attempt starts from the completed checkpoint whether or not every shard's is in storage
RecomputeFromCompletedAlways ==
    /\ CoordinatorThere
    /\ \E q \in Shards : Stalled(W0, q)
    /\ DropValues([W0 EXCEPT !.current = current + 1, !.start = completed, !.told = completed])
    /\ since' = since + 1 /\ UNCHANGED moved

\* the low watermark does not start again with a new attempt
RecomputeKeepingTold ==
    /\ CoordinatorThere
    /\ \E q \in Shards : Stalled(W0, q)
    /\ DropValues([W0 EXCEPT !.current = current + 1, !.start = NewStart])
    /\ since' = since + 1 /\ UNCHANGED moved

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

\* a node assigned to another shard drops the values it holds but the tokens, also when it is in the
\* current attempt
AssignDroppingValues(n, p) ==
    LET q == shard[n]
        w2 == [W0 EXCEPT !.shard[n] = p, !.cache[n] = NONE, !.values[n] = {v \in @ : IsToken(v)}, !.attempt[n] = current]
    IN /\ OnShard(n) /\ p # q
       /\ ~\E m \in Nodes : Believed(W0, m) /\ Serves(W0, m, p)
       /\ CoordinatorThere /\ LeaveOK(n)
       /\ DropValues(w2)
       /\ moved' = (moved \/ Moves(q, w2))
       /\ UNCHANGED since

\* a coordinator never steps down
StepDownNever(c) == FALSE

\* storage keeps only the completed checkpoint and later ones, not the attempt's start
DropValuesNoStart(w) == LET lw == LowWatermark(w) IN
    /\ status' = w.status /\ shard' = w.shard /\ attempt' = w.attempt /\ collected' = w.collected /\ completed' = w.completed
    /\ current' = w.current /\ start' = w.start /\ requestLocations' = w.requestLocations
    /\ told' = lw
    /\ role' = IF Ended(w) THEN {} ELSE w.role
    /\ stops' = w.stops /\ restarts' = w.restarts /\ wipes' = w.wipes /\ misjudgements' = w.misjudgements /\ misjudgedTakeOvers' = w.misjudgedTakeOvers
    /\ values' = [n \in Nodes |-> IF IsUp(w, n) THEN {v \in w.values[n] : Retains(w, lw, n, v)} ELSE w.values[n]]
    /\ cache' = [n \in Nodes |-> IF IsUp(w, n) /\ Ended(w) THEN NONE ELSE w.cache[n]]
    /\ storage' = [n \in Nodes |-> IF ~IsUp(w, n) THEN w.storage[n]
                              ELSE IF Ended(w) THEN {}
                              ELSE {qc \in w.storage[n] : qc[2] >= w.completed}]

\* a part nobody holds is lost even while its shard's progress is before it, so the shard will make it
PartLostIgnoringWillMake(w, q, i) == ~HeldBelieved(w, Part(q, i))

\* a node drops a value once its own shard's progress is K steps past it, not once the lowest progress is
RetainsByOwnShard(w, lw, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.collected
       \/ /\ v[3] > ShardProgress(w, w.shard[n]) - K
          /\ v[1] = "part" => Output(StageOf(v[2]), v[3]) \notin w.values[n]
          /\ v[1] = "handpart" => HandSum(StageOf(v[2]), v[3]) \notin w.values[n]

\* a node keeps no part of what its stage hands on: its shard's part of the sum the next stage adds goes at once, as
\* if the node held that sum
RetainsNoHandPart(w, lw, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.collected
       \/ /\ InRetention(lw, v[3])
          /\ v[1] = "part" => Output(StageOf(v[2]), v[3]) \notin w.values[n]
          /\ v[1] # "handpart"

\* the only timeout never fires: a stopped node is never declared failed
FairSpecNoDeclareFailed == Spec /\ FairCoordinator /\ \A n \in Nodes : FairNode(n)

=============================================================================
