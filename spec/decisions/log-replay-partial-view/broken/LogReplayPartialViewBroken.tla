---------------------- MODULE LogReplayPartialViewBroken ----------------------
(*****************************************************************************)
(* The broken variants of LogReplayPartialView: each breaks one rule (or     *)
(* two, where the point is how two meet), and a configuration of this        *)
(* directory swaps it in ("Op <- Other") on a world.                         *)
(*****************************************************************************)
EXTENDS LogReplayPartialView

\* a node says of its log how far it ever came, a count its storage keeps: a restart that loses the last steps,
\* unwritten, does not lower it. It says more than it holds
ReportedThroughHighWater(n, g) == log_high_water[n][g]

\* a node does a step only if no node it may ask says it holds it; else it waits to take it ("of the stage if some
\* node of it has it; from the start only if none has")
MayComputeIfNoneSaysItHolds(n) == ~\E m \in RunningNodes : CanReach(n, m) /\ m \in Candidates(n, StageOf(n))
                                                      /\ SaysItHolds(m, StageOf(n), kv_cache_step[n] + 1)

\* a token the header tells was produced is taken, not produced again: a node of the last stage waits for a node that
\* holds it
MayComputeIfNotProduced(n) == ~(StageOf(n) = G - 1 /\ kv_cache_step[n] + 1 <= highest_token_produced)

\* a node fills its log only once it has replayed its own
MayBackfillOnceReplayed(n) == weights_loaded[n] /\ kv_cache_step[n] = OwnStageLoggedThrough(n)

\* an ask that brought nothing is taken to mean the node has the value no more: it is not asked for it again
GivenUpForGood(m, x) == given_up[m] \cup {x}

\* a log is the shard's: a node that leaves its shard drops its log of the stage, its parts with it; or the lane's:
\* a node that switches to a request before this one does
WithoutStageLog(n) ==
    <<[log[n] EXCEPT ![StageOf(n)] = {}], {x \in handoff_partial_sums[n] : x[1] \notin ShardsOfStage(StageOf(n))}>>
LogDroppedOnLeaving(n) == WithoutStageLog(n)
LogDroppedOnRequestSwitch(n) == WithoutStageLog(n)

\* the roster says nothing of the logs a node keeps away from its place
NeverListsLogElsewhere(m, n, g) == FALSE

\* a node leaves on the answer of any node of its shard, of a lower id or not
AnyOtherNode(m, n) == m # n

\* a node takes a shard as having a node if its roster has one there, running or not
SeemsServedRunningOrNot(n, q) == current_shard[n] = q \/ \E m \in Nodes \ {n} : roster[n][m][1] = q

\* a node that finds a step of its log it cannot read takes that step out of its log and runs on: its KV cache is past
\* the hole, and its record says its log is whole only up to the step before
RunsOnWithoutStep(n, g, t) ==
    /\ log' = [log EXCEPT ![n][g] = @ \ {t}]
    /\ UNCHANGED <<place, memory, handoff_partial_sums, stored_weights, request_stored, leaving, high_water, asking,
                   cut_off, misjudgements, cuts, losses, request_switches>>

=============================================================================
