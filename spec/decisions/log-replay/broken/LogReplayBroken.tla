--------------------------- MODULE LogReplayBroken ----------------------------
(*****************************************************************************)
(* The broken variants of LogReplay: each breaks one rule, and a             *)
(* configuration of this directory swaps it in ("Op <- Other") on a world.   *)
(* Each must be caught.                                                      *)
(*****************************************************************************)
EXTENDS LogReplay

\* the copy in memory of a step is dropped as the next step comes, before it was written: the step is in no log
LogWithoutStepBefore(n, g, t) == (log[n][g] \cup {t}) \ {t - 1}

\* a node keeps its partial sum of the last handoff it produced only
LastHandoffPartialSumsOnly(n, t) == IF StageOf(n) = G - 1 THEN handoff_partial_sums[n]
                                    ELSE {x \in handoff_partial_sums[n] : x[1] # current_shard[n]}
                                         \cup {<<current_shard[n], t>>}

\* a node leaves on the word of any node of its shard, of a lower id or not
AnyOtherNode(m, n) == m # n

\* a node drops the request once it is told the last token was produced, whether its own header has every token or not
MayDropRequestOnceLastTokenProduced(n) == last_token_produced \/ has_heard_end[n]

\* the end is told to one node alone, the one the requester spoke to
EndReachesOneNode(n) == is_ended /\ n = 0

\* with no room in its storage a node drops any log, of the stage it is on too
MayDropAnyLog(n, g) == TRUE

\* a node replays a step of its log with what another node that holds the step provides it
MayReplayOnlyWhatAnotherHolds(n) == \E m \in RunningNodes \ {n} : kv_cache_step[n] + 1 \in log[m][StageOf(n)]

\* (no broken rule: what not waiting is for) a node leaves only once a node of its shard with a lower id has its log as
\* far as its own
ReadyOnceAnotherCaughtUp(n) == \E m \in RunningNodes : current_shard[m] = current_shard[n] /\ m < n
                                                  /\ OwnStageLoggedThrough(m) >= OwnStageLoggedThrough(n)

=============================================================================
