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

\* a snapshot is installed where the stage's steps are whole through its step, whether the node's own shard's partial
\* sums of the handoffs are or not
StageStepsWholeThrough(n, i) == OwnStageLoggedThrough(n) >= i

\* a snapshot is installed where the node's own shard's partial sums are whole through its step, whether the stage's
\* steps are or not
OwnPartialSumsWholeThrough(n, i) == HasHandoff(current_shard[n]) => PartialSumsThrough(n, current_shard[n]) >= i

\* a snapshot of any other step than its KV cache's is installed, of an earlier one too (InstallSnapshot, but for which
\* step)
InstallSnapshotOfAnyStep(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ ~MayDropRequest(n) /\ AsOneValue(MayInstallNow(n))
    /\ \E i \in SnapshotSteps :
        /\ i # kv_cache_step[n] /\ <<current_shard[n], i>> \in snapshots[n]
        /\ AsOneValue(LogWholeThrough(n, i)) /\ AsOneValue(HeaderWholeThrough(n, i))
        /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = i]
    /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
    /\ UNCHANGED <<place, weights_loaded, storage, snapshots, leaving, request_header, counts>>

\* a node that drops the request keeps its snapshots of it (DropRequest, but for the snapshots)
DropRequestKeepingSnapshots(n) ==
    /\ n \in RunningNodes /\ MayDropRequest(n)
    /\ \/ kv_cache_step[n] >= 0 \/ awaiting_sum[n] # "none" \/ (\E g \in Stages : log[n][g] # {})
       \/ handoff_partial_sums[n] # {}
       \/ (has_heard_end[n] /\ (header_tokens[n] # {} \/ request_stored[n]))
    /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
    /\ log' = [log EXCEPT ![n] = [g \in Stages |-> {}]]
    /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = {}]
    /\ header_tokens' = IF has_heard_end[n] THEN [header_tokens EXCEPT ![n] = {}] ELSE header_tokens
    /\ request_stored' = IF has_heard_end[n] THEN [request_stored EXCEPT ![n] = FALSE] ELSE request_stored
    /\ UNCHANGED <<place, weights_loaded, stored_weights, snapshots, leaving, has_heard_end, is_ended,
                   last_token_produced, counts>>

\* a snapshot is installed at the last stage whether the node's header has the tokens through its step or not
HeaderWithAnyTokens(n, i) == TRUE

\* (no broken rule: the model cannot tell) a snapshot is installed at any time, the step in hand let go
MayInstallAtAnyTime(n) == TRUE

\* (no rule: to tell two counterexamples apart) the first wipe comes only once every token is there
FirstWipeOnceDone == wipes = 0 /\ wipes' = 1 => IsOver

\* (no rule: that it comes about, apart/) no node's KV cache goes on by more than a step, as it does by a snapshot, on a
\* shard that is not its home
NoInstallAwayFromHome ==
    [][\A n \in Nodes : kv_cache_step'[n] > kv_cache_step[n] + 1 => current_shard[n] = HomeShard(n)]_vars

\* (no broken rule: what not waiting is for) a node leaves only once a node of its shard with a lower id has its log as
\* far as its own
ReadyOnceAnotherCaughtUp(n) == \E m \in RunningNodes : current_shard[m] = current_shard[n] /\ m < n
                                                  /\ OwnStageLoggedThrough(m) >= OwnStageLoggedThrough(n)

=============================================================================
