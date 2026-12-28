------------------------------- MODULE StageLog -------------------------------
(*****************************************************************************)
(* What LogReplay and LogReplayPartialView have in common: stages of shards, *)
(* the nodes on them and what each keeps of a request, its log by stage. The *)
(* two differ in how a value comes from one node to another.                 *)
(*                                                                           *)
(* A step t of stage g is computed by the nodes of the stage together; an    *)
(* entry of the log is a step whole, its input and the sum of its            *)
(* all-reduce. The handoff's partial sums are the shard's own, and are kept  *)
(* apart (handoff_partial_sums).                                             *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Numbers

CONSTANTS G, P, N, StepCount  \* stages, shards a stage, nodes, steps
ASSUME /\ {G, P, N} \subseteq Nat \ {0} /\ StepCount \in Nat
       /\ N >= G * P  \* every shard is the home of a node

VARIABLES node_state,  \* "running"; "off": down, may come back; "gone"
    current_shard,         \* the shard it is on
    kv_cache_step,         \* its KV cache: the step it has done (-1: the empty one)
    log,                   \* its log, by stage: the steps it holds whole
    handoff_partial_sums,  \* the partial sums of handoffs in its storage: <<shard, step>>
    stored_weights, request_stored,  \* the weights in its storage; the request itself is in its storage
    no_fault_since_word    \* a ghost: no fault since it had the first of the words it may leave its shard on, nor since
                           \* any word the ones it heard went on had (when it heard them)

\* the variables by what they are of: where a node is; what its storage holds
place == <<node_state, current_shard>>
storage == <<log, handoff_partial_sums, stored_weights, request_stored>>

AsOneValue(x) == x = TRUE      \* a condition taken as one value: TLC would make a successor for each witness of its \E
S == G * P
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Stages == 0 .. G - 1
Steps == 0 .. StepCount - 1
HomeShard(n) == n % S
ShardsOfStage(g) == {q \in Shards : q \div P = g}
RunningNodes == {n \in Nodes : node_state[n] = "running"}
RemainingNodes == {n \in Nodes : node_state[n] # "gone"}
StageOf(n) == current_shard[n] \div P
RunningNodesOfStage(g) == {n \in RunningNodes : StageOf(n) = g}
\* how far the log is whole from the start (-1: not at all)
LoggedThrough(n, g) == LET reached == {t \in -1 .. StepCount - 1 : \A u \in 0 .. t : u \in log[n][g]}
                       IN CHOOSE t \in reached : \A u \in reached : u <= t
OwnStageLoggedThrough(n) == LoggedThrough(n, StageOf(n))

\* rule: a value that comes to hand goes into the log, and the copy in memory stays until it is written; so what a
\* node made of a step is in its log for good (till the request is done)
LogWithStep(n, g, t) == log[n][g] \cup {t}
\* rule: a node keeps its partial sum of every handoff it produced, not of the last one only. The last stage has no
\* handoff
HandoffPartialSumsWithStep(n, t) ==
    IF StageOf(n) = G - 1 THEN handoff_partial_sums[n] ELSE handoff_partial_sums[n] \cup {<<current_shard[n], t>>}
\* rule: a node fills its log at any time: not waiting for an input, nor for its own replay
MayBackfillLog(n) == TRUE
\* rule: a node leaves on the word of a node of its shard with a lower id; the lowest one never leaves
HasLowerId(m, n) == m < n

\* the nodes of X are as many as there are shards, and each shard's weights and the request are in the storage of one
\* of them
AllStoredBy(X) == AsOneValue((\A q \in Shards : \E m \in X : q \in stored_weights[m]) /\ \E m \in X : request_stored[m])
CouldServe(X) == AsOneValue(Cardinality(X) >= S /\ (\A q \in Shards : \E n \in X : q \in stored_weights[n])
                            /\ \E n \in X : request_stored[n])
Feasible == CouldServe(RunningNodes)

\* what the variables above may be
StageLogTypeOK ==
    /\ node_state \in [Nodes -> {"running", "off", "gone"}] /\ current_shard \in [Nodes -> Shards]
    /\ kv_cache_step \in [Nodes -> -1 .. StepCount - 1]
    /\ log \in [Nodes -> [Stages -> SUBSET Steps]]
    /\ handoff_partial_sums \in [Nodes -> SUBSET (Shards \X Steps)]
    /\ stored_weights \in [Nodes -> SUBSET Shards] /\ request_stored \in [Nodes -> BOOLEAN]
    /\ no_fault_since_word \in [Nodes -> BOOLEAN]

\* a node that has passed a step holds that step: done no further than its log is whole
KvCacheWithinLog == \A n \in RunningNodes : kv_cache_step[n] <= OwnStageLoggedThrough(n)
\* a move by itself leaves no shard without a node, unless a fault came after a word of the chain it went on: the
\* word it had, the word the one it heard had had, and so on. So a fault before its own word is one too, for it may
\* empty the shard: m has the word of a lower k, k is killed, n hears m, and m and then n leave
NoMoveVacatesShard ==
    [][node_state' = node_state =>
           \A n \in Nodes : current_shard'[n] # current_shard[n] /\ no_fault_since_word[n]
                                => \E m \in RunningNodes : current_shard'[m] = current_shard[n]
      ]_<<node_state, current_shard, no_fault_since_word>>
\* the same with no exception: holds in a world with no fault
NoMoveEverVacatesShard ==
    [][node_state' = node_state =>
           \A n \in Nodes : current_shard'[n] # current_shard[n]
                                => \E m \in RunningNodes : current_shard'[m] = current_shard[n]
      ]_<<node_state, current_shard>>
=============================================================================
