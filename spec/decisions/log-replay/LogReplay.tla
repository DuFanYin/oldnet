------------------------------ MODULE LogReplay -------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - a step is computed only on the KV cache of the step before it           *)
(* - the log is the one source: what comes to hand goes into it at once,     *)
(*   and stays in memory until it is written; it goes with the request and   *)
(*   the stage, not with the shard                                           *)
(* - the ordinary step; replay, which asks nobody; filling the log from      *)
(*   the nodes of the stage; a node newly on a shard, for which there is     *)
(*   no other rule; leaving a shard on the word of a lower id;               *)
(*   dropping a request, and of what goes first when a storage is full       *)
(* In worlds of: one request of up to three steps; one or two stages of      *)
(* one or two shards; two to six nodes; up to two faults, a node that        *)
(* is killed, restarts or has its storage wiped, and up to three moves       *)
(* made by mistake.                                                          *)
(* Checked: 17 worlds to the end, the largest of 755,823 distinct states;    *)
(* seven broken rules and one broken premise, each caught. All of it takes   *)
(* about 4 minutes on eight CPUs, four at a time (../../expected.tsv).       *)
(*                                                                           *)
(* Values kept, and who leaves a shard. A node writes to its storage (its    *)
(* log) what it used and made of each step of its stage, and a node that     *)
(* lost its KV cache replays its own log. No value is ever said to be        *)
(* gone: a node takes a value of a node that holds it, and a step that       *)
(* nobody holds is done as an ordinary step. A node leaves its shard only    *)
(* on the word of a node of its shard with a lower id, heard while there     *)
(* is a shard with no node for it to go to.                                  *)
(*                                                                           *)
(* There are no messages and no time, only the order of events. That a value *)
(* a running node holds comes to whoever asks for it is taken as given       *)
(* (Fetched, ../../exchange/fetch/), and so is who is where. A shard with no *)
(* node is filled by a node that may leave its own, which goes there by      *)
(* itself; which of them, where there are several, is left open here         *)
(* (../vacant-shards/).                                                      *)
(*                                                                           *)
(* A step t of stage g: the input (stage 0: a chunk of the prompt, t <       *)
(* PromptSteps, or token t - 1; else the output of stage g - 1 at t and,     *)
(* with more shards than one a stage, the sum of that stage's handoff, added *)
(* of its shards' partial sums); then the stage's all-reduce, whose sum      *)
(* every node of the stage needs to finish the step. Finishing it, a node of *)
(* the last stage has the token (t >= PromptSteps - 1), a node of another    *)
(* its shard's partial sum of the handoff. An entry of the log is a step     *)
(* whole: its input and the sum. The handoff's partial sums are the shard's  *)
(* own (handoff_partial_sums). The requester is silent for good: the prompt  *)
(* is in the nodes' storage, the tokens in the last stage's log.             *)
(*                                                                           *)
(* With WithHeader, a token a node holds also goes into its header (in its   *)
(* storage; a node takes the tokens its header lacks of one whose header has *)
(* them), and a node drops the request: once its own header has every        *)
(* token, or once it is told the request ended, it drops its KV cache, its   *)
(* log and its partial sums and computes the request no more; told the end,  *)
(* it drops its header too, the request itself with it. The requester may    *)
(* end the request at any time (MaxEnds). Without WithHeader there is no     *)
(* header, and the request's things are kept for good.                       *)
(*                                                                           *)
(* The operators a broken variant swaps in (broken/LogReplayBroken.tla) are  *)
(* marked "rule".                                                            *)
(*****************************************************************************)
EXTENDS StageLog

\* (what StageLog has: G, P, N, StepCount, the stages, shards, nodes and steps)
CONSTANTS
    PromptSteps,      \* the prompt's steps: step t >= PromptSteps takes token t - 1; steps before PromptSteps - 1 give
                      \* no token
    MaxFaults,        \* at most so many faults in all
    MaxKills, MaxRestarts, MaxWipes, MaxMisjudgements,  \* at most so many of each (a wipe is a restart too)
    WithHeader,       \* the header is modelled, and the request is dropped once complete or ended (FALSE: kept for
                      \* good)
    MaxEnds,          \* at most so many times the requester ends the request (0 or 1; with WithHeader)
    StorageMayBeFull  \* a node's storage may be found too full at any time (FALSE: there is always room)
ASSUME /\ PromptSteps \in Nat \ {0} /\ {MaxFaults, MaxKills, MaxRestarts, MaxWipes, MaxMisjudgements} \subseteq Nat
       /\ {WithHeader, StorageMayBeFull} \subseteq BOOLEAN /\ MaxEnds \in 0 .. 1 /\ (MaxEnds > 0 => WithHeader)

\* (StageLog has the others: where each node is, its KV cache, its log and what else its storage holds)
VARIABLES
    weights_loaded,     \* the weights of its shard are loaded
    awaiting_sum,       \* "none"; else it has the input of its next step in hand, has produced its partial sum of that
                        \* step's all-reduce, and waits for the sum: "any": of who has it, or added of the partial sums;
                        \* "parts": added of the partial sums only
    move_confirmed_by,  \* the nodes whose word it has that they are on its shard, heard since it may go (the word may
                        \* be old by now)
    header_tokens,      \* the tokens in its header, in its storage (with WithHeader)
    has_heard_end,      \* it was told the request ended: the lane's last admission row, in its storage, kept once heard
    is_ended,           \* the requester ended the request
    last_token_produced,  \* a ghost: the last token was produced once, as every node would come to be told (read by a
                        \* variant alone)
    kills, restarts, wipes, misjudgements
\* (place and storage are StageLog's)
memory == <<weights_loaded, kv_cache_step, awaiting_sum>>
leaving == <<move_confirmed_by, no_fault_since_word>>
request_header == <<header_tokens, has_heard_end, is_ended, last_token_produced>>
counts == <<kills, restarts, wipes, misjudgements>>
vars == <<place, memory, storage, leaving, request_header, counts>>

TokenSteps == {t \in Steps : t >= PromptSteps - 1}  \* the steps that give a token

\* who provides what: any node that is running provides what is in its storage, wherever it is now; one of the stage
\* what it has in hand
LoggedSomewhere(g, t) == \E m \in RunningNodes : t \in log[m][g]
HandoffAvailable(g, t) == \A k \in ShardsOfStage(g) : \E m \in RunningNodes : <<k, t>> \in handoff_partial_sums[m]
InputAvailable(g, t) ==
    \/ LoggedSomewhere(g, t)
    \/ \E m \in RunningNodesOfStage(g) : awaiting_sum[m] # "none" /\ kv_cache_step[m] + 1 = t
    \/ g = 0 /\ t < PromptSteps /\ \E m \in RunningNodes : request_stored[m]
    \/ g = 0 /\ t >= PromptSteps /\ LoggedSomewhere(G - 1, t - 1)
    \/ g > 0 /\ LoggedSomewhere(g - 1, t) /\ (P = 1 \/ HandoffAvailable(g - 1, t))

-----------------------------------------------------------------------------
\* The rules a broken variant swaps out.

\* rule: having produced its partial sum of an all-reduce, a node waits for the sum both ways at once: of a node of its
\* stage that has it, or added of the partial sums of every shard of the stage. Neither way waits for the other to fail
AwaitedFrom(n) == "any"
\* rule: a node replays a step off its own log, asking nobody
MayReplay(n) == TRUE
\* rule: with no room in its storage, a node drops its log of a stage it is not on, while the request goes on;
\* never of the stage it is on
MayDropLog(n, g) == StageOf(n) # g
\* or of any stage's, as long as it holds no KV cache of the request (one that waits its turn in the node's queue)
MayDropAnyLogWhileNotComputing(n, g) == StageOf(n) # g \/ (kv_cache_step[n] = -1 /\ awaiting_sum[n] = "none")
\* rule: a node that may leave goes at once, waiting for nothing of the one that stays
ReadyToLeave(n) == TRUE
\* rule: a node drops the request once its own header has every token, or once it is told the request ended
MayDropRequest(n) == TokenSteps \subseteq header_tokens[n] \/ has_heard_end[n]
\* rule: the end comes to every node that is running, at any time after it is said: every datagram carries the lane's
\* last admission row, the end with it, and the row stays
EndReaches(n) == is_ended

-----------------------------------------------------------------------------
Init ==
    /\ node_state = [n \in Nodes |-> "running"]
    /\ current_shard = [n \in Nodes |-> HomeShard(n)]
    /\ weights_loaded = [n \in Nodes |-> TRUE]
    /\ kv_cache_step = [n \in Nodes |-> -1] /\ awaiting_sum = [n \in Nodes |-> "none"]
    /\ log = [n \in Nodes |-> [g \in Stages |-> {}]] /\ handoff_partial_sums = [n \in Nodes |-> {}]
    /\ stored_weights = [n \in Nodes |-> Shards]
    /\ request_stored = [n \in Nodes |-> TRUE]
    /\ move_confirmed_by = [n \in Nodes |-> {}] /\ no_fault_since_word = [n \in Nodes |-> TRUE]
    /\ header_tokens = [n \in Nodes |-> {}] /\ has_heard_end = [n \in Nodes |-> FALSE] /\ is_ended = FALSE
    /\ last_token_produced = FALSE
    /\ kills = 0 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0

\* a node on a shard loads its weights: its own, or pulled of a node that stores them (and then stored)
LoadWeights(n) ==
    /\ n \in RunningNodes /\ ~weights_loaded[n] /\ AsOneValue(\E m \in RunningNodes : current_shard[n] \in stored_weights[m])
    /\ weights_loaded' = [weights_loaded EXCEPT ![n] = TRUE]
    /\ stored_weights' = [stored_weights EXCEPT ![n] = @ \cup {current_shard[n]}]
    /\ UNCHANGED <<place, kv_cache_step, awaiting_sum, log, handoff_partial_sums, request_stored, leaving,
                   request_header, counts>>

\* with WithHeader, a token a node comes to hold goes into its header; the last one told produced (a variant's)
RecordTokenInHeader(n, g, t) == /\ header_tokens' = IF WithHeader /\ g = G - 1 /\ t \in TokenSteps
                                                    THEN [header_tokens EXCEPT ![n] = @ \cup {t}] ELSE header_tokens
                                /\ last_token_produced' = (last_token_produced
                                                       \/ (WithHeader /\ g = G - 1 /\ t = StepCount - 1))
                                /\ UNCHANGED <<has_heard_end, is_ended>>

\* the log's next step, of any other node that holds that step of the stage's log
BackfillLog(n) ==
    /\ n \in RunningNodes /\ OwnStageLoggedThrough(n) < StepCount - 1 /\ AsOneValue(MayBackfillLog(n)) /\ ~MayDropRequest(n)
    /\ LET g == StageOf(n)  t == OwnStageLoggedThrough(n) + 1 IN
        /\ AsOneValue(\E m \in RunningNodes \ {n} : t \in log[m][g])
        /\ log' = [log EXCEPT ![n][g] = @ \cup {t}]
        /\ RecordTokenInHeader(n, g, t)
    /\ UNCHANGED <<place, memory, handoff_partial_sums, stored_weights, request_stored, leaving, counts>>

\* a step that is in its log, on its own KV cache: nothing asked of anyone. Its partial sum of the handoff is produced
\* again
Replay(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ kv_cache_step[n] < OwnStageLoggedThrough(n) /\ AsOneValue(MayReplay(n))
    /\ ~MayDropRequest(n)
    /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = @ + 1] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
    /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = HandoffPartialSumsWithStep(n, kv_cache_step[n] + 1)]
    /\ UNCHANGED <<place, weights_loaded, log, stored_weights, request_stored, leaving, request_header, counts>>

\* a step not yet in its log: the input, of who has it, and its partial sum of the all-reduce produced; then the sum
TakeInput(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ kv_cache_step[n] = OwnStageLoggedThrough(n)
    /\ kv_cache_step[n] < StepCount - 1 /\ awaiting_sum[n] = "none" /\ ~MayDropRequest(n)
    /\ AsOneValue(InputAvailable(StageOf(n), kv_cache_step[n] + 1))
    /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = AwaitedFrom(n)]
    /\ UNCHANGED <<place, weights_loaded, kv_cache_step, storage, leaving, request_header, counts>>
AllPartialSumsAvailable(n) == \A k \in ShardsOfStage(StageOf(n)) :
                                 \E m \in RunningNodes : current_shard[m] = k /\ awaiting_sum[m] # "none"
                                                    /\ kv_cache_step[m] = kv_cache_step[n]
FinishStep(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ awaiting_sum[n] # "none" /\ ~MayDropRequest(n)
    /\ LET g == StageOf(n)  t == kv_cache_step[n] + 1 IN
        /\ AsOneValue((awaiting_sum[n] = "any" /\ LoggedSomewhere(g, t)) \/ AllPartialSumsAvailable(n))
        /\ log' = [log EXCEPT ![n][g] = LogWithStep(n, g, t)]
        /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = t] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
        /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = HandoffPartialSumsWithStep(n, t)]
        /\ RecordTokenInHeader(n, g, t)
    /\ UNCHANGED <<place, weights_loaded, stored_weights, request_stored, leaving, counts>>

\* which node may leave its shard: one that has the word of a node of its shard with a lower id, heard since there is a
\* shard for it to go to (../vacant-shards/ has the rule, and what it is for). How far either is in the request is not
\* asked
IsVacant(q) == AsOneValue(\A m \in RunningNodes : current_shard[m] # q)
\* a node may find itself paired with a shard that has no node, or take one so wrongly
MayBeMatched == AsOneValue(\E q \in Shards : IsVacant(q)) \/ misjudgements < MaxMisjudgements
\* a step after which it may not ends the pairs: with them go the words heard in them. n is the node that moves or
\* starts
UnmatchedAfter(n) == [x \in Nodes |-> x = n \/ ~MayBeMatched']
StaysOnShard(m, n) == m \in RunningNodes /\ current_shard[m] = current_shard[n] /\ HasLowerId(m, n)
HearConfirmation(n, m) == /\ n \in RunningNodes /\ MayBeMatched /\ AsOneValue(StaysOnShard(m, n))
                          /\ m \notin move_confirmed_by[n]
                          /\ move_confirmed_by' = [move_confirmed_by EXCEPT ![n] = @ \cup {m}]
                          /\ no_fault_since_word' = [no_fault_since_word EXCEPT ![n] =
                                                        IF move_confirmed_by[n] = {} THEN no_fault_since_word[m]
                                                        ELSE @ /\ no_fault_since_word[m]]
                          /\ UNCHANGED <<place, memory, storage, request_header, counts>>
MayLeave(n) == AsOneValue(n \in RunningNodes /\ move_confirmed_by[n] # {} /\ ReadyToLeave(n))
Move(n, q) == /\ current_shard' = [current_shard EXCEPT ![n] = q]
              /\ weights_loaded' = [weights_loaded EXCEPT ![n] = FALSE]
              /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1]
              /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
              /\ UNCHANGED <<node_state, storage, request_header>>
              /\ move_confirmed_by' = [x \in Nodes |-> IF UnmatchedAfter(n)[x] THEN {} ELSE move_confirmed_by[x]]
              /\ no_fault_since_word' = [x \in Nodes |-> UnmatchedAfter(n)[x] \/ no_fault_since_word[x]]
\* a node that may leave goes to a shard with no node
FillVacantShard(n, q) == IsVacant(q) /\ MayLeave(n) /\ UNCHANGED counts /\ Move(n, q)
\* "this shard has no node", taken so wrongly
MisjudgedMove(n) == /\ misjudgements < MaxMisjudgements /\ misjudgements' = misjudgements + 1 /\ MayLeave(n)
                    /\ \E q \in Shards \ {current_shard[n]} : ~IsVacant(q) /\ Move(n, q)
                    /\ UNCHANGED <<kills, restarts, wipes>>

-----------------------------------------------------------------------------
\* Faults. written_steps: how much of the log had been written (the last steps may not have been; they go with the KV
\* cache)
GoDown(n, to_state, written_steps, wiped) ==
    /\ kills + restarts + wipes < MaxFaults
    /\ node_state[n] = "running" /\ node_state' = [node_state EXCEPT ![n] = to_state]
    /\ current_shard' = [current_shard EXCEPT ![n] = HomeShard(n)]
    /\ weights_loaded' = [weights_loaded EXCEPT ![n] = FALSE] /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1]
    /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
    /\ log' = [log EXCEPT ![n] = [g \in Stages |-> {t \in @[g] : t < written_steps}]]
    /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = {x \in @ : x[2] < written_steps}]
    /\ stored_weights' = IF wiped THEN [stored_weights EXCEPT ![n] = {}] ELSE stored_weights
    /\ request_stored' = IF wiped THEN [request_stored EXCEPT ![n] = FALSE] ELSE request_stored
    /\ move_confirmed_by' = [move_confirmed_by EXCEPT ![n] = {}]
    /\ no_fault_since_word' = [x \in Nodes |-> IF x # n /\ move_confirmed_by[x] # {} THEN FALSE
                                               ELSE IF x = n THEN TRUE ELSE no_fault_since_word[x]]
    \* a token goes from the header with its step of the log, if that was not written; a wipe takes the header whole
    /\ header_tokens' = [header_tokens EXCEPT ![n] = IF wiped THEN {}
                                                     ELSE {t \in @ : t < written_steps \/ t \notin log[n][G - 1]}]
    /\ has_heard_end' = IF wiped THEN [has_heard_end EXCEPT ![n] = FALSE] ELSE has_heard_end
    /\ UNCHANGED <<is_ended, last_token_produced, misjudgements>>
Kill(n) == kills < MaxKills /\ kills' = kills + 1 /\ GoDown(n, "gone", 0, TRUE) /\ CouldServe(RemainingNodes \ {n})
           /\ UNCHANGED <<restarts, wipes>>
GoDownToRestart(n) == /\ restarts < MaxRestarts /\ restarts' = restarts + 1 /\ UNCHANGED <<kills, wipes>>
                      /\ \E written_steps \in 0 .. StepCount :
                            /\ AsOneValue(written_steps \in 1 .. StepCount - 1
                                          => \E g \in Stages : written_steps - 1 \in log[n][g])
                            /\ GoDown(n, "off", written_steps, FALSE)
Wipe(n) == /\ wipes < MaxWipes /\ wipes' = wipes + 1 /\ UNCHANGED <<kills, restarts>> /\ GoDown(n, "off", 0, TRUE)
           /\ AllStoredBy(RemainingNodes \ {n})
Restart(n) == /\ node_state[n] = "off" /\ node_state' = [node_state EXCEPT ![n] = "running"]
              /\ UNCHANGED <<current_shard, memory, storage, request_header, counts>>
              /\ move_confirmed_by' = [x \in Nodes |-> IF UnmatchedAfter(n)[x] THEN {} ELSE move_confirmed_by[x]]
              /\ no_fault_since_word' = [x \in Nodes |-> UnmatchedAfter(n)[x] \/ no_fault_since_word[x]]

\* The world's: n's storage is found too full, whatever fills it (other requests' headers and logs), and n drops
\* its log of stage g, its partial sums of that stage's handoffs with it
MakeRoom(n, g) ==
    /\ StorageMayBeFull /\ n \in RunningNodes /\ AsOneValue(MayDropLog(n, g))
    /\ LET of_stage == {x \in handoff_partial_sums[n] : x[1] \in ShardsOfStage(g)} IN
        /\ log[n][g] # {} \/ of_stage # {}
        /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = @ \ of_stage]
    /\ log' = [log EXCEPT ![n][g] = {}]
    /\ UNCHANGED <<place, memory, stored_weights, request_stored, leaving, request_header, counts>>

-----------------------------------------------------------------------------
\* The header and dropping the request (with WithHeader)

\* a node takes the tokens its header lacks of nodes whose headers have them (the header is everyone's)
TakeTokens(n) ==
    /\ n \in RunningNodes /\ ~has_heard_end[n]
    /\ LET available == {t \in TokenSteps \ header_tokens[n] : \E m \in RunningNodes : t \in header_tokens[m]} IN
        /\ available # {} /\ header_tokens' = [header_tokens EXCEPT ![n] = @ \cup available]
    /\ UNCHANGED <<place, memory, storage, leaving, has_heard_end, is_ended, last_token_produced, counts>>
\* the requester ends the request, at any time: its tokens are all in, or it asks for another
EndRequest == /\ MaxEnds > 0 /\ ~is_ended /\ is_ended' = TRUE
              /\ UNCHANGED <<place, memory, storage, leaving, header_tokens, has_heard_end, last_token_produced, counts>>
\* a node that is running is told the end
HearEnd(n) == /\ n \in RunningNodes /\ ~has_heard_end[n] /\ AsOneValue(EndReaches(n))
              /\ has_heard_end' = [has_heard_end EXCEPT ![n] = TRUE]
              /\ UNCHANGED <<place, memory, storage, leaving, header_tokens, is_ended, last_token_produced, counts>>
\* what a node computes of the request: its KV cache, the input in hand, its log, its partial sums of handoffs
HoldsComputed(n) == kv_cache_step[n] >= 0 \/ awaiting_sum[n] # "none" \/ (\E g \in Stages : log[n][g] # {})
                    \/ handoff_partial_sums[n] # {}
\* a node that drops the request drops what it computes of it; told the end, its header too, the request with it
DropRequest(n) ==
    /\ n \in RunningNodes /\ MayDropRequest(n) /\ (HoldsComputed(n)
                                              \/ (has_heard_end[n] /\ (header_tokens[n] # {} \/ request_stored[n])))
    /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = "none"]
    /\ log' = [log EXCEPT ![n] = [g \in Stages |-> {}]]
    /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = {}]
    /\ header_tokens' = IF has_heard_end[n] THEN [header_tokens EXCEPT ![n] = {}] ELSE header_tokens
    /\ request_stored' = IF has_heard_end[n] THEN [request_stored EXCEPT ![n] = FALSE] ELSE request_stored
    /\ UNCHANGED <<place, weights_loaded, stored_weights, leaving, has_heard_end, is_ended, last_token_produced, counts>>

NodeActs(n) == \/ LoadWeights(n) \/ BackfillLog(n) \/ Replay(n) \/ TakeInput(n) \/ FinishStep(n)
               \/ (\E q \in Shards : FillVacantShard(n, q)) \/ (\E m \in Nodes : HearConfirmation(n, m))
               \/ TakeTokens(n) \/ HearEnd(n) \/ DropRequest(n)
Progress == \E n \in Nodes : NodeActs(n)
WorldActs == \/ \E n \in Nodes : Kill(n) \/ GoDownToRestart(n) \/ Wipe(n) \/ Restart(n) \/ MisjudgedMove(n)
             \/ \E n \in Nodes, g \in Stages : MakeRoom(n, g)
             \/ EndRequest
Next == Progress \/ WorldActs
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* Properties

TypeOK ==
    /\ StageLogTypeOK
    /\ weights_loaded \in [Nodes -> BOOLEAN] /\ awaiting_sum \in [Nodes -> {"none", "any", "parts"}]
    /\ move_confirmed_by \in [Nodes -> SUBSET Nodes]
    /\ header_tokens \in [Nodes -> SUBSET TokenSteps] /\ has_heard_end \in [Nodes -> BOOLEAN]
    /\ is_ended \in BOOLEAN /\ last_token_produced \in BOOLEAN
    /\ kills \in 0 .. MaxKills /\ restarts \in 0 .. MaxRestarts /\ wipes \in 0 .. MaxWipes
    /\ misjudgements \in 0 .. MaxMisjudgements
    \* only a node that is running has something in memory, and it computes only with its weights loaded
    /\ \A n \in Nodes : /\ node_state[n] # "running" => ~weights_loaded[n] /\ move_confirmed_by[n] = {}
                        /\ ~weights_loaded[n] => kv_cache_step[n] = -1 /\ awaiting_sum[n] = "none"

\* done: every token is in the last stage's log or the header of a node that is running; or the requester ended the
\* request
IsOver == is_ended \/ \A t \in TokenSteps : \E m \in RunningNodes : t \in log[m][G - 1] \/ t \in header_tokens[m]
\* complete: feasible and not done, something can be done (with ProgressMeasureGrows: it comes to an end, and ends done)
NoStall == Feasible /\ ~IsOver => ENABLED Progress

\* the request is over for n: its own header has every token, or it was told the request ended
IsOverFor(n) == TokenSteps \subseteq header_tokens[n] \/ has_heard_end[n]
\* thrift: a node's KV cache goes back only by its own fault or its own move, never by another's (or as it drops the
\* request, the request over for it)
NoKvCacheRollback == [][\A n \in Nodes : kv_cache_step'[n] < kv_cache_step[n]
                                          => node_state'[n] # node_state[n] \/ current_shard'[n] # current_shard[n]
                                             \/ IsOverFor(n)]_vars

\* a node lets a request's log go only once the request is over for it, a fault aside (and, where its storage may be too
\* full, its log of a stage it is not on)
NoLogDroppedEarly ==
    [][\A n \in Nodes : node_state'[n] = node_state[n]
                        /\ (\E g \in Stages : ~(log[n][g] \subseteq log'[n][g]) /\ (StorageMayBeFull => g = StageOf(n)))
                          => IsOverFor(n)]_vars
\* what is left of the request at a node once it is done: what the node computes of it; once it ended, its header and
\* the request itself too (the lane's last admission row stays)
KeepsSomething(n) == \/ kv_cache_step[n] >= 0 \/ awaiting_sum[n] # "none" \/ (\E g \in Stages : log[n][g] # {})
                     \/ handoff_partial_sums[n] # {}
                     \/ is_ended /\ (header_tokens[n] # {} \/ request_stored[n])
\* thrift: once the request is complete or ended, while a running node keeps something of it, something can be done
\* (with ProgressMeasureGrows: in the end no node that is running keeps anything of it)
NothingKeptOnceOver == IsOver /\ (\E n \in RunningNodes : KeepsSomething(n)) => ENABLED Progress

\* What happens by itself comes to an end (so NoStall is that it ends done): each step but a fault or a misjudged
\* move raises ProgressMeasure; dropping the log of a stage a node is not on too
FilledShardCount == Cardinality({q \in Shards : ~IsVacant(q)})
WorkDone(n) == 20 * kv_cache_step[n] + (IF awaiting_sum[n] # "none" THEN 1 ELSE 0)
                  + (IF weights_loaded[n] THEN 1 ELSE 0) + Cardinality(stored_weights[n])
               + Cardinality(move_confirmed_by[n])
               + Sum([g \in Stages |-> IF g = StageOf(n) THEN 10 * Cardinality(log[n][g])
                                       ELSE -Cardinality(log[n][g])
                                            - Cardinality({x \in handoff_partial_sums[n] : x[1] \in ShardsOfStage(g)})],
                     Stages)
\* dropping: over, then what it computes dropped, then (told the end) its header dropped
HoldsNothingComputed(n) == ~(kv_cache_step[n] >= 0 \/ awaiting_sum[n] # "none" \/ (\E g \in Stages : log[n][g] # {})
                             \/ handoff_partial_sums[n] # {})
DropProgress(n) == IF ~IsOverFor(n) THEN 0 ELSE IF ~HoldsNothingComputed(n) THEN 1
                                                ELSE IF header_tokens[n] # {} \/ request_stored[n] THEN 2 ELSE 3
TotalDropProgress ==
    1000000 * Sum([n \in Nodes |-> DropProgress(n)], Nodes) + 1000 * Cardinality({n \in Nodes : has_heard_end[n]})
    + Sum([n \in Nodes |-> Cardinality(header_tokens[n])], Nodes)
ProgressMeasure == 100000 * FilledShardCount + Sum([n \in Nodes |-> WorkDone(n)], Nodes) + TotalDropProgress
ProgressMeasureGrows == [][counts' = counts /\ node_state' = node_state /\ is_ended' = is_ended
                /\ (\A n \in Nodes : current_shard'[n] # current_shard[n] => no_fault_since_word[n])
                => ProgressMeasure' > ProgressMeasure]_vars
=============================================================================
