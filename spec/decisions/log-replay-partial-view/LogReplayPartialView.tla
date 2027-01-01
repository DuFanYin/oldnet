------------------------- MODULE LogReplayPartialView -------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - what another node said only orders whom to ask first, and never tells   *)
(*   that something is not there                                             *)
(* - what a node says it holds, it holds; what it cannot read of its log     *)
(*   it says no more                                                         *)
(* - the ordinary step, a node newly on a shard and leaving a shard          *)
(*   (../log-replay/), with rosters that may be old, asks that bring nothing *)
(*   and a network that is cut                                               *)
(* In worlds of: one request of up to three steps; one or two stages of      *)
(* one or two shards; two to five nodes; up to two faults, one cut, one      *)
(* lost ask, one unreadable step of a log, two moves made by mistake.        *)
(* Checked: 15 worlds to the end, the largest of 576,773 distinct states;    *)
(* ten broken rules, each caught. All of it takes about 2 minutes on eight   *)
(* CPUs, four at a time (../../expected.tsv).                                *)
(*                                                                           *)
(* LogReplay's decisions with what LogReplay takes as given put back in,     *)
(* small: what a node says it holds apart from what it holds, whom a node    *)
(* asks found in a roster that may be old, and a network that cuts a node    *)
(* off. LogReplay (../log-replay/), Roster (../../exchange/roster/) and      *)
(* Fetch (../../exchange/fetch/) each hold alone; this model asks whether    *)
(* they hold together, where each takes the others as given:                 *)
(*                                                                           *)
(* - a node says how far its log of a stage is whole (its record), and a     *)
(*   fetcher asks only a node that says it holds the value. Whether a value  *)
(*   nobody truly holds, while some node says it does, is produced again     *)
(*   (LogReplay cannot tell, for there to say is to hold; nor Fetch, for     *)
(*   there a node that provides nothing is switched from);                   *)
(*   - whether one rule waits for another that waits for it: filling a       *)
(*     log, leaving a shard for one with no node;                            *)
(*   - the roster says only whom to ask: whether a roster that is old, or    *)
(*     says too much, makes a node do what it need not (a cost) or never     *)
(*     do what it must (a stall).                                            *)
(*                                                                           *)
(* One request, as in LogReplay: a step t of stage g takes an input and then *)
(* the stage's all-reduce; a node writes the step to its log. The model      *)
(* takes LogReplay's actions and changes where a value comes from: in        *)
(* LogReplay any running node provides what is in its storage; here a node m *)
(* provides a value to n only if m is running, within n's reach, among the   *)
(* nodes n's roster (or the layout) names for the value's stage, says it     *)
(* holds the value, and does hold it. An ask that brings nothing is no step  *)
(* at all: the fetcher asks another, or the same one again (Fetch checks     *)
(* that it switches; here that is taken as given). So a node that says it    *)
(* holds what it does not only takes the fetcher's time, unless some rule    *)
(* waits for what is said.                                                   *)
(*                                                                           *)
(* A record is the node's own and current: what a node heard of another's    *)
(* record may be older, which only makes an ask come to nothing; that is     *)
(* not modelled. The roster is: n's entry in m's roster is what n said       *)
(* where it is and whose stages' logs it keeps away from its place, when m   *)
(* last heard it from n (Listed: two nodes that stay running come to hold    *)
(* each other's entry as it is). The entry of a node that was killed stays   *)
(* as it was last heard.                                                     *)
(*                                                                           *)
(* No time and no datagrams; the request's header (its admission, the lane,  *)
(* the tokens told) is not here but for one count a broken variant reads.    *)
(* The operators a broken variant swaps in                                   *)
(* (broken/LogReplayPartialViewBroken.tla) are marked "rule".                *)
(*****************************************************************************)
EXTENDS StageLog

\* (what StageLog has: G, P, N, StepCount, the stages, shards, nodes and steps)
CONSTANTS
    PromptSteps,         \* the prompt's steps: step t >= PromptSteps takes token t - 1; steps before PromptSteps - 1
                         \* give no token
    MaxFaults,           \* at most so many kills, restarts and wipes in all
    MaxKills, MaxRestarts, MaxWipes, MaxMisjudgements,  \* at most so many of each (a wipe is a restart too)
    MaxCuts,             \* at most so many times a node is cut off from the rest (and the cut heals)
    MaxLosses,           \* at most so many asks come to nothing for a reason of the network's (a lost datagram)
    MaxUnreadableSteps,  \* at most so many times a step of a log can be read no more while the process runs (the
                         \* storage's)
    MaxRequestSwitches   \* at most so many times a node switches to a request before this one in its queue, and then
                         \* back to this one

ASSUME /\ PromptSteps \in Nat \ {0}
       /\ {MaxFaults, MaxKills, MaxRestarts, MaxWipes, MaxMisjudgements, MaxCuts, MaxLosses, MaxUnreadableSteps,
           MaxRequestSwitches} \subseteq Nat

\* (StageLog has the others: where each node is, its KV cache, its log and what else its storage holds)
VARIABLES
    weights_loaded,      \* the weights of its shard are loaded
    awaiting_sum,        \* it has the input of its next step in hand, has produced its partial sum of that step's
                         \* all-reduce and waits for the sum
    move_confirmed_by,   \* the nodes whose answer it has that they are on its shard, heard since it may go (it may be
                         \* old by now)
    roster,              \* [m][n]: n's entry in m's roster, as m last heard it: <<where n is, the stages whose log it
                         \* keeps away from its place>>
    log_high_water,      \* [n][g]: how far n's log of stage g ever came since its storage was last wiped (a variant's
                         \* record)
    highest_token_produced,  \* the last token any node produced, as far as it ever came (what the header tells; a
                             \* variant's)
    cut_off,             \* the node cut off from the rest, {} for none
    given_up,            \* [m]: the <<node, stage, step>> m asks no more (a variant's alone)
    kills, restarts, wipes, misjudgements, cuts, losses, unreadable_steps, request_switches
\* (place and storage are StageLog's)
memory == <<weights_loaded, kv_cache_step, awaiting_sum>>
leaving == <<move_confirmed_by, no_fault_since_word>>
high_water == <<log_high_water, highest_token_produced>>
asking == <<roster, given_up>>
fault_counts == <<kills, restarts, wipes>>
counts == <<fault_counts, misjudgements, cuts, losses, unreadable_steps, request_switches>>
vars == <<place, memory, storage, leaving, high_water, asking, cut_off, counts>>

\* datagrams pass between a and b
CanReach(a, b) == (a \in cut_off) = (b \in cut_off)

\* a node's roster entry as it says it now, and as the layout has it
StagesLoggedElsewhere(n) == {g \in Stages : log[n][g] # {} /\ current_shard[n] \notin ShardsOfStage(g)}
EntryOf(n) == <<current_shard[n], StagesLoggedElsewhere(n)>>
LayoutEntry(n) == <<HomeShard(n), {}>>

-----------------------------------------------------------------------------
\* The rules a broken variant swaps out.

\* rule: the roster says which stages' logs a node keeps away from its place (it may say less, which only costs time)
ListsLogElsewhere(m, n, g) == g \in roster[m][n][2]
\* whom m may ask for a value of stage g: the layout's nodes of the stage, and those m's roster says are on it or
\* keep its log. Only whom to ask: whether one holds the value is its answer
Candidates(m, g) == {n \in Nodes \ {m} : HomeShard(n) \in ShardsOfStage(g) \/ roster[m][n][1] \in ShardsOfStage(g)
                                         \/ ListsLogElsewhere(m, n, g)}

\* rule: what a node says of its log of a stage is how far the log is whole, read off the log
ReportedThrough(n, g) == LoggedThrough(n, g)
\* rule: a node whose KV cache is at the end of its log does the next step, asking nobody whether it is held: a step
\* nobody holds is done as an ordinary step, and nothing need be said of who holds what first
MayComputeStep(n) == TRUE
\* rule: an ask that brought nothing says nothing: the fetcher asks that node again in turn
GivenUpAfterMiss(m, x) == given_up[m]
\* rule: a log is the request's and the stage's, not the shard's nor the lane's: a node that leaves its shard, or
\* switches to a request before this one, keeps its log of the stage and its partial sums of handoffs, and provides them
\* to whoever asks
KeptOnLeaving(n) == <<log[n], handoff_partial_sums[n]>>
KeptOnRequestSwitch(n) == <<log[n], handoff_partial_sums[n]>>
\* rule: a node takes a shard as having a node when its roster has one there that is running, as far as it hears (that a
\* node that was killed, or is cut off, is taken as failed is given here: ../../evidence/node-liveness/)
SeemsFilled(n, q) == \E m \in RunningNodes : CanReach(n, m) /\ (IF m = n THEN current_shard[n] ELSE roster[n][m][1]) = q

-----------------------------------------------------------------------------
\* Who provides what. n provides m a value of its log only if n is running, within reach, among m's candidates for the
\* stage, says it holds the value, does hold it, and m has not provided n up for it
SaysItHolds(n, g, t) == t <= ReportedThrough(n, g)
CanProvide(m, n, g, t) ==
    /\ n \in RunningNodes /\ CanReach(m, n)
    /\ n \in Candidates(m, g) /\ <<n, g, t>> \notin given_up[m]
                          /\ SaysItHolds(n, g, t) /\ t \in log[n][g]
CanGet(m, g, t) == t \in log[m][g] \/ \E n \in Nodes : CanProvide(m, n, g, t)
PartialSumAvailable(m, k, t) == \E n \in RunningNodes : CanReach(m, n) /\ <<k, t>> \in handoff_partial_sums[n]
                                                   /\ (n = m \/ n \in Candidates(m, k \div P))
\* a node of the stage that has the input in hand (its record says how far into the step it is)
InputInHandNearby(m, g, t) == \E n \in RunningNodesOfStage(g) : n # m /\ CanReach(m, n) /\ n \in Candidates(m, g)
                                                           /\ awaiting_sum[n] /\ kv_cache_step[n] + 1 = t
InputAvailable(m, g, t) ==
    \/ CanGet(m, g, t)
    \/ InputInHandNearby(m, g, t)
    \/ g = 0 /\ t < PromptSteps /\ \E n \in RunningNodes : CanReach(m, n) /\ request_stored[n]
    \/ g = 0 /\ t >= PromptSteps /\ CanGet(m, G - 1, t - 1)
    \/ g > 0 /\ CanGet(m, g - 1, t) /\ (P = 1 \/ \A k \in ShardsOfStage(g - 1) : PartialSumAvailable(m, k, t))
AllPartialSumsAvailable(n) == \A k \in ShardsOfStage(StageOf(n)) :
                   \E m \in RunningNodes : /\ current_shard[m] = k /\ awaiting_sum[m]
                                       /\ kv_cache_step[m] = kv_cache_step[n]
                                      /\ CanReach(n, m)
                                      /\ (m = n \/ m \in Candidates(n, StageOf(n)))


-----------------------------------------------------------------------------
Init ==
    /\ node_state = [n \in Nodes |-> "running"]
    /\ current_shard = [n \in Nodes |-> HomeShard(n)]
    /\ weights_loaded = [n \in Nodes |-> TRUE]
    /\ kv_cache_step = [n \in Nodes |-> -1] /\ awaiting_sum = [n \in Nodes |-> FALSE]
    /\ log = [n \in Nodes |-> [g \in Stages |-> {}]] /\ handoff_partial_sums = [n \in Nodes |-> {}]
    /\ stored_weights = [n \in Nodes |-> Shards]
    /\ request_stored = [n \in Nodes |-> TRUE]
    /\ move_confirmed_by = [n \in Nodes |-> {}] /\ no_fault_since_word = [n \in Nodes |-> TRUE]
    /\ roster = [m \in Nodes |-> [n \in Nodes |-> LayoutEntry(n)]]
    /\ log_high_water = [n \in Nodes |-> [g \in Stages |-> -1]] /\ highest_token_produced = -1
    /\ cut_off = {} /\ given_up = [n \in Nodes |-> {}]
    /\ kills = 0 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0 /\ cuts = 0 /\ losses = 0 /\ unreadable_steps = 0
    /\ request_switches = 0

\* a node on a shard loads its weights: its own, or pulled of a node within reach that stores them
LoadWeights(n) ==
    /\ n \in RunningNodes /\ ~weights_loaded[n] /\ AsOneValue(\E m \in RunningNodes :
                                                            CanReach(n, m) /\ current_shard[n] \in stored_weights[m])
    /\ weights_loaded' = [weights_loaded EXCEPT ![n] = TRUE]
    /\ stored_weights' = [stored_weights EXCEPT ![n] = @ \cup {current_shard[n]}]
    /\ UNCHANGED <<place, kv_cache_step, awaiting_sum, log, handoff_partial_sums, request_stored, leaving, high_water,
                   asking, cut_off, counts>>

\* the log's next step, of a node that says it holds it and provides it
BackfillLog(n) ==
    /\ n \in RunningNodes /\ OwnStageLoggedThrough(n) < StepCount - 1 /\ AsOneValue(MayBackfillLog(n))
    /\ LET g == StageOf(n)  t == OwnStageLoggedThrough(n) + 1 IN
        /\ AsOneValue(\E m \in Nodes \ {n} : CanProvide(n, m, g, t))
        /\ log' = [log EXCEPT ![n][g] = @ \cup {t}]
        /\ log_high_water' = [log_high_water EXCEPT ![n][g] = Max(@, t)]
    /\ UNCHANGED <<place, memory, handoff_partial_sums, stored_weights, request_stored, leaving, highest_token_produced,
                   asking, cut_off, counts>>

\* a step that is in its log, on its own KV cache: nothing asked of anyone. Its partial sum of the handoff is produced
\* again
Replay(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ kv_cache_step[n] < OwnStageLoggedThrough(n)
    /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = @ + 1] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = FALSE]
    /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = HandoffPartialSumsWithStep(n, kv_cache_step[n] + 1)]
    /\ UNCHANGED <<place, weights_loaded, log, stored_weights, request_stored, leaving, high_water, asking, cut_off,
                   counts>>

\* a step not yet in its log: the input, of who provides it, and its partial sum of the all-reduce produced; then the
\* sum, of a node that says it holds it and provides it, or added of the partial sums, whichever comes first
TakeInput(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ kv_cache_step[n] = OwnStageLoggedThrough(n)
    /\ kv_cache_step[n] < StepCount - 1 /\ ~awaiting_sum[n] /\ AsOneValue(MayComputeStep(n))
    /\ AsOneValue(InputAvailable(n, StageOf(n), kv_cache_step[n] + 1))
    /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<place, weights_loaded, kv_cache_step, storage, leaving, high_water, asking, cut_off, counts>>
FinishStep(n) ==
    /\ n \in RunningNodes /\ weights_loaded[n] /\ awaiting_sum[n]
    /\ LET g == StageOf(n)  t == kv_cache_step[n] + 1 IN
        /\ AsOneValue(CanGet(n, g, t) \/ AllPartialSumsAvailable(n))
        /\ log' = [log EXCEPT ![n][g] = LogWithStep(n, g, t)]
        /\ log_high_water' = [log_high_water EXCEPT ![n][g] = Max(@, t)]
        /\ highest_token_produced' = IF g = G - 1 THEN Max(highest_token_produced, t) ELSE highest_token_produced
        /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = t] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = FALSE]
        /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = HandoffPartialSumsWithStep(n, t)]
    /\ UNCHANGED <<place, weights_loaded, stored_weights, request_stored, leaving, asking, cut_off, counts>>

\* which node may leave its shard: one that has the answer of a node of its shard with a lower id, found by the roster
\* (or the layout) and asked since there is a shard for it to go to (../vacant-shards/ has the rule, and what it is
\* for). How far either is in the request is not asked
\* n may find itself paired with a shard that has no node by its roster, or take one so wrongly
MayBeMatched(n) == AsOneValue(\E q \in Shards : ~AsOneValue(SeemsFilled(n, q))) \/ misjudgements < MaxMisjudgements
\* a step after which a node may not ends its pair: with it go the answers heard in it. (A step that says this says all
\* that MayBeMatched reads before it.) n is the node that moves or starts, None for none
None == -1
UnmatchedAfter(n) == [x \in Nodes |-> x = n \/ ~MayBeMatched(x)']
UpdateConfirmations(n) ==
    /\ move_confirmed_by' = [x \in Nodes |-> IF UnmatchedAfter(n)[x] THEN {} ELSE move_confirmed_by[x]]
    /\ no_fault_since_word' = [x \in Nodes |-> UnmatchedAfter(n)[x] \/ no_fault_since_word[x]]
StaysOnShard(m, n) == m \in RunningNodes /\ current_shard[m] = current_shard[n] /\ HasLowerId(m, n) /\ CanReach(n, m)
                      /\ (HomeShard(m) = current_shard[n] \/ roster[n][m][1] = current_shard[n])
HearConfirmation(n, m) == /\ n \in RunningNodes /\ MayBeMatched(n) /\ AsOneValue(StaysOnShard(m, n))
                          /\ m \notin move_confirmed_by[n]
                          /\ move_confirmed_by' = [move_confirmed_by EXCEPT ![n] = @ \cup {m}]
                          /\ no_fault_since_word' = [no_fault_since_word EXCEPT ![n] =
                                                        IF move_confirmed_by[n] = {} THEN no_fault_since_word[m]
                                                        ELSE @ /\ no_fault_since_word[m]]
                          /\ UNCHANGED <<place, memory, storage, high_water, asking, cut_off, counts>>
MayLeave(n) == AsOneValue(n \in RunningNodes /\ move_confirmed_by[n] # {})
Move(n, q) == /\ current_shard' = [current_shard EXCEPT ![n] = q]
              /\ weights_loaded' = [weights_loaded EXCEPT ![n] = FALSE]
              /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1] /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = FALSE]
              /\ log' = [log EXCEPT ![n] = KeptOnLeaving(n)[1]]
              /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = KeptOnLeaving(n)[2]]
              /\ UNCHANGED <<node_state, stored_weights, request_stored, high_water, asking, cut_off>>
              /\ UpdateConfirmations(n)
\* a node that may leave goes to a shard that has no node by its roster. (Which of several goes is ../vacant-shards/'s)
FillVacantShard(n, q) == ~AsOneValue(SeemsFilled(n, q)) /\ MayLeave(n) /\ UNCHANGED counts /\ Move(n, q)
\* m hears n's roster entry
HearEntry(m, n) == /\ m \in RunningNodes /\ n \in RunningNodes /\ m # n /\ CanReach(m, n) /\ roster[m][n] # EntryOf(n)
                   /\ roster' = [roster EXCEPT ![m][n] = EntryOf(n)]
                   /\ UNCHANGED <<place, memory, storage, high_water, given_up, cut_off, counts>>
                   /\ UpdateConfirmations(None)
\* the cut heals (the network's premise: datagrams between two running nodes get through in the end)
Heal == /\ cut_off # {} /\ cut_off' = {}
        /\ UNCHANGED <<place, memory, storage, high_water, asking, counts>> /\ UpdateConfirmations(None)

\* "this shard has no node", taken so wrongly though the roster has one there that is running
MisjudgedMove(n) == /\ misjudgements < MaxMisjudgements /\ misjudgements' = misjudgements + 1 /\ MayLeave(n)
                    /\ \E q \in Shards \ {current_shard[n]} : AsOneValue(SeemsFilled(n, q)) /\ Move(n, q)
                    /\ UNCHANGED <<fault_counts, cuts, losses, unreadable_steps, request_switches>>

-----------------------------------------------------------------------------
\* Faults. written_steps: how much of the log had been written (the last steps may not have been; they go with the KV
\* cache). A node restarts at home with an empty roster but the layout, asking no more of anyone than before
GoDown(n, to_state, written_steps, wiped) ==
    /\ kills + restarts + wipes < MaxFaults
    /\ node_state[n] = "running" /\ node_state' = [node_state EXCEPT ![n] = to_state]
    /\ current_shard' = [current_shard EXCEPT ![n] = HomeShard(n)]
    /\ weights_loaded' = [weights_loaded EXCEPT ![n] = FALSE] /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1]
    /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = FALSE]
    /\ log' = [log EXCEPT ![n] = [g \in Stages |-> {t \in @[g] : t < written_steps}]]
    /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = {x \in @ : x[2] < written_steps}]
    /\ stored_weights' = IF wiped THEN [stored_weights EXCEPT ![n] = {}] ELSE stored_weights
    /\ request_stored' = IF wiped THEN [request_stored EXCEPT ![n] = FALSE] ELSE request_stored
    /\ log_high_water' = IF wiped THEN [log_high_water EXCEPT ![n] = [g \in Stages |-> -1]] ELSE log_high_water
    /\ move_confirmed_by' = [move_confirmed_by EXCEPT ![n] = {}]
    /\ no_fault_since_word' = [x \in Nodes |-> IF x # n /\ move_confirmed_by[x] # {} THEN FALSE
                                               ELSE IF x = n THEN TRUE ELSE no_fault_since_word[x]]
    /\ roster' = [roster EXCEPT ![n] = [x \in Nodes |-> LayoutEntry(x)]]
    /\ given_up' = [given_up EXCEPT ![n] = {}]
    /\ UNCHANGED <<highest_token_produced, cut_off, misjudgements, cuts, losses, request_switches>>
Kill(n) == kills < MaxKills /\ kills' = kills + 1 /\ GoDown(n, "gone", 0, TRUE) /\ CouldServe(RemainingNodes \ {n})
           /\ UNCHANGED <<restarts, wipes, unreadable_steps>>
GoDownToRestart(n) == /\ restarts < MaxRestarts /\ restarts' = restarts + 1
                      /\ UNCHANGED <<kills, wipes, unreadable_steps>>
                      /\ \E written_steps \in 0 .. StepCount :
                            /\ AsOneValue(written_steps \in 1 .. StepCount - 1
                                          => \E g \in Stages : written_steps - 1 \in log[n][g])
                            /\ GoDown(n, "off", written_steps, FALSE)
Wipe(n) == /\ wipes < MaxWipes /\ wipes' = wipes + 1 /\ UNCHANGED <<kills, restarts, unreadable_steps>>
           /\ GoDown(n, "off", 0, TRUE)
           /\ AllStoredBy(RemainingNodes \ {n})
\* rule: a node that finds a step of its log it cannot read takes its storage as wiped, and restarts as a node
\* whose storage was wiped does: it holds no step for which a fetcher might wait on it alone
AfterUnreadableStep(n, g, t) == GoDown(n, "off", 0, TRUE)
\* step t of n's log of stage g can be read no more, the process running on (the storage's fault: a read that fails)
StepBecomesUnreadable(n, g, t) == /\ unreadable_steps < MaxUnreadableSteps /\ n \in RunningNodes /\ t \in log[n][g]
                                  /\ unreadable_steps' = unreadable_steps + 1
                                  /\ UNCHANGED fault_counts /\ AfterUnreadableStep(n, g, t)
Restart(n) == /\ node_state[n] = "off" /\ node_state' = [node_state EXCEPT ![n] = "running"]
              /\ UNCHANGED <<current_shard, memory, storage, high_water, asking, cut_off, counts>>
              /\ UpdateConfirmations(n)
\* a node is cut off from the rest
CutOff(n) == /\ cuts < MaxCuts /\ cut_off = {} /\ n \in RunningNodes /\ cuts' = cuts + 1 /\ cut_off' = {n}
             /\ UNCHANGED <<place, memory, storage, leaving, high_water, asking, fault_counts, misjudgements, losses,
                            unreadable_steps, request_switches>>
\* m asks n, a candidate that says it holds step t of stage g, for that step, and nothing comes: a datagram lost
AskBringsNothing(m, n, g, t) ==
    /\ losses < MaxLosses /\ m \in RunningNodes /\ n \in Candidates(m, g) /\ SaysItHolds(n, g, t) /\ t \notin log[m][g]
    /\ <<n, g, t>> \notin given_up[m]
    /\ losses' = losses + 1 /\ given_up' = [given_up EXCEPT ![m] = GivenUpAfterMiss(m, <<n, g, t>>)]
    /\ UNCHANGED <<place, memory, storage, leaving, high_water, roster, cut_off, fault_counts, misjudgements, cuts,
                   unreadable_steps, request_switches>>
\* no fault: n switches to a request before this one in its queue, dropping its KV cache of this one, and is back at
\* this one (when it goes on with it is when it next acts)
SwitchRequest(n) == /\ request_switches < MaxRequestSwitches /\ request_switches' = request_switches + 1
                 /\ n \in RunningNodes
                /\ (kv_cache_step[n] >= 0 \/ awaiting_sum[n])
                /\ kv_cache_step' = [kv_cache_step EXCEPT ![n] = -1]
                /\ awaiting_sum' = [awaiting_sum EXCEPT ![n] = FALSE]
                /\ log' = [log EXCEPT ![n] = KeptOnRequestSwitch(n)[1]]
                /\ handoff_partial_sums' = [handoff_partial_sums EXCEPT ![n] = KeptOnRequestSwitch(n)[2]]
                /\ UNCHANGED <<place, weights_loaded, stored_weights, request_stored, leaving, high_water, asking,
                               cut_off, fault_counts, misjudgements, cuts, losses, unreadable_steps>>

NodeActs(n) == \/ LoadWeights(n) \/ BackfillLog(n) \/ Replay(n) \/ TakeInput(n) \/ FinishStep(n)
               \/ (\E q \in Shards : FillVacantShard(n, q))
               \/ (\E m \in Nodes : HearConfirmation(n, m) \/ HearEntry(n, m))
Progress == (\E n \in Nodes : NodeActs(n)) \/ Heal
WorldActs == \/ \E n \in Nodes : Kill(n) \/ GoDownToRestart(n) \/ Wipe(n) \/ Restart(n) \/ MisjudgedMove(n)
                                 \/ CutOff(n) \/ SwitchRequest(n)
             \/ \E m, n \in Nodes, g \in Stages, t \in Steps : AskBringsNothing(m, n, g, t)
             \/ \E n \in Nodes, g \in Stages, t \in Steps : StepBecomesUnreadable(n, g, t)
Next == Progress \/ WorldActs
Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
\* Properties

TypeOK ==
    /\ StageLogTypeOK
    /\ weights_loaded \in [Nodes -> BOOLEAN] /\ awaiting_sum \in [Nodes -> BOOLEAN]
    /\ move_confirmed_by \in [Nodes -> SUBSET Nodes]
    /\ roster \in [Nodes -> [Nodes -> Shards \X (SUBSET Stages)]]
    /\ log_high_water \in [Nodes -> [Stages -> -1 .. StepCount - 1]] /\ highest_token_produced \in -1 .. StepCount - 1
    /\ cut_off \in SUBSET Nodes /\ Cardinality(cut_off) <= 1
    /\ given_up \in [Nodes -> SUBSET (Nodes \X Stages \X Steps)]
    /\ kills \in 0 .. MaxKills /\ restarts \in 0 .. MaxRestarts /\ wipes \in 0 .. MaxWipes
    /\ misjudgements \in 0 .. MaxMisjudgements /\ cuts \in 0 .. MaxCuts /\ losses \in 0 .. MaxLosses
    /\ unreadable_steps \in 0 .. MaxUnreadableSteps /\ request_switches \in 0 .. MaxRequestSwitches
    \* only a node that is running has something in memory, and it computes only with its weights loaded
    /\ \A n \in Nodes : /\ node_state[n] # "running" => ~weights_loaded[n] /\ move_confirmed_by[n] = {}
                        /\ ~weights_loaded[n] => kv_cache_step[n] = -1 /\ ~awaiting_sum[n]

\* done: the last stage's log has every token, in a node that is running
IsComplete == \A t \in PromptSteps - 1 .. StepCount - 1 : \E m \in RunningNodes : t \in log[m][G - 1]
\* live, first half: feasible and not done, something can be done (ProgressMeasureGrows, the second half: it comes to an
\* end, and so ends done)
NoStall == Feasible /\ ~IsComplete => ENABLED Progress

\* what a node says it holds it can read out: a running node provides every step it says of a stage
SaysOnlyWhatItHolds == \A n \in RunningNodes, g \in Stages : ReportedThrough(n, g) <= LoggedThrough(n, g)
\* thrift: a node's KV cache goes back only by its own fault or its own move, or as it switches to a request before this
\* one, never by another's
NoKvCacheRollback == [][\A n \in Nodes : kv_cache_step'[n] < kv_cache_step[n]
                                          => node_state'[n] # node_state[n] \/ current_shard'[n] # current_shard[n]
                                             \/ request_switches' # request_switches]_vars

\* What happens by itself comes to an end, once the faults and cuts are spent and the network is whole: each step
\* but a fault, a misjudged move, a lost ask, a cut and its healing, a move a fault excuses, or one by an old roster to
\* a shard that has a node (those come to an end: MovesEnd, ../vacant-shards/) raises ProgressMeasure
FilledShardCount == Cardinality({q \in Shards : \E m \in RunningNodes : current_shard[m] = q})
WorkDone(n) == 20 * kv_cache_step[n] + (IF awaiting_sum[n] THEN 1 ELSE 0) + (IF weights_loaded[n] THEN 1 ELSE 0)
                  + Cardinality(stored_weights[n])
               + Cardinality(move_confirmed_by[n]) + 10 * Sum([g \in Stages |-> Cardinality(log[n][g])], Stages)
CurrentEntryCount == Cardinality({x \in Nodes \X Nodes : x[1] # x[2] /\ roster[x[1]][x[2]] = EntryOf(x[2])})
\* (an entry learnt may end a pair, and with it go at most N - 1 answers)
ProgressMeasure == 100000 * FilledShardCount + Sum([n \in Nodes |-> WorkDone(n)], Nodes) + N * CurrentEntryCount
MovesInVain(n) == \E m \in RunningNodes : current_shard[m] = current_shard'[n]
ProgressMeasureGrows == [][counts' = counts /\ node_state' = node_state /\ cut_off = {} /\ cut_off' = {}
                /\ (\A n \in Nodes : current_shard'[n] # current_shard[n] => no_fault_since_word[n] /\ ~MovesInVain(n))
                   => ProgressMeasure' > ProgressMeasure]_vars
=============================================================================
