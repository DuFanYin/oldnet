----------------------------- MODULE VacantShards -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - a shard with no node is filled by a node that is one too many           *)
(*   elsewhere, each working out by its own roster who goes where; nobody    *)
(*   assigns it                                                              *)
(* - a node goes only once one of a lower id on its shard, heard since it    *)
(*   was to go, said that it is there                                        *)
(* - with as many nodes up as there are shards, every shard comes to have    *)
(*   a node, and the moves come to an end                                    *)
(* In worlds of: three to five nodes, two or three shards; up to two stops,  *)
(* two restarts, one cut, one path between two nodes cut, one node taken as  *)
(* failed by mistake; from home, or from any shards.                         *)
(* Checked: eleven worlds to the end, the largest of 686,084 distinct        *)
(* states; one world NOT to the end, which is no pass                        *)
(* (4-nodes-3-shards-1-misjudged); five broken rules and one broken premise, *)
(* each caught. All of it takes about 10 minutes on eight CPUs, four at a    *)
(* time (../../expected.tsv).                                                *)
(*                                                                           *)
(* How a shard with no node comes to have one, with nobody to assign it:     *)
(* each node decides for itself, by its own roster.                          *)
(*                                                                           *)
(* A node is on one shard at any time. It takes a shard as empty when it     *)
(* takes every node its roster has there as failed, and a node as spare when *)
(* one of a lower id is up on the same shard. All the pairs of a spare node  *)
(* and an empty shard stand in one order, the same for every node, and are   *)
(* taken from the first down, each node and each shard once. A node that     *)
(* finds itself in a pair so taken goes there at once: it waits for nothing  *)
(* else, and nobody tells it. But it goes only if one of a lower id that is  *)
(* up there, by its roster, told it itself that it is on this shard, and     *)
(* said so after this node found itself in a pair: what a roster holds of a  *)
(* node nobody heard from is the layout, no word of that node's; and a word  *)
(* from before may be of a node that stopped with those whose shard is to be *)
(* filled, and is not taken as failed yet.                                   *)
(*                                                                           *)
(* The nodes' rosters differ, and each may be old. Two may go to one shard   *)
(* then, and one of them is spare there: a move more, and no more than that. *)
(* That every node's word comes to every other is taken as given (Listed,    *)
(* ../../exchange/roster/), and so is that a node that stopped is taken as   *)
(* failed in the end, and one that is up is not, but by mistake (IsFailed,   *)
(* ../../evidence/node-liveness/). Weights are ShardStorage's, and the       *)
(* request is LogReplay's.                                                   *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,                      \* nodes; node n's home shard is n % S
    S,                      \* shards
    MaxStops, MaxRestarts,  \* at most MaxStops stops, at most MaxRestarts restarts
    MaxMisjudgements,       \* at most MaxMisjudgements times a node takes one that is up as failed
    MaxCuts,                \* at most MaxCuts times a node is cut off from the rest
    MaxPathCuts,            \* at most MaxPathCuts times the path between two nodes is cut, though others may hear both
    StartsAnywhere,         \* the nodes start on any shards, each roster the layout's (else each node is at home)
    MaxRequestProgress,     \* how far a node may come in the request while it is on a shard (0: not modelled; for a
                            \* broken variant)
    KeepsGhosts             \* the ghosts NoMoveOnWordBeforeStop reads are kept (else they stay as they are at first,
                            \* and it says nothing)

ASSUME /\ {N, S} \subseteq Nat \ {0}
       /\ {MaxStops, MaxRestarts, MaxMisjudgements, MaxCuts, MaxPathCuts, MaxRequestProgress} \subseteq Nat
       /\ {StartsAnywhere, KeepsGhosts} \subseteq BOOLEAN

VARIABLES
    is_up,              \* [n]: it is up
    current_shard,      \* [n]: the shard it is on
    roster,             \* [m][n]: the shard m's roster has n on
    declared_failed,    \* [m]: the nodes m takes as failed
    is_matched,         \* [m]: m is up and finds itself in a pair (it follows from the four above; kept to see it begin
                        \* and end)
    confirmed_shard,    \* [m][n]: the shard n, of a lower id, last told m itself that it is on, since m found itself in
                        \* a pair (None: it told m nothing since, or m is in no pair)
    request_progress,   \* [n]: how far it is in the request
    cut_paths,          \* the pairs of nodes {a, b} that no datagram passes between
    shardmate_stopped,  \* a ghost, [m]: a node of m's shard stopped since m found itself in a pair
    left_after_stop,    \* a ghost: the shards that a node with shardmate_stopped left, and that had a node ever since
    stops, restarts, misjudgements, cuts, path_cuts

counts == <<stops, restarts, misjudgements, cuts, path_cuts>>
matching == <<is_matched, confirmed_shard, shardmate_stopped, left_after_stop>>
vars == <<is_up, current_shard, roster, declared_failed, matching, request_progress, cut_paths, counts>>

None == -1
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
HomeShard(n) == n % S
CanReach(a, b) == {a, b} \notin cut_paths
\* what a says comes to b by a third node
CanReachByThird(a, b) == \E x \in Nodes \ {a, b} : is_up[x] /\ CanReach(a, x) /\ CanReach(x, b)

-----------------------------------------------------------------------------
(* What m makes of its roster                                                *)

ShardByRoster(m, n) == IF n = m THEN current_shard[m] ELSE roster[m][n]
\* rule: a node counts for its shard while it is not taken as failed
CountsForItsShard(m, n) == n = m \/ n \notin declared_failed[m]
VacantTo(m) == {q \in Shards : \A n \in Nodes : CountsForItsShard(m, n) => ShardByRoster(m, n) # q}
\* rule: of the nodes of a shard, the one of the lowest id stays
HasLowerId(y, x) == y < x
\* ... as a roster has it
HasLowerIdByRoster(y, x) == y < x
SpareTo(m) == {x \in Nodes : CountsForItsShard(m, x)
                             /\ \E y \in Nodes : y # x /\ CountsForItsShard(m, y) /\ HasLowerIdByRoster(y, x)
                                                /\ ShardByRoster(m, y) = ShardByRoster(m, x)}
\* the order of the pairs, the same for all: any one does
PairOrder(x, q) == ((x + q) % S) * N * S + x * S + q
RECURSIVE MatchedPairs(_, _)
MatchedPairs(nodes, shards) ==
    IF nodes = {} \/ shards = {} THEN {}
    ELSE LET first == CHOOSE pair \in nodes \X shards :
                         \A r \in nodes \X shards : PairOrder(pair[1], pair[2]) <= PairOrder(r[1], r[2])
         IN {first} \cup MatchedPairs(nodes \ {first[1]}, shards \ {first[2]})
\* rule: where m goes: to the shard it is paired with, if any
MovesTo(m) == {pair[2] : pair \in {pair_of_m \in MatchedPairs(SpareTo(m), VacantTo(m)) : pair_of_m[1] = m}}
\* rule: a node leaves its shard on the word of a node of a lower id that is up there: what that node said itself, since
\* this one found itself in a pair
MayMove(m) == \E y \in Nodes : y # m /\ CountsForItsShard(m, y) /\ ShardByRoster(m, y) = current_shard[m]
                               /\ confirmed_shard[m][y] = current_shard[m]

\* (of a step) x is in a pair before and after it, on the same shard
StaysMatched(x) == is_matched[x] /\ is_matched'[x] /\ current_shard'[x] = current_shard[x]
\* rule: a word counts only if x hears it while it is in a pair ...
ConfirmationCounts(x) == StaysMatched(x)
\* rule: ... and only as long as x stays in one: with the next pair it begins anew
KeepsConfirmations(x) == StaysMatched(x)
\* what a step makes of the pairs and the words, once it says all the rest: m heard n itself (None: nobody did), and the
\* nodes of `stopped` stopped
UpdateMatching(m, n, stopped) ==
    /\ is_matched' = [x \in Nodes |-> is_up'[x] /\
                         \* (worked out anew only for a node something of it changed for: TLC takes far less time so)
                         IF is_up[x] /\ roster'[x] = roster[x] /\ declared_failed'[x] = declared_failed[x]
                            /\ current_shard'[x] = current_shard[x]
                         THEN is_matched[x] ELSE MovesTo(x)' # {}]
    /\ confirmed_shard' = [x \in Nodes |-> [y \in Nodes |->
                              IF x = m /\ y = n /\ ConfirmationCounts(x)
                              THEN IF HasLowerId(n, m) THEN current_shard[n] ELSE None
                              ELSE IF KeepsConfirmations(x) THEN confirmed_shard[x][y] ELSE None]]
    /\ shardmate_stopped' = [x \in Nodes |-> KeepsGhosts /\ StaysMatched(x)
                             /\ (shardmate_stopped[x]
                                 \/ \E y \in stopped : y # x /\ current_shard[y] = current_shard[x])]
    /\ left_after_stop' =
           {q \in left_after_stop
                  \cup {current_shard[x] : x \in {y \in Nodes : shardmate_stopped[y] /\ is_up'[y]
                                                                 /\ current_shard'[y] # current_shard[y]}} :
               \E y \in Nodes : is_up'[y] /\ current_shard'[y] = q}
UpdateMatchingHearingNobody == UpdateMatching(None, None, {})

-----------------------------------------------------------------------------
Init ==
    /\ is_up = [n \in Nodes |-> TRUE]
    /\ current_shard \in IF StartsAnywhere THEN [Nodes -> Shards] ELSE {[n \in Nodes |-> HomeShard(n)]}
    /\ roster = [m \in Nodes |-> [n \in Nodes |-> HomeShard(n)]]
    /\ declared_failed = [m \in Nodes |-> {}]
    /\ is_matched = [m \in Nodes |-> MovesTo(m) # {}]
    /\ confirmed_shard = [m \in Nodes |-> [n \in Nodes |-> None]]
    /\ request_progress = [n \in Nodes |-> 0]
    /\ cut_paths = {}
    /\ shardmate_stopped = [m \in Nodes |-> FALSE] /\ left_after_stop = {}
    /\ stops = 0 /\ restarts = 0 /\ misjudgements = 0 /\ cuts = 0 /\ path_cuts = 0

\* m hears n itself: where it is now
HearDirectly(m, n) ==
    /\ m # n /\ is_up[m] /\ is_up[n] /\ CanReach(m, n)
    /\ roster' = [roster EXCEPT ![m][n] = current_shard[n]]
    /\ declared_failed' = [declared_failed EXCEPT ![m] = @ \ {n}]
    /\ UNCHANGED <<is_up, current_shard, request_progress, cut_paths, counts>>
    /\ UpdateMatching(m, n, {})

\* m hears of n, from others: where it is, and that it is up; no word of n's own to m
HearOf(m, n) ==
    /\ m # n /\ is_up[m] /\ is_up[n] /\ (CanReach(m, n) \/ CanReachByThird(n, m))
    /\ roster' = [roster EXCEPT ![m][n] = current_shard[n]]
    /\ declared_failed' = [declared_failed EXCEPT ![m] = @ \ {n}]
    /\ UNCHANGED <<is_up, current_shard, request_progress, cut_paths, counts>>
    /\ UpdateMatchingHearingNobody

\* m takes n as failed: it stopped, or nothing of it comes to m
DeclareFailed(m, n) ==
    /\ m # n /\ is_up[m] /\ n \notin declared_failed[m] /\ (~is_up[n] \/ ~(CanReach(m, n) \/ CanReachByThird(n, m)))
    /\ declared_failed' = [declared_failed EXCEPT ![m] = @ \cup {n}]
    /\ UNCHANGED <<is_up, current_shard, roster, request_progress, cut_paths, counts>>
    /\ UpdateMatchingHearingNobody

\* m goes where its roster sends it, on the word of one that stays
Move(m) ==
    /\ is_up[m] /\ MayMove(m)
    /\ \E q \in MovesTo(m) : current_shard' = [current_shard EXCEPT ![m] = q]
    /\ request_progress' = [request_progress EXCEPT ![m] = 0]
    /\ UNCHANGED <<is_up, roster, declared_failed, cut_paths, counts>>
    /\ UpdateMatchingHearingNobody

\* m goes a step on in the request
AdvanceRequest(m) ==
    /\ is_up[m] /\ request_progress[m] < MaxRequestProgress
    /\ request_progress' = [request_progress EXCEPT ![m] = @ + 1]
    /\ UNCHANGED <<is_up, current_shard, roster, declared_failed, matching, cut_paths, counts>>

Heal ==
    /\ cut_paths # {} /\ cut_paths' = {}
    /\ UNCHANGED <<is_up, current_shard, roster, declared_failed, matching, request_progress, counts>>

-----------------------------------------------------------------------------
(* Faults                                                                    *)

Stop(n) ==
    /\ is_up[n] /\ stops < MaxStops
    /\ is_up' = [is_up EXCEPT ![n] = FALSE]
    /\ roster' = [roster EXCEPT ![n] = [x \in Nodes |-> HomeShard(x)]]
    /\ declared_failed' = [declared_failed EXCEPT ![n] = {}]
    /\ request_progress' = [request_progress EXCEPT ![n] = 0]
    /\ stops' = stops + 1
    /\ UNCHANGED <<current_shard, cut_paths, restarts, misjudgements, cuts, path_cuts>>
    /\ UpdateMatching(None, None, {n})

\* at home, its memory empty: its roster is the layout's
Restart(n) ==
    /\ ~is_up[n] /\ restarts < MaxRestarts
    /\ is_up' = [is_up EXCEPT ![n] = TRUE]
    /\ current_shard' = [current_shard EXCEPT ![n] = HomeShard(n)]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<roster, declared_failed, request_progress, cut_paths, stops, misjudgements, cuts, path_cuts>>
    /\ UpdateMatchingHearingNobody

Misjudge(m, n) ==
    /\ misjudgements < MaxMisjudgements /\ m # n /\ is_up[m] /\ is_up[n] /\ n \notin declared_failed[m]
    /\ declared_failed' = [declared_failed EXCEPT ![m] = @ \cup {n}]
    /\ misjudgements' = misjudgements + 1
    /\ UNCHANGED <<is_up, current_shard, roster, request_progress, cut_paths, stops, restarts, cuts, path_cuts>>
    /\ UpdateMatchingHearingNobody

CutOff(n) ==
    /\ cuts < MaxCuts /\ cut_paths = {} /\ is_up[n]
    /\ cut_paths' = {{n, x} : x \in Nodes \ {n}}
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<is_up, current_shard, roster, declared_failed, matching, request_progress, stops, restarts,
                   misjudgements, path_cuts>>

CutPath(a, b) ==
    /\ path_cuts < MaxPathCuts /\ cut_paths = {} /\ a < b
    /\ cut_paths' = {{a, b}}
    /\ path_cuts' = path_cuts + 1
    /\ UNCHANGED <<is_up, current_shard, roster, declared_failed, matching, request_progress, stops, restarts,
                   misjudgements, cuts>>

-----------------------------------------------------------------------------
AnyMove == \E m \in Nodes : Move(m)
Next ==
    \/ \E m, n \in Nodes : HearDirectly(m, n) \/ HearOf(m, n) \/ DeclareFailed(m, n) \/ Misjudge(m, n)
                           \/ CutPath(m, n)
    \/ AnyMove \/ Heal
    \/ \E n \in Nodes : Stop(n) \/ Restart(n) \/ CutOff(n) \/ AdvanceRequest(n)

\* every node is heard again and again by every other, and one that stopped is taken as failed; a cut heals
Fairness ==
    /\ \A m, n \in Nodes : WF_vars(HearDirectly(m, n)) /\ WF_vars(~is_up[n] /\ DeclareFailed(m, n))
    /\ \A m \in Nodes : WF_vars(Move(m))
    /\ WF_vars(Heal)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_up \in [Nodes -> BOOLEAN] /\ current_shard \in [Nodes -> Shards] /\ roster \in [Nodes -> [Nodes -> Shards]]
    /\ declared_failed \in [Nodes -> SUBSET Nodes] /\ request_progress \in [Nodes -> 0 .. MaxRequestProgress]
    /\ confirmed_shard \in [Nodes -> [Nodes -> Shards \cup {None}]]
    /\ \A pair \in cut_paths : pair \subseteq Nodes /\ Cardinality(pair) = 2
    /\ shardmate_stopped \in [Nodes -> BOOLEAN] /\ left_after_stop \subseteq Shards
    /\ stops \in 0 .. MaxStops /\ restarts \in 0 .. MaxRestarts /\ misjudgements \in 0 .. MaxMisjudgements
    /\ cuts \in 0 .. MaxCuts /\ path_cuts \in 0 .. MaxPathCuts
    /\ \A m \in Nodes : /\ Cardinality(MovesTo(m)) <= 1 /\ m \notin declared_failed[m]
                         /\ is_matched[m] = (is_up[m] /\ MovesTo(m) # {})

\* a node up for each shard, and none besides
Feasible == Cardinality({n \in Nodes : is_up[n]}) >= S
IsServed(q) == \E n \in Nodes : is_up[n] /\ current_shard[n] = q

\* if as many nodes as there are shards stay up from some time on, every shard has a node from some time on
Filled == <>[]Feasible => <>[](\A q \in Shards : IsServed(q))
\* two nodes do not stay on one shard for good while another has none, whether there are nodes for all the shards or not
SpareNodeMovesInTheEnd == []<>~((\E q \in Shards : ~IsServed(q))
                                /\ \E a, b \in Nodes : a # b /\ is_up[a] /\ is_up[b]
                                                       /\ current_shard[a] = current_shard[b])
\* moves come to an end, in any world
MovesEnd == <>[][~AnyMove]_vars
\* (in worlds with no stop) a move leaves no shard without a node
NoMoveVacatesShard == [][\A q \in Shards : IsServed(q) => IsServed(q)']_vars
\* (with KeepsGhosts, in any world) a move leaves a shard without a node only if a node of the shard stopped after the
\* one that goes, or one that left the shard before it, found itself in a pair: never on the word of a node gone by then
NoMoveOnWordBeforeStop == [][stops' = stops => \A q \in Shards : IsServed(q) /\ ~IsServed(q)' =>
                      q \in left_after_stop \/ \E m \in Nodes : is_up[m] /\ current_shard[m] = q
                                                                /\ current_shard'[m] # q /\ shardmate_stopped[m]]_vars

=============================================================================
