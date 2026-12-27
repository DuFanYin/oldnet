----------------------------- MODULE ShardStorage -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - a node says all the weights its storage holds, not only those of its    *)
(*   shard                                                                   *)
(* - a node newly on a shard pulls its weights of whoever says it holds      *)
(*   them, wherever that one is                                              *)
(* - that a shard has no node is concluded only when every node the roster   *)
(*   has there is taken as failed                                            *)
(* - that every shard's weights are in a storage somewhere, with as many     *)
(*   nodes up as there are shards, is enough                                 *)
(* In worlds of: three or four nodes, two or three shards; up to two stops,  *)
(* one restart, two storages emptied, one node taken as failed by mistake.   *)
(* Checked: three worlds to the end, the largest of 91,461 distinct          *)
(* states; four broken rules, each caught. All of it takes less than a       *)
(* minute on eight CPUs, four at a time (../../expected.tsv).                *)
(*                                                                           *)
(* Which shards' weights the nodes' storages hold, and what goes by it:      *)
(* which node goes to a shard no node is on, and of whom a node pulls the    *)
(* weights it lacks. There is no request here. LogReplayPartialView has the  *)
(* request, and takes for granted what is checked here: a node on a shard    *)
(* comes to have its weights.                                                *)
(*                                                                           *)
(* A storage outlives its node's stop, and is lost when it is emptied.       *)
(* What it holds is its node's own to say, the whole of it, and every node   *)
(* comes to hear it (Listed). The last copy of a shard's weights may be in   *)
(* the storage of a node that pulled them and left the shard since: who      *)
(* lacks them asks whoever says it holds them, wherever that one is.         *)
(*                                                                           *)
(* A node that can be spared goes by itself to a shard no believed node is   *)
(* on: of the pairs of such a node and such a shard, taken in one order, the *)
(* one it is in says where (../vacant-shards/, which has each node judge by  *)
(* a roster of its own). First in that order come the pairs where the node   *)
(* has the shard's weights in its storage already, then those that leave a   *)
(* node with its own shard's weights behind. It does not ask whether the     *)
(* world is feasible: a move in vain costs the move, and there are finitely  *)
(* many.                                                                     *)
(*                                                                           *)
(* What a node says is heard some time after it is so, and at once by all. A *)
(* shard's weights come whole, once a node that is up and holds them can be  *)
(* asked (Fetched).                                                          *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,                      \* nodes; node n's home shard is n % S
    S,                      \* shards
    MaxStops, MaxRestarts,  \* at most MaxStops stops, at most MaxRestarts restarts
    MaxWipes,               \* at most MaxWipes storages emptied
    MaxMisjudgements        \* at most MaxMisjudgements misjudgements: a node that is up is taken as failed

ASSUME /\ {N, S} \subseteq Nat \ {0} /\ N >= S  \* every shard is the home of a node
       /\ {MaxStops, MaxRestarts, MaxWipes, MaxMisjudgements} \subseteq Nat

VARIABLES
    is_up,          \* [n]: it is up
    current_shard,  \* [n]: the shard it is on
    stored_shards,  \* [n]: the shards whose weights its storage holds
    heard_report,   \* [n]: what n was last heard to say of itself (NoReport: it is taken as failed)
    stops, restarts, wipes, misjudgements

counts == <<stops, restarts, wipes, misjudgements>>
vars == <<is_up, current_shard, stored_shards, heard_report, counts>>

None == -1
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
HomeShard(n) == n % S

\* what n says its storage holds: all of it
ReportedShards(n) == stored_shards[n]
ReportOf(n) == [is_up |-> TRUE, shard |-> current_shard[n], stored_shards |-> ReportedShards(n)]
NoReport == [is_up |-> FALSE, shard |-> None, stored_shards |-> {}]
IsBelievedUp(n) == heard_report[n].is_up
\* what n's storage holds, as the others take it: as n last said
HeardStoredShards(n) == heard_report[n].stored_shards

-----------------------------------------------------------------------------
\* each node on its home shard, its storage holding that one and any others it pulled before
Init ==
    /\ is_up = [n \in Nodes |-> TRUE]
    /\ current_shard = [n \in Nodes |-> HomeShard(n)]
    /\ stored_shards \in {f \in [Nodes -> SUBSET Shards] : \A n \in Nodes : HomeShard(n) \in f[n]}
    /\ heard_report = [n \in Nodes |-> ReportOf(n)]
    /\ stops = 0 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0

\* n's word is heard, as it is now
HearReport(n) ==
    /\ is_up[n] /\ heard_report[n] # ReportOf(n)
    /\ heard_report' = [heard_report EXCEPT ![n] = ReportOf(n)]
    /\ UNCHANGED <<is_up, current_shard, stored_shards, counts>>

\* the only timeout: a node that is down is taken as failed
DeclareFailed(n) ==
    /\ ~is_up[n] /\ IsBelievedUp(n)
    /\ heard_report' = [heard_report EXCEPT ![n] = NoReport]
    /\ UNCHANGED <<is_up, current_shard, stored_shards, counts>>

-----------------------------------------------------------------------------
(* A node whose storage lacks its shard's weights                            *)

LacksWeights(n) == is_up[n] /\ current_shard[n] \notin stored_shards[n]

\* a node says it holds them, is up and does: they come into n's storage, and are loaded from there
PullWeights(n) ==
    /\ LacksWeights(n)
    /\ \E m \in Nodes \ {n} : current_shard[n] \in HeardStoredShards(m) /\ is_up[m]
                              /\ current_shard[n] \in stored_shards[m]
    /\ stored_shards' = [stored_shards EXCEPT ![n] = @ \cup {current_shard[n]}]
    /\ UNCHANGED <<is_up, current_shard, heard_report, counts>>

-----------------------------------------------------------------------------
(* A shard no node is on                                                     *)

\* n, on shard q, can be spared: a node of a lower id is on q, as it last said
CanBeSpared(n, q) == \E m \in Nodes : m < n /\ heard_report[m].shard = q

SpareNodes == {n \in Nodes : IsBelievedUp(n) /\ CanBeSpared(n, heard_report[n].shard)}
SeeminglyVacantShards == {q \in Shards : \A n \in Nodes : heard_report[n].shard # q}
\* the order of the pairs, by what is heard: the shard's weights in the node's storage first; then one left behind on
\* its shard that has that shard's; then any order that is the same for all
PairOrder(n, q) == (IF q \in HeardStoredShards(n) THEN 0 ELSE 1000)
                   + (IF \E m \in Nodes \ {n} : heard_report[m].shard = heard_report[n].shard
                                                /\ heard_report[n].shard \in HeardStoredShards(m) THEN 0 ELSE 500)
                   + ((n + q) % S) * N * S + n * S + q
RECURSIVE MatchedPairs(_, _)
MatchedPairs(nodes, shards) ==
    IF nodes = {} \/ shards = {} THEN {}
    ELSE LET first == CHOOSE pair \in nodes \X shards :
                         \A r \in nodes \X shards : PairOrder(pair[1], pair[2]) <= PairOrder(r[1], r[2])
         IN {first} \cup MatchedPairs(nodes \ {first[1]}, shards \ {first[2]})

\* a node of a lower id, asked by n, answers that it is on n's shard: so it is up. (That one that answered may stop
\* before n goes is ../vacant-shards/'s, where a word and the move are two steps.)
IsConfirmed(n) == \E m \in Nodes : m < n /\ heard_report[m].shard = current_shard[n] /\ is_up[m]
                                   /\ current_shard[m] = current_shard[n]

\* n finds itself paired with q, and goes there on such an answer
FillVacantShard(n, q) ==
    /\ is_up[n] /\ current_shard[n] # q /\ IsConfirmed(n)
    /\ <<n, q>> \in MatchedPairs(SpareNodes, SeeminglyVacantShards)
    /\ current_shard' = [current_shard EXCEPT ![n] = q]
    /\ UNCHANGED <<is_up, stored_shards, heard_report, counts>>

-----------------------------------------------------------------------------
(* Faults                                                                    *)

Stop(n) ==
    /\ is_up[n] /\ stops < MaxStops
    /\ is_up' = [is_up EXCEPT ![n] = FALSE]
    /\ stops' = stops + 1
    /\ UNCHANGED <<current_shard, stored_shards, heard_report, restarts, wipes, misjudgements>>

\* on its home shard; its storage as it was
Restart(n) ==
    /\ ~is_up[n] /\ restarts < MaxRestarts
    /\ is_up' = [is_up EXCEPT ![n] = TRUE]
    /\ current_shard' = [current_shard EXCEPT ![n] = HomeShard(n)]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<stored_shards, heard_report, stops, wipes, misjudgements>>

\* a storage is emptied, its node up or down
Wipe(n) ==
    /\ stored_shards[n] # {} /\ wipes < MaxWipes
    /\ stored_shards' = [stored_shards EXCEPT ![n] = {}]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<is_up, current_shard, heard_report, stops, restarts, misjudgements>>

\* a node that is up is taken as failed, until it is heard again
Misjudge(n) ==
    /\ is_up[n] /\ IsBelievedUp(n) /\ misjudgements < MaxMisjudgements
    /\ heard_report' = [heard_report EXCEPT ![n] = NoReport]
    /\ misjudgements' = misjudgements + 1
    /\ UNCHANGED <<is_up, current_shard, stored_shards, stops, restarts, wipes>>

-----------------------------------------------------------------------------
AnyMove == \E n \in Nodes, q \in Shards : FillVacantShard(n, q)

Next ==
    \/ \E n \in Nodes : \/ HearReport(n) \/ DeclareFailed(n) \/ PullWeights(n)
                        \/ Stop(n) \/ Restart(n) \/ Wipe(n) \/ Misjudge(n)
    \/ AnyMove

\* every act of the protocol's, and the timeout, is taken when it goes on being possible
Fairness ==
    /\ \A n \in Nodes : /\ WF_vars(HearReport(n)) /\ WF_vars(DeclareFailed(n)) /\ WF_vars(PullWeights(n))
                        /\ WF_vars(\E q \in Shards : FillVacantShard(n, q))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_up \in [Nodes -> BOOLEAN] /\ current_shard \in [Nodes -> Shards] /\ stored_shards \in [Nodes -> SUBSET Shards]
    /\ heard_report \in [Nodes -> [is_up : {TRUE}, shard : Shards, stored_shards : SUBSET Shards] \cup {NoReport}]
    /\ stops \in 0 .. MaxStops /\ restarts \in 0 .. MaxRestarts /\ wipes \in 0 .. MaxWipes
    /\ misjudgements \in 0 .. MaxMisjudgements

\* a node up for each shard, and each shard's weights in the storage of a node that is up
Feasible ==
    /\ Cardinality({n \in Nodes : is_up[n]}) >= S
    /\ \A q \in Shards : \E n \in Nodes : is_up[n] /\ q \in stored_shards[n]

\* each shard has a node on it that is up and has its weights
AllServed == \A q \in Shards : \E n \in Nodes : is_up[n] /\ current_shard[n] = q /\ q \in stored_shards[n]

\* if the world stays feasible from some time on, every shard is served from some time on
ServedInTheEnd == <>[]Feasible => <>[]AllServed

\* there are finitely many moves, in any world: what a move in vain costs is one move
MovesEnd == <>[][~AnyMove]_vars

=============================================================================
