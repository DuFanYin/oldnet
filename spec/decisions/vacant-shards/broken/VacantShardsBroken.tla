-------------------------- MODULE VacantShardsBroken --------------------------
(*****************************************************************************)
(* The broken variants of VacantShards: a configuration of this directory    *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS VacantShards

\* a node leaves by what its roster has, though the node of the lower id said nothing to it: it may be the layout's
MayMoveByRoster(m) ==
    \E y \in Nodes : y # m /\ HasLowerIdByRoster(y, m) /\ CountsForItsShard(m, y) /\ roster[m][y] = current_shard[m]
\* a word counts whenever it was said: the last a node said itself, however long ago
ConfirmationAlwaysCounts(x) == TRUE
KeepsConfirmationsWhileRunning(x) == is_running'[x]
\* the node that is further in the request stays, and a node of its shard goes that was behind it when it heard it
HasMoreProgress(y, x) == request_progress[y] > request_progress[x]
IsAnotherNode(y, x) == y # x
\* a shard is vacant when the roster has no node there, running or not
AlwaysCountsForItsShard(m, n) == TRUE
\* (no broken rule: what the network's premise is for) a cut never heals; each node still comes to hear of every other,
\* of itself or by a third
FairnessWithoutHealing ==
    /\ \A m, n \in Nodes : WF_vars(HearDirectly(m, n)) /\ WF_vars(HearOf(m, n))
                           /\ WF_vars(~is_running[n] /\ DeclareFailed(m, n))
    /\ \A m \in Nodes : WF_vars(Move(m))
NextWithoutHealing == Next /\ (cut_paths # {} => cut_paths' # {})
SpecWithoutHealing == Init /\ [][NextWithoutHealing]_vars /\ FairnessWithoutHealing
\* (no broken rule: what the order is for) a spare node goes to any vacant shard
MovesToAnyVacant(m) == IF m \in SpareTo(m) THEN VacantTo(m) ELSE {}
=============================================================================
