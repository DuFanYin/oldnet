---------------------------- MODULE FillingBroken ----------------------------
(***************************************************************************)
(* Filling's broken variants: a configuration of this directory swaps one  *)
(* in ("Op <- Other"). Each must fail the property its configuration       *)
(* names.                                                                  *)
(***************************************************************************)
EXTENDS Filling

\* a node leaves by what its roster has, though the node of the lower id said nothing to it: it may be the layout's
MayGoByRoster(m) == \E y \in Nodes : y # m /\ Before(y, m) /\ There(m, y) /\ ros[m][y] = shard[m]
\* a word counts whenever it was said: the last a node said itself, however long ago
CountsAlways(x) == TRUE
KeepsWhileUp(x) == up'[x]
\* the node that is further in the request stays, and a node of its shard goes that was behind it when it heard it
Further(y, x) == far[y] > far[x]
Another(y, x) == y # x
\* a shard is empty when the roster has no node there, up or not
ThereByRoster(m, n) == TRUE
\* (no broken rule: what the network's premise is for) a cut never heals; each node still comes to hear of every other, of
\* itself or by a third
HealsNever ==
    /\ \A m, n \in Nodes : WF_vars(Hear(m, n)) /\ WF_vars(HearOf(m, n)) /\ WF_vars(~up[n] /\ TakeAbsent(m, n))
    /\ \A m \in Nodes : WF_vars(Go(m))
NextUnhealed == Next /\ (cut # {} => cut' # {})
SpecUnhealed == Init /\ [][NextUnhealed]_vars /\ HealsNever
\* (no broken rule: what the order is for) a spare node goes to any empty shard
GoesAnywhere(m) == IF m \in SpareTo(m) THEN EmptyTo(m) ELSE {}
=============================================================================
