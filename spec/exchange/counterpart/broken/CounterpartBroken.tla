-------------------------- MODULE CounterpartBroken ---------------------------
(*****************************************************************************)
(* The broken variants of Counterpart: a configuration of this directory     *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS Counterpart

\* the counterpart by the layout alone: a node of the asking shard asks first the node the layout pairs it with; where
\* that one is not on the asked shard, or the asker is not of the layout, it picks any node there
CounterpartsByLayout(s, askers, providers) ==
    LET LayoutCounterpart(a) == a + (AskingShardCount - s) * NodesPerShard
    IN {f \in [askers -> providers] : \A a \in askers : a \in HomeNodes(s) /\ LayoutCounterpart(a) \in providers
                                                        => f[a] = LayoutCounterpart(a)}
=============================================================================
