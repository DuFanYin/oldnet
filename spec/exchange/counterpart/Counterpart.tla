----------------------------- MODULE Counterpart ------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - of the nodes that hold a value, which one is asked first: the k-th of   *)
(*   the nodes on a shard asks the (k mod m)-th of the m that hold it,       *)
(*   both as they stand on their shards now                                  *)
(* In worlds of: every way to place up to fourteen nodes: shards of three    *)
(* nodes by the layout, one or three that ask and one that is asked, one     *)
(* or two spare nodes.                                                       *)
(* Checked: two worlds to the end, the largest of 13,377 distinct states;    *)
(* one broken rule, caught. All of it takes less than a minute on eight      *)
(* CPUs, four at a time (../../expected.tsv).                                *)
(*                                                                           *)
(* Whom a node asks first for a value that the nodes of another shard hold:  *)
(* its counterpart. Fetch checks how a node takes a value of whomever it     *)
(* asks; the counterpart only orders the asks, so no property of Fetch's     *)
(* tells one pairing from another. What the pairing is for is the uplinks of *)
(* the nodes asked: every node of a shard asks the nodes of the shard before *)
(* it for the same values at once, and if several of them ask the same node  *)
(* first while another node of that shard is asked by none, the one sends    *)
(* the values several times over and the other idles, for as long as the     *)
(* nodes stay where they are.                                                *)
(*                                                                           *)
(* The rule: a node that is k-th of the nodes now on its shard asks first    *)
(* the (k mod m)-th of the m nodes now on the shard it asks, by id, as the   *)
(* roster says who is on which shard (taking out those it takes as failed).  *)
(* Every asker works it out alone, and alike as long as their rosters agree; *)
(* with all nodes at home it is the layout's pairing. This module checks,    *)
(* for every way the nodes may have been moved, that then no node of the     *)
(* asked shard is the counterpart of more nodes of one asking shard than its *)
(* share (the askers over the nodes asked, rounded up). Of several shards    *)
(* that ask for one value (a partial sum of an all-reduce, or of a handoff)  *)
(* it says nothing: BalancedOverShards, which does, does not hold.           *)
(*                                                                           *)
(* The order within a shard: the implementation puts the nodes whose home    *)
(* the shard is first and those moved there after, each by id; this module   *)
(* orders by id alone. The bound checked below holds for any order that all  *)
(* askers share: it uses only that the k-th asker takes the (k mod m)-th.    *)
(*                                                                           *)
(* One state a placement: no time and no datagrams. Where the rosters do not *)
(* agree the pairings differ, which costs time and nothing else (the         *)
(* counterpart is no more than the first one asked); that is not modelled.   *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    NodesPerShard,     \* the nodes a shard has by the layout: those of the s-th asking shard are s * NodesPerShard .. s
                       \* * NodesPerShard + NodesPerShard - 1, those of the asked one, the last, come after them
    AskingShardCount,  \* the shards that ask, 0 .. AskingShardCount - 1
    SpareNodeCount     \* the nodes of no shard by the layout, after all those, any of which may be sent to any shard

ASSUME {NodesPerShard, AskingShardCount} \subseteq Nat \ {0} /\ SpareNodeCount \in Nat

AskingShards == 0 .. AskingShardCount - 1
HomeNodes(s) == s * NodesPerShard .. s * NodesPerShard + NodesPerShard - 1
SpareNodes == (AskingShardCount + 1) * NodesPerShard .. (AskingShardCount + 1) * NodesPerShard + SpareNodeCount - 1
LayoutNodes == UNION {HomeNodes(s) : s \in 0 .. AskingShardCount}

VARIABLES
    nodes_on,     \* [s]: the nodes now on asking shard s
    asked_nodes,  \* asked: the nodes now on the asked shard
    counterpart   \* [s][a]: the node of the asked shard that a, on asking shard s, asks first

vars == <<nodes_on, asked_nodes, counterpart>>

\* the i-th of a set of ids, from 0, in their order
Nth(X, i) == CHOOSE x \in X : Cardinality({y \in X : y < x}) = i
\* x's place among X, from 0
IndexIn(X, x) == Cardinality({y \in X : y < x})

\* rule: the counterparts of the askers, those on asking shard s, among the providers, those on the asked one: a set,
\* each of it one way of pairing them
Counterparts(s, askers, providers) == {[a \in askers |-> Nth(providers, IndexIn(askers, a) % Cardinality(providers))]}

\* some of the layout's nodes are gone, and each spare is on a shard or on none (AskingShardCount + 1)
Init ==
    \E remaining \in SUBSET LayoutNodes, sent_to \in [SpareNodes -> 0 .. AskingShardCount + 1] :
        LET OnShard(s) == (remaining \cap HomeNodes(s)) \cup {x \in SpareNodes : sent_to[x] = s}
        IN /\ \A s \in 0 .. AskingShardCount : OnShard(s) # {}
           /\ nodes_on = [s \in AskingShards |-> OnShard(s)]
           /\ asked_nodes = OnShard(AskingShardCount)
           /\ counterpart \in {f \in [AskingShards
                                         -> UNION {Counterparts(s, OnShard(s),
                                                                OnShard(AskingShardCount)) : s \in AskingShards}] :
                               \A s \in AskingShards : f[s] \in Counterparts(s, OnShard(s), OnShard(AskingShardCount))}

\* one placement a behaviour: nothing changes
Spec == Init /\ [][UNCHANGED vars]_vars

-----------------------------------------------------------------------------
\* every asker's counterpart is on the asked shard
TypeOK == \A s \in AskingShards : counterpart[s] \in [nodes_on[s] -> asked_nodes]

\* no node of the asked shard is the counterpart of more nodes of an asking shard than its share
Balanced == \A s \in AskingShards, b \in asked_nodes :
               Cardinality({a \in nodes_on[s] : counterpart[s][a] = b}) * Cardinality(asked_nodes)
                   < Cardinality(nodes_on[s]) + Cardinality(asked_nodes)

\* ... nor of all the shards that ask. The rule does not see to this: the first of each asking shard asks the first of
\* the asked one, however few they are on theirs
Askers == UNION {{<<s, a>> : a \in nodes_on[s]} : s \in AskingShards}
BalancedOverShards ==
    \A b \in asked_nodes : Cardinality({x \in Askers : counterpart[x[1]][x[2]] = b}) * Cardinality(asked_nodes)
                               < Cardinality(Askers) + Cardinality(asked_nodes)
=============================================================================
