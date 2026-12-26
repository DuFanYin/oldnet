------------------------------ MODULE Pairing ------------------------------
(***************************************************************************)
(* Whom a node asks first for a value that the nodes of another shard      *)
(* hold: its partner. Taking checks how a node takes a value of whomever   *)
(* it asks; the partner only orders the asks, so no property of Taking's   *)
(* tells one pairing from another. What the pairing is for is the givers'  *)
(* uplinks: every node of a shard asks the nodes of the shard before it    *)
(* for the same values at once, and if several of them ask the same node   *)
(* first while another node of that shard is asked by none, the one sends  *)
(* the values several times over and the other idles, for as long as the   *)
(* nodes stay where they are.                                              *)
(*                                                                         *)
(* The rule: a node that is k-th of the nodes now on its shard asks first  *)
(* the (k mod m)-th of the m nodes now on the shard it asks, by id, as the *)
(* roster says who is on which shard (taking out those it takes as         *)
(* absent). Every asker works it out alone, and alike as long as their     *)
(* rosters agree; with all nodes at home it is the layout's pairing. This  *)
(* module checks, for every way the nodes may have been moved, that then   *)
(* no node of the asked shard is the partner of more nodes of one asking   *)
(* shard than its share (the askers over the nodes asked, rounded up).     *)
(* Of several shards that ask for one value (a part of an all-reduce, or   *)
(* of a handoff) it says nothing: Shared, which does, does not hold.       *)
(*                                                                         *)
(* One state a placement: no time and no datagrams. Where the rosters do   *)
(* not agree the pairings differ, which costs time and nothing else (the   *)
(* partner is no more than the first one asked); that is not modelled.     *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    K,        \* the nodes a shard has by the layout: those of the s-th asking shard are s * K .. s * K + K - 1, those of
              \* the asked one, the last, come after them
    ASKING,   \* the shards that ask, 0 .. ASKING - 1
    SPARES    \* the nodes of no shard by the layout, after all those, any of which may be sent to any shard

Asking == 0 .. ASKING - 1
Home(s) == s * K .. s * K + K - 1
Spare == (ASKING + 1) * K .. (ASKING + 1) * K + SPARES - 1
AtHome == UNION {Home(s) : s \in 0 .. ASKING}

VARIABLES
    on,       \* on[s]: the nodes now on asking shard s
    asked,    \* asked: the nodes now on the asked shard
    partner   \* partner[s][a]: the node of the asked shard that a, on asking shard s, asks first

vars == <<on, asked, partner>>

\* the i-th of a set of ids, from 0, in their order
Nth(X, i) == CHOOSE x \in X : Cardinality({y \in X : y < x}) = i
\* x's place among X, from 0
Rank(X, x) == Cardinality({y \in X : y < x})

\* rule: the partners every node of A, those on asking shard s, takes among B, one way of pairing each
Pairings(s, A, B) == {[a \in A |-> Nth(B, Rank(A, a) % Cardinality(B))]}

\* some of the layout's nodes are gone, and each spare is on a shard or on none (ASKING + 1)
Init ==
    \E here \in SUBSET AtHome, sent \in [Spare -> 0 .. ASKING + 1] :
        LET Now(s) == (here \cap Home(s)) \cup {x \in Spare : sent[x] = s}
        IN /\ \A s \in 0 .. ASKING : Now(s) # {}
           /\ on = [s \in Asking |-> Now(s)]
           /\ asked = Now(ASKING)
           /\ partner \in {f \in [Asking -> UNION {Pairings(s, Now(s), Now(ASKING)) : s \in Asking}] :
                               \A s \in Asking : f[s] \in Pairings(s, Now(s), Now(ASKING))}

\* one placement a behaviour: nothing changes
Spec == Init /\ [][UNCHANGED vars]_vars

-----------------------------------------------------------------------------
\* every asker's partner is on the asked shard
TypeOK == \A s \in Asking : partner[s] \in [on[s] -> asked]

\* no node of the asked shard is the partner of more nodes of an asking shard than its share
Balanced == \A s \in Asking, b \in asked : Cardinality({a \in on[s] : partner[s][a] = b}) * Cardinality(asked)
                                               < Cardinality(on[s]) + Cardinality(asked)

\* ... nor of all the shards that ask. The rule does not see to this: the first of each asking shard asks the first of the
\* asked one, however few they are on theirs
Askers == UNION {{<<s, a>> : a \in on[s]} : s \in Asking}
Shared == \A b \in asked : Cardinality({x \in Askers : partner[x[1]][x[2]] = b}) * Cardinality(asked)
                               < Cardinality(Askers) + Cardinality(asked)
=============================================================================
