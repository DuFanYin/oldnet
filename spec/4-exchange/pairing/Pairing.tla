------------------------------ MODULE Pairing ------------------------------
(***************************************************************************)
(* Whom a node asks first for a value that the nodes of another shard      *)
(* hold: its partner. Taking checks how a node takes a value of whomever   *)
(* it asks; the partner only orders the asks, so no property of Taking's   *)
(* tells one pairing from another. What the pairing is for is the givers'  *)
(* uplinks: every node of a shard asks the nodes of the shard before it    *)
(* for the same values at once, and if several of them ask the same node   *)
(* first while another node of that shard is asked by none, the one sends  *)
(* the values several times over and the other idles, for as long as the  *)
(* nodes stay where they are.                                              *)
(*                                                                         *)
(* The rule: a node that is k-th of the nodes now on its shard asks first  *)
(* the (k mod m)-th of the m nodes now on the shard it asks, by id, as the *)
(* roster says who is on which shard (taking out those it takes as         *)
(* absent). Every asker works it out alone, and alike as long as their     *)
(* rosters agree; with all nodes at home it is the layout's pairing. This  *)
(* module checks, for every way the nodes may have been moved, that then   *)
(* no node of the asked shard is the partner of more askers than its share *)
(* (the askers over the nodes asked, rounded up).                          *)
(*                                                                         *)
(* One state a placement: no time and no datagrams. Where the rosters do   *)
(* not agree the pairings differ, which costs time and nothing else (the   *)
(* partner is no more than the first one asked); that is not modelled.     *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    K,        \* the nodes a shard has by the layout: those of the asking shard are 0 .. K - 1, of the asked K .. 2K - 1
    SPARES    \* the nodes of no shard by the layout, 2K .. 2K + SPARES - 1, any of which may be sent to either shard

HomeA == 0 .. K - 1
HomeB == K .. 2 * K - 1
Spare == 2 * K .. 2 * K + SPARES - 1

VARIABLES
    on,       \* on: the nodes now on the asking shard
    asked,    \* asked: the nodes now on the asked shard
    partner   \* partner[a]: the node of the asked shard that a asks first

vars == <<on, asked, partner>>

\* the i-th of a set of ids, from 0, in their order
Nth(X, i) == CHOOSE x \in X : Cardinality({y \in X : y < x}) = i
\* x's place among X, from 0
Rank(X, x) == Cardinality({y \in X : y < x})

\* rule: the partners every node of `on` takes, one way of pairing each
Pairings(A, B) == {[a \in A |-> Nth(B, Rank(A, a) % Cardinality(B))]}

Init ==
    /\ on \in (SUBSET (HomeA \cup Spare)) \ {{}}
    /\ asked \in (SUBSET (HomeB \cup Spare)) \ {{}}
    /\ on \cap asked = {}
    /\ partner \in Pairings(on, asked)

\* one placement a behaviour: nothing changes
Spec == Init /\ [][UNCHANGED vars]_vars

-----------------------------------------------------------------------------
\* every asker's partner is on the asked shard
TypeOK == partner \in [on -> asked]

\* no node of the asked shard is the partner of more askers than its share
Balanced == \A b \in asked : Cardinality({a \in on : partner[a] = b}) * Cardinality(asked)
                                 < Cardinality(on) + Cardinality(asked)
=============================================================================
