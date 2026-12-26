---------------------------- MODULE PairingBroken ----------------------------
(***************************************************************************)
(* Pairing's broken variants: a configuration of this directory swaps one  *)
(* in ("Op <- Other"). Each must fail the property its configuration       *)
(* names.                                                                  *)
(***************************************************************************)
EXTENDS Pairing

\* the partner by the layout alone: a node of the asking shard asks first the node the layout pairs it with; where that
\* one is not on the asked shard, or the asker is not of the layout, it picks any node there
PairingsByLayout(s, A, B) ==
    LET Its(a) == a + (ASKING - s) * K IN {f \in [A -> B] : \A a \in A : a \in Home(s) /\ Its(a) \in B => f[a] = Its(a)}
=============================================================================
