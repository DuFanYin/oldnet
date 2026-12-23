------------------------------ MODULE Ideal ------------------------------
(* What the requester of one request may ever observe, with no mechanism  *)
(* in it: the tokens it gets are, in order, the tokens of the request     *)
(* computed in one place, and it gets all of them.                        *)
(*                                                                        *)
(* `delivered` is how many tokens the requester has. Every token it has   *)
(* is the reference token of its step, so the only state is the count; a  *)
(* specification whose requester could get a wrong token cannot refine    *)
(* this one, because its `correct` flag (below) would be FALSE somewhere. *)
(*                                                                        *)
(* Liveness is conditional: the request is answered if, from some point   *)
(* on, the world stays feasible (no more faults, enough nodes up, every   *)
(* shard stored somewhere). The implementation's spec supplies that       *)
(* condition as the state predicate `Feasible`.                           *)
EXTENDS Naturals

CONSTANT L            \* tokens the request asks for

VARIABLES delivered,  \* tokens the requester holds
          correct        \* every token it holds equals the reference

vars == <<delivered, correct>>

Init == /\ delivered = 0
        /\ correct = TRUE

Deliver == /\ delivered < L
           /\ delivered' = delivered + 1
           /\ correct' = TRUE

Next == Deliver

\* Safety part: tokens only grow one at a time and are always right.
SafeSpec == Init /\ [][Next]_vars

\* The whole thing, given the condition: once the world is feasible for
\* correct, every token arrives.
Answered == <>(delivered = L)

TypeOK == /\ delivered \in 0..L
          /\ correct = TRUE
===========================================================================
