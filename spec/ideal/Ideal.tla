------------------------------ MODULE Ideal ------------------------------
(* What the client of one request may ever observe, with no mechanism in *)
(* it: the tokens it collects are, in order, the tokens of the request    *)
(* computed in one place, and it collects all of them.                    *)
(*                                                                        *)
(* `delivered` is how many tokens the client has. Every token it has is   *)
(* the reference token of its step, so the only state is the count; a     *)
(* specification whose client could hold a wrong token cannot refine      *)
(* this one, because its `good` flag (below) would be FALSE somewhere.    *)
(*                                                                        *)
(* Liveness is conditional: the request is answered if, from some point   *)
(* on, the world stays feasible (no more faults, enough nodes up, every   *)
(* shard stored somewhere). The implementation's spec supplies that       *)
(* condition as the state predicate `Feasible`.                           *)
EXTENDS Naturals

CONSTANT L            \* tokens the request asks for

VARIABLES delivered,  \* tokens the client holds
          good        \* every token it holds equals the reference

vars == <<delivered, good>>

Init == /\ delivered = 0
        /\ good = TRUE

Deliver == /\ delivered < L
           /\ delivered' = delivered + 1
           /\ good' = TRUE

Next == Deliver

\* Safety part: tokens only grow one at a time and are always right.
SafeSpec == Init /\ [][Next]_vars

\* The whole thing, given the condition: once the world is feasible for
\* good, every token arrives.
Answered == <>(delivered = L)

TypeOK == /\ delivered \in 0..L
          /\ good = TRUE
===========================================================================
