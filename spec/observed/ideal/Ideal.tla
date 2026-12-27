-------------------------------- MODULE Ideal ---------------------------------
(* What the requester of one request may ever observe, with no mechanism     *)
(* in it: the tokens it gets are, in order, the tokens of the request        *)
(* computed in one place, and it gets all of them.                           *)
(*                                                                           *)
(* `delivered` is how many tokens the requester has. Every token it has      *)
(* is the reference token of its step, so the only state is the count; a     *)
(* specification whose requester could get a wrong token cannot refine       *)
(* this one, because its `correct` flag (below) would be FALSE somewhere.    *)
(*                                                                           *)
(* That every token comes (AllDelivered) is asked under a condition, which   *)
(* whoever refines this module says. It has no worlds of its own:            *)
(* RequestQueue is held against it, request by request                       *)
(* (../../decisions/request-queue/, IdealSafe and IdealLive).                *)
EXTENDS Naturals

CONSTANT TokenCount      \* tokens the request asks for

VARIABLES delivered,  \* tokens the requester holds
          correct      \* every token it holds equals the reference

vars == <<delivered, correct>>

Init == /\ delivered = 0
        /\ correct = TRUE

DeliverToken == /\ delivered < TokenCount
                /\ delivered' = delivered + 1
                /\ correct' = TRUE

Next == DeliverToken

\* Safety part: tokens only grow one at a time and are always right.
SafeSpec == Init /\ [][Next]_vars

\* every token comes in the end (under the condition above)
AllDelivered == <>(delivered = TokenCount)

TypeOK == /\ delivered \in 0..TokenCount
          /\ correct = TRUE
===========================================================================
