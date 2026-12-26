------------------------------- MODULE Search -------------------------------
(***************************************************************************)
(* The search in turn: how a value that no node is known to hold is asked  *)
(* of its candidates, one after another. Written here once; Taking,        *)
(* Reading, Turns and Awaiting take it from here.                          *)
(*                                                                         *)
(* A turn is a value's: it goes on from the node that value was asked of   *)
(* last. A candidate that does not answer is passed over, but for fewer    *)
(* than SKIPS of that value's turns running: then it is asked all the      *)
(* same, so that one taken as not answering by mistake is found again. How *)
(* many turns passed a candidate over is the value's too, and only the     *)
(* turn writes it: counted up as the turn goes by the candidate, begun     *)
(* again when the value is asked of it. Whether a node answers is the      *)
(* node's, and an answer changes that and nothing of the count (Turns      *)
(* shows what goes wrong otherwise with several values).                   *)
(***************************************************************************)
EXTENDS Integers

CONSTANTS
    N,        \* the nodes: 0 .. N - 1
    SKIPS     \* a candidate that does not answer is passed over at most SKIPS of a value's turns running

\* how many places after node `from` x is, in the nodes' order (`from` itself: a whole turn; from none, -1: the first
\* node is one place on)
TurnDist(from, x) == ((x - from - 1 + N) % N) + 1
\* the candidates of C that a turn going on from `from` goes by before it comes to x
TurnPassed(C, from, x) == {b \in C : b # x /\ TurnDist(from, b) < TurnDist(from, x)}
\* x is the next to ask: each candidate before it does not answer, and has been passed over fewer than SKIPS turns
TurnNext(C, from, x, quiet, skipped) == \A b \in TurnPassed(C, from, x) : quiet[b] /\ skipped[b] < SKIPS
\* the counts once x is asked
TurnCounted(C, from, x, skipped) ==
    [b \in DOMAIN skipped |-> IF b \in TurnPassed(C, from, x) THEN skipped[b] + 1 ELSE IF b = x THEN 0 ELSE skipped[b]]
=============================================================================
