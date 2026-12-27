------------------------------- MODULE Numbers --------------------------------
(*****************************************************************************)
(* What several models reckon with, and no rule of any.                      *)
(*****************************************************************************)
EXTENDS Integers

Max(a, b) == IF a > b THEN a ELSE b
Min(a, b) == IF a < b THEN a ELSE b
MaxOf(X) == CHOOSE x \in X : \A y \in X : y <= x
MinOf(X) == CHOOSE x \in X : \A y \in X : x <= y

\* the sum of f over X
RECURSIVE Sum(_, _)
Sum(f, X) == IF X = {} THEN 0 ELSE LET x == CHOOSE y \in X : TRUE IN f[x] + Sum(f, X \ {x})

\* of the nodes 0 .. count - 1 in a ring, the one after `after` that is not `except`
NextInRingExcept(count, except, after) ==
    IF (after + 1) % count = except THEN (after + 2) % count ELSE (after + 1) % count
=============================================================================
