-------------------------- MODULE IntegratedBroken --------------------------
(***************************************************************************)
(* Integrated's broken variants: each breaks one rule, and a configuration *)
(* of this directory swaps it in ("Op <- Other") on a world. Each must be  *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Integrated

\* an answer older than the question is taken: j's answers stand while its attempt and shard stay, though it has
\* moved on since it asked (with Clamp <- ClampNone: how far the answerer was, as it answered)
QuestionOlder(w, j) == IF Key(w, j) = <<>> THEN <<>> ELSE <<w.attempt[j], w.shard[j]>>
SameQuestionOlder(w, j, k) == k # <<>> /\ k[1] = w.attempt[j] /\ k[2] = w.shard[j]
ClampNone(a, c) == a

\* an answer of an earlier attempt is taken as of j's
AnsAttemptAny(w, j, a) == w.attempt[j]

\* stuck is said before every believed node has answered: one with no answer is counted absent
AllAnsweredNever(w, n) == TRUE

\* a later life of the answerer heard does not void its answer
LaterLifeNever(w, j, x, l) == FALSE

\* a node of the last stage catches up past the tokens collected
CatchUpUnbounded(n, m) ==
    /\ OnShard(n) /\ OnShard(m) /\ m # n /\ shard[m] = shard[n]
    /\ attempt[n] = current /\ attempt[m] = current
    /\ cache[m] # NONE /\ (cache[n] = NONE \/ cache[m] > cache[n] + 1)
    /\ DropValues([W0 EXCEPT !.cache[n] = cache[m]])
    /\ NoGhost

=============================================================================
