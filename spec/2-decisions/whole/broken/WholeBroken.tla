---------------------------- MODULE WholeBroken -----------------------------
(***************************************************************************)
(* Whole's broken variants: each breaks one rule (or two, where the point  *)
(* is how two meet), and a configuration of this directory swaps it in     *)
(* ("Op <- Other") on a world.                                             *)
(***************************************************************************)
EXTENDS Whole

\* a node says of its log how far it ever came, a count its storage keeps: a restart that loses the last steps,
\* unwritten, does not lower it. It says more than it holds
RecHigh(n, g) == hw[n][g]

\* a node does a step only if no node it may ask says it holds it; else it waits to take it ("of the stage if some
\* node of it has it; from the start only if none has")
MayDoIfNoneSays(n) == ~\E m \in Up : Reach(n, m) /\ m \in Cand(n, Stage(n)) /\ Says(m, Stage(n), p[n] + 1)

\* a token the head tells was made is taken, not made again: a node of the last stage waits for a node that holds it
MayDoIfNotTold(n) == ~(Stage(n) = G - 1 /\ p[n] + 1 <= tk)

\* a node fills its log only once it has replayed its own
MayFillReplayed(n) == w[n] /\ p[n] = Lat(n)

\* an ask that brought nothing is taken to mean the node has the value no more: it is not asked for it again
GiveUpForGood(m, x) == gaveup[m] \cup {x}

\* a log is the shard's: a node that leaves its shard lets go of its log of the stage, its parts with it; or the lane's:
\* a node that turns to a request before this one does
WithoutLog(n) == <<[lg[n] EXCEPT ![Stage(n)] = {}], {x \in hp[n] : x[1] \notin ShardsOf(Stage(n))}>>
KeptLeavingNone(n) == IF at[n] = CO THEN <<lg[n], hp[n]>> ELSE WithoutLog(n)
KeptAsideNone(n) == WithoutLog(n)

\* the roster says nothing of the logs a node keeps away from its place
AwayNotListed(m, n, g) == FALSE

\* a node leaves on the answer of any node of its shard, of a lower id or not
LowerAny(m, n) == m # n

\* the coordinator takes a shard as having a node if its roster says one is on it
OccupiedByRoster(c, q) == \E m \in Nodes \ {c} : ros[c][m][1] = q

\* a node that finds a step of its log it cannot read takes that step out of its log and runs on: its KV cache is past
\* the hole, and its record says its log is whole only up to the step before
UnreadableRunsOn(n, g, t) ==
    /\ lg' = [lg EXCEPT ![n][g] = @ \ {t}]
    /\ UNCHANGED <<st, at, w, p, in, hp, wt, pr, said, ok, ros, hw, tk, iso, gaveup, mis, cuts, losses, aside>>

=============================================================================
