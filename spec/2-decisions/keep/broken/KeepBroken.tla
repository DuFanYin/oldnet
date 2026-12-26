----------------------------- MODULE KeepBroken -----------------------------
(***************************************************************************)
(* Keep's broken variants: each breaks one rule, and a configuration of    *)
(* this directory swaps it in ("Op <- Other") on a world. Each must be     *)
(* caught.                                                                 *)
(***************************************************************************)
EXTENDS Keep

\* the copy in memory of a step is let go as the next step comes, before it was written: the step is in no log
LogsLetGo(n, g, t) == (lg[n][g] \cup {t}) \ {t - 1}

\* a node keeps its part of the last handoff it made only
PartsLastOnly(n, t) == IF Stage(n) = G - 1 THEN hp[n] ELSE {x \in hp[n] : x[1] # at[n]} \cup {<<at[n], t>>}

\* a node leaves on the word of any node of its shard, of a lower id or not
LowerAny(m, n) == m # n

\* a node lets the request go once it is told the last token was made, whether its own head has every token or not
LetsGoWhenTold(n) == made \/ te[n]

\* the end is told to one node alone, the one the requester spoke to
EndHeardByOne(n) == ended /\ n = 0

\* with no room in its storage a node lets go of any log, of the stage it is on too
MayLetGoAnyLog(n, g) == TRUE

\* a node replays a step of its log with what another node that holds the step gives it
MayReplayOfOthers(n) == \E m \in Up \ {n} : p[n] + 1 \in lg[m][Stage(n)]

\* (no broken rule: what not waiting is for) a node leaves only once a node of its shard with a lower id has its log as
\* far as its own
ReadyBehindNone(n) == \E m \in Up : at[m] = at[n] /\ m < n /\ Lat(m) >= Lat(n)

=============================================================================
