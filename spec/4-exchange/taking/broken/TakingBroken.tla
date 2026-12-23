---------------------------- MODULE TakingBroken ----------------------------
(***************************************************************************)
(* Taking's broken variants: a configuration of this directory swaps one in *)
(* ("Op <- Other"). Each must fail the property its configuration names.   *)
(***************************************************************************)
EXTENDS Taking

CONSTANT MAKERS \* the nodes of the shard that makes the value (the layout's others are of the shards that use it)

\* of the layout's nodes the asker asks only those of the shard that makes the value: one of a shard that uses it,
\* which took it and holds it, is never asked
CandidatesOfMakers == (HOME \cap MAKERS) \cup told
\* a node answers by its record, which tells what the node made, not what it took of another: one that holds the
\* value without having made it says it lacks it, and gives nothing
AnswerByRecord(x) == IF holds[x] /\ x \in MAKERS THEN "holds" ELSE "lacks"
\* the coordinator tells the asker of no node off the layout: one that holds the value there is never asked
TellNone == FALSE /\ Tell
\* a cut path stays cut: the coordinator hears a node the asker cannot reach, and goes on counting what it holds
HealNever(x) == FALSE /\ Heal(x)
\* the asker stays with the node that said it holds the value, whether it answers or not
GiversThoughQuiet == {x \in Candidates : view[x] = "holds"}
\* a node says it holds the value when it does not, and gives nothing (its record counts as held what it kept no more)
AnswerClaims(x) == IF holds[x] THEN "holds" ELSE "claims"
\* a candidate that does not answer is passed over for good: no bound on the turns, and nothing counted
TurnNextForGood(C, from, x, q, s) == \A b \in TurnPassed(C, from, x) : q[b]
TurnCountedNot(C, from, x, s) == s
\* the coordinator never takes a node that stopped as absent, and goes on counting what it held
TakenAbsentNever(x) == FALSE /\ TakenAbsent(x)
=============================================================================
