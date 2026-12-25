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
\* the asker stays with the node that said it holds the value while it answers, whether it gives anything or not
GiversThoughStill == {x \in Candidates : view[x] = "holds" /\ ~quiet[x]}
\* a candidate that does not answer is passed over for good: no bound on the turns, and nothing counted
TurnNextForGood(C, from, x, q, s) == \A b \in TurnPassed(C, from, x) : q[b]
TurnCountedNot(C, from, x, s) == s
\* the coordinator never takes a node that stopped as absent, and goes on counting what it held
TakenAbsentNever(x) == FALSE /\ TakenAbsent(x)
\* a node answers two of the three: it lacks the value, or it holds it; one that holds it with something queued before
\* it says it holds it, and nothing comes with that answer
SentNoQueue(x) == IF holds[x] /\ (withholds[x] \/ ahead[x] > 0) THEN "stale" ELSE Answer(x)
\* a node's uplink sends what is queued before the value, and lets one that asks later before it: with one thing left
\* before the value it sends it, and the queue before the value is full again
ServeLaterFirst(x) ==
    /\ up[x] /\ ~withholds[x] /\ ahead[x] > 0
    /\ ahead' = [ahead EXCEPT ![x] = IF @ = 1 THEN Q ELSE @ - 1]
    /\ sent' = [sent EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<up, holds, withholds, path, hi, since, hiOut, coordinator, view, still, quiet, waiting, skipped, last,
                   asks, answers, got, counts, notes>>
\* a node that answered that it lacks the value is passed over by every turn after
InTurnLacksForGood == {x \in Candidates : view[x] # "lacks"}
\* (the device's premise, not a rule) the asker asks a node again sooner than the node's uplink sends anything
AsksWaitNot(x) == TRUE
\* the count that keeps a node asked on is all that is queued before the value, of every class: of a value of a lower
\* class, what comes of a higher class may make up for what the uplink sent, and a node that sends is moved on from
OnwardEveryClass(x) ==
    answers[x] = "holds" \/ (answers[x] = "queued" /\ carried[x] + carriedHi[x] < heard[x] + heardHi[x])
\* the asker moves on only from a node that holds a value of the highest class: of a lower one (HIGH > 0) it stays
\* with a node that says it holds it, whether it gives anything or not
\* (A variant swapped in for an operator is written out, not in terms of the operator: that one is the variant then)
OnwardFirstClassOnly(x) ==
    HIGH > 0 \/ answers[x] = "holds" \/ (answers[x] = "queued" /\ carried[x] < heard[x])
\* the asker stays with a node whose uplink sent anything since its answer before, of any class: what a node that
\* withholds the value sends of a higher class keeps it asked on
OnwardBySends(x) == answers[x] = "holds" \/ (answers[x] = "queued" /\ carried[x] < heard[x]) \/ carriedOut[x]
\* ... and the premise that goes with it: the asker asks a node again no sooner than its uplink sends anything, of
\* any class. (With the rule of the model, not a rule but its premise broken: of a value of a lower class, the
\* asker asks again while the uplink sends only of a higher class)
AsksWaitAnyClass(x) == (sent[x] /\ (hi[x] = 0 \/ carried[x] > 0)) \/ hiOut[x] \/ withholds[x] \/ ~up[x]
\* (the premise, not a rule) the higher class has no bound: it may come before the value for ever
HighBoundNot(x) == TRUE
=============================================================================
