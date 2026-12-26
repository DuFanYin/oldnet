---------------------------- MODULE TakingBroken ----------------------------
(***************************************************************************)
(* Taking's broken variants: a configuration of this directory swaps one in*)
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
\* the asker's roster says nothing of the nodes off the layout: one that holds the value there is never asked
TellNone == FALSE /\ Tell
\* the asker stays with the node that said it holds the value, whether it answers or not
GiversThoughQuiet == {x \in Candidates : view[x] = "holds"}
\* the asker stays with the node that said it holds the value while it answers, whether it gives anything or not
GiversThoughStill == {x \in Candidates : view[x] = "holds" /\ ~quiet[x]}
\* a candidate that does not answer is passed over for good: no bound on the turns, and nothing counted
TurnNextForGood(C, from, x, q, s) == \A b \in TurnPassed(C, from, x) : q[b]
TurnCountedNot(C, from, x, s) == s
\* a node answers two of the three: it lacks the value, or it holds it; one that holds it with something queued before
\* it says it holds it, and nothing comes with that answer
SentNoQueue(x) == IF holds[x] /\ (withholds[x] \/ ahead[x] > 0) THEN "stale" ELSE Answer(x)
\* a node's uplink sends what is queued before the value, and lets one that asks later before it: with one thing left
\* before the value it sends it, and the queue before the value is full again
ServeLaterFirst(x) ==
    /\ up[x] /\ ~withholds[x] /\ ahead[x] > 0
    /\ ahead' = [ahead EXCEPT ![x] = IF @ = 1 THEN Q ELSE @ - 1]
    /\ sent' = [sent EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<up, holds, withholds, path, hi, since, hiOut, roster, view, still, quiet, waiting, skipped, last,
                   asks, answers, got, counts, notes>>
\* a node that answered that it lacks the value is passed over by every turn after: it is asked again only once it says
\* in a word of its own that it holds the value
InTurnLacksForGood == {x \in Candidates : view[x] # "lacks"}
\* the asker goes by the word of its own of a node that said it holds the value and gave nothing too, and asks it at once
HeedsWordStill(x) == view[x] = "lacks" \/ (view[x] = "holds" /\ still[x])
\* the asker compares any two answers, however soon one is after the other: the time between two asks is the time
\* between two answers compared too, and that is shorter than a datagram's on the node's uplink
ApartAtOnce(x) == TRUE
\* the count that keeps a node asked on is all that is queued before the value, of every class: of a value of a lower
\* class, what comes of a higher class may make up for what the uplink sent, and a node that sends is moved on from
OnwardEveryClass(x) ==
    piece[x] \/ (answers[x] = "queued" /\ carried[x] + carriedHi[x] < heard[x] + heardHi[x])
\* the asker moves on only from a node that holds a value of the highest class: of a lower one (HIGH > 0) it stays
\* with a node that says it holds it, whether it gives anything or not
\* (A variant swapped in for an operator is written out, not in terms of the operator: that one is the variant then)
OnwardFirstClassOnly(x) ==
    HIGH > 0 \/ piece[x] \/ (answers[x] = "queued" /\ carried[x] < heard[x])
\* the asker stays with a node whose uplink sent anything since its answer before, of any class: what a node that
\* withholds the value sends of a higher class keeps it asked on
OnwardBySends(x) == piece[x] \/ (answers[x] = "queued" /\ carried[x] < heard[x]) \/ carriedOut[x]
\* ... and the premise that goes with it: two answers are far enough apart once the uplink sent anything between them,
\* of any class. (With the rule of the model, not a rule but its premise broken: of a value of a lower class, the
\* asker compares two answers between which the uplink sent only of a higher class)
ApartAnyClass(x) == (sent[x] /\ (hi[x] = 0 \/ carried[x] > 0)) \/ hiOut[x] \/ withholds[x]
\* (the premise, not a rule) the higher class has no bound: it may come before the value for ever
HighBoundNot(x) == TRUE
=============================================================================
