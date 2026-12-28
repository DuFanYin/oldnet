----------------------------- MODULE FetchBroken ------------------------------
(*****************************************************************************)
(* The broken variants of Fetch: a configuration of this directory swaps one *)
(* in ("Op <- Other"). Each must fail the property its configuration names.  *)
(*****************************************************************************)
EXTENDS Fetch

CONSTANT ProducerNodes \* the nodes of the shard that produces the value (the layout's others are of the shards that use
                       \* it)
ASSUME ProducerNodes \subseteq LayoutNodes

\* of the layout's nodes the fetcher asks only those of the shard that produces the value: one of a shard that uses it,
\* which took it and holds it, is never asked
CandidatesAmongProducers == (LayoutNodes \cap ProducerNodes) \cup known_holders
\* a node answers by its record, which tells what the node produced, not what it took of another: one that holds the
\* value without having produced it says it does not hold it, and provides nothing
AnswerByRecord(x) == IF holds[x] /\ x \in ProducerNodes THEN "holds" ELSE "not-held"
\* the fetcher's roster says nothing of the nodes off the layout: one that holds the value there is never asked
NeverLearnsHolders == FALSE /\ LearnHolders
\* the fetcher stays with the node that said it holds the value, whether it answers or not
ProvidersThoughUnresponsive == {x \in Candidates : last_heard[x] = "holds"}
\* the fetcher stays with the node that said it holds the value while it answers, whether it provides anything or not
ProvidersThoughStalled == {x \in Candidates : last_heard[x] = "holds" /\ ~is_unresponsive[x]}
\* a candidate that does not answer is passed over for good: no bound on the rounds, and nothing counted
SkippedForGood(candidates, previous, x, unresponsive, skips) ==
    \A c \in PassedInRound(candidates, previous, x) : unresponsive[c]
SkipsNotCounted(candidates, previous, x, skips) == skips
\* a node answers two of the three: it does not hold the value, or it holds it; one that holds it with something queued
\* before it says it holds it, and nothing comes with that answer
AnswersWithoutQueueLength(x) == IF holds[x] /\ (withholds[x] \/ queued_ahead[x] > 0) THEN "stale" ELSE AnswerOf(x)
\* a node's uplink sends what is queued before the value, and lets one that asks later before it: with one thing left
\* before the value it sends it, and the queue before the value is full again
LaterAsksGoFirst(n) == IF n = 1 THEN MaxQueuedAhead ELSE n - 1
\* a node that answered that it does not hold the value is passed over by every round after: it is asked again only once
\* it says in a word of its own that it holds the value
NotHeldSkippedForGood == {x \in Candidates : last_heard[x] # "not-held"}
\* the fetcher goes by the word of its own of a node that said it holds the value and provided nothing too, and asks it
\* at once
HeedsAnnouncementOfStalled(x) == last_heard[x] = "not-held" \/ (last_heard[x] = "holds" /\ is_stalled[x])
\* the fetcher compares any two answers, however soon one is after the other: the time between two asks is the time
\* between two answers compared too, and that is shorter than a datagram's on the node's uplink
ComparisonGapAlwaysPassed(x) == TRUE
\* the count that keeps a node asked on is all that is queued before the value, of every class: of a value of a lower
\* class, what comes of a higher class may make up for what the uplink sent, and a node that sends is switched from
ProgressCountsEveryPriority(x) ==
    piece_in_flight[x] \/ (answers[x] = "queued" /\ answer_queued_ahead[x] + answer_higher_queued[x]
                              < heard_queued_ahead[x] + heard_higher_queued[x])
\* the fetcher switches only from a node that holds a value of the highest class: of a lower one (MaxHigherPriority > 0)
\* it stays with a node that says it holds it, whether it provides anything or not
\* (A variant swapped in for an operator is written out, not in terms of the operator: that one is the variant then)
StalledOnlyAtHighestPriority(x) ==
    MaxHigherPriority > 0 \/ piece_in_flight[x]
    \/ (answers[x] = "queued" /\ answer_queued_ahead[x] < heard_queued_ahead[x])
\* the fetcher stays with a node whose uplink sent anything since its answer before, of any class: what a node that
\* withholds the value sends of a higher class keeps it asked on
AnySendIsProgress(x) == piece_in_flight[x] \/ (answers[x] = "queued" /\ answer_queued_ahead[x] < heard_queued_ahead[x])
                        \/ answer_sent_higher[x]
\* ... and the premise that goes with it: two answers are far enough apart once the uplink sent anything between them,
\* of any class. (With the rule of the model, not a rule but its premise broken: of a value of a lower class, the
\* fetcher compares two answers between which the uplink sent only of a higher class)
ComparisonGapPassedByAnyPriority(x) == (sent_since_compared[x] /\ (higher_queued[x] = 0 \/ answer_queued_ahead[x] > 0))
                         \/ sent_higher_since_compared[x] \/ withholds[x]
\* (the premise, not a rule) the higher class has no bound: it may come before the value for ever
HigherPriorityUnbounded(x) == TRUE
=============================================================================
