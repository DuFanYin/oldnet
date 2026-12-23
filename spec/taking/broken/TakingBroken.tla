CONSTANT MAKERS \* the nodes of the shard that makes the value (the layout's others are of the shards that use it)

\* of the layout's nodes the asker asks only those of the shard that makes the value: one of a shard that uses it,
\* which took it and holds it, is never asked
CandidatesOfMakers == (HOME \cap MAKERS) \cup told
\* a node answers by its record, which tells what the node made, not what it took of another: one that holds the
\* value without having made it says it lacks it, and gives nothing
AnswerByRecord(x) == IF holds[x] /\ x \in MAKERS THEN "holds" ELSE "lacks"
