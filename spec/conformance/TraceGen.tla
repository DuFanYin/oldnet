---------------------------- MODULE TraceGen ----------------------------
(* Behaviours of Integrated, each step written as the code's events (Trace.tla's): the values a node takes
   before a step, a snapshot before a state is taken, the judgement that makes a node gone. TLC's simulation
   of this module gives traces that Trace.tla must accept, which tests the trace's mapping and its path from a
   log to a check (trace.py). Not a model of anything new.                                                *)
EXTENDS Integrated, Sequences

CONSTANTS Depth, \* the length of the behaviours wanted, in Integrated's steps: the invariant Short fails there
          Want,  \* "": any behaviour; an action's name: a behaviour that takes it, and After more steps
          After

VARIABLES hist, \* the events written so far
          did   \* Integrated's actions taken so far

X == -1
E(a, n, m, i, p, c, k) == [a |-> a, n |-> n, m |-> m, i |-> i, p |-> p, c |-> c, k |-> k]
Do(a, es) == hist' = hist \o es /\ did' = Append(did, a)

\* a node that is up and holds v
Location(v) == IF HeldUp(W0, v) THEN CHOOSE m \in Nodes : IsUp(W0, m) /\ v \in values[m] ELSE X

SeqOf(S) == CHOOSE s \in [1 .. Cardinality(S) -> S] : \A a, b \in 1 .. Cardinality(S) : a # b => s[a] # s[b]

\* node n takes the input of step i of stage g, unless it is the request: of a stage after the first, what the stage
\* before hands on and, with several shards a stage, the handoff's sum or every shard's part of it
TakeIn(n, g, i) ==
    IF g = 0 /\ i = 0 THEN <<>>
    ELSE IF g = 0 /\ TokenCollected(W0, i - 1) THEN <<E("Take", n, X, i - 1, LAST, X, 1)>>
    ELSE IF g = 0 THEN <<E("Take", n, Location(Output(LAST, i - 1)), i - 1, LAST, X, 1)>>
    ELSE <<E("Take", n, Location(Handed(g - 1, i)), i, g - 1, X, 1)>>
         \o IF P = 1 THEN <<>>
            ELSE IF HeldUp(W0, HandSum(g - 1, i)) THEN <<E("Take", n, Location(HandSum(g - 1, i)), i, g - 1, X, 4)>>
            ELSE LET o == SeqOf(ShardsOf(g - 1)) IN [j \in 1 .. Len(o) |-> E("Take", n, Location(HandPart(o[j], i)), i, o[j], X, 3)]

\* node n of shard q takes the sum of step i, or every other shard's part
TakeSum(n, q, i) ==
    LET g == StageOf(q)
        o == SeqOf(ShardsOf(g) \ {q})
    IN IF P = 1 THEN <<>>
       ELSE IF HeldUp(W0, Output(g, i)) THEN <<E("Take", n, Location(Output(g, i)), i, g, X, 2)>>
       ELSE [j \in 1 .. Len(o) |-> E("Take", n, Location(Part(o[j], i)), i, o[j], X, 0)]

FinishEvents(n, i) ==
    LET q == shard[n] IN
    (IF Part(q, i) \in values[n] THEN <<>>
     ELSE TakeIn(n, StageOf(q), i) \o (IF P > 1 THEN <<E("MakePart", n, X, i, X, X, X)>> ELSE <<>>))
    \o TakeSum(n, q, i) \o <<E("Finish", n, X, i, X, X, X)>>

FollowEvents(n) ==
    <<E("Follow", n, X, X, X, current, X)>>
    \o IF n \notin role /\ CacheAvailable(W0, shard[n], start) THEN <<E("TakeStart", n, X, start, X, X, X)>> ELSE <<>>

GInit == Init /\ hist = <<E("Prompt", X, X, X, X, 0, X)>> /\ did = <<>>

GNext ==
    \/ \E n \in Nodes, i \in Steps :
          MakePart(n, i) /\ Do("MakePart", TakeIn(n, StageOf(shard[n]), i) \o <<E("MakePart", n, X, i, X, X, X)>>)
    \/ \E n \in Nodes, i \in Steps : Finish(n, i) /\ Do("Finish", FinishEvents(n, i))
    \/ \E n \in Nodes : Follow(n) /\ Do("Follow", FollowEvents(n))
    \/ \E n \in Nodes : TakeStart(n) /\ Do("TakeStart", <<E("TakeStart", n, X, start, X, X, X)>>)
    \/ \E n, m \in Nodes : CatchUp(n, m) /\
          Do("CatchUp", <<E("Snapshot", m, X, cache[m], X, X, 0), E("CatchUp", n, m, cache[m], X, X, X)>>)
    \/ \E n, m \in Nodes : Save(n, m) /\
          Do("Save", <<E("Snapshot", n, X, cache[n], X, X, 1), E("Save", m, n, cache[n], shard[n], X, X)>>)
    \/ \E n \in Nodes, p \in Shards : Assign(n, p) /\ Do("Assign", <<E("Assign", n, X, X, p, X, X)>>)
    \/ \E n \in Nodes : TakeOver(n) /\ Do("TakeOver", <<E("TakeOver", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : EarlyTakeOver(n) /\ Do("EarlyTakeOver", <<E("TakeOver", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : StepDown(n) /\ Do("StepDown", <<E("StepDown", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : PullRequest(n) /\ Do("PullRequest", <<E("PullRequest", n, X, X, X, X, X)>>)
    \/ CollectToken /\ Do("CollectToken", <<E("CollectToken", X, X, X, X, collected + 1, X)>>)
    \/ Recompute /\ Do("Recompute", <<E("Recompute", X, X, X, X, NewStart, X)>>)
    \/ \E c \in CP : Advance(c) /\ Do("Advance", <<E("Advance", X, X, X, X, c, X)>>)
    \/ \E n \in Nodes : Stop(n) /\ Do("Stop", <<E("Stop", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : DeclareFailed(n) /\ Do("DeclareFailed", <<E("DeclareFailed", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Restart(n) /\ Do("Restart", <<E("Restart", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Wipe(n) /\ Do("Wipe", <<E("Wipe", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Misjudge(n) /\ Do("Misjudge", <<E("DeclareFailed", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : HeardAgain(n) /\ Do("HeardAgain", <<E("HeardAgain", n, X, X, X, X, X)>>)

GSpec == GInit /\ [][GNext]_<<vars, hist, did>>

\* fails once the behaviour is Depth steps long or the request is answered (with Want, only if it took Want and
\* After steps more): TLC then prints the behaviour
TookWant == Want = "" \/ \E k \in 1 .. Len(did) : did[k] = Want /\ Len(did) >= k + After
Short == ~(TookWant /\ (Len(did) >= Depth \/ (collected = L /\ Len(did) > 0)))
=============================================================================
