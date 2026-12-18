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
Holder(v) == IF HeldUp(W0, v) THEN CHOOSE m \in Nodes : IsUp(W0, m) /\ v \in vals[m] ELSE X

SeqOf(S) == CHOOSE s \in [1 .. Cardinality(S) -> S] : \A a, b \in 1 .. Cardinality(S) : a # b => s[a] # s[b]

\* node n takes the input of step i of stage g, unless it is the request
TakeIn(n, g, i) ==
    IF g = 0 /\ i = 0 THEN <<>>
    ELSE IF g = 0 /\ TokenCollected(W0, i - 1) THEN <<E("Take", n, X, i - 1, LAST, X, 1)>>
    ELSE IF g = 0 THEN <<E("Take", n, Holder(Sum(LAST, i - 1)), i - 1, LAST, X, 1)>>
    ELSE <<E("Take", n, Holder(Sum(g - 1, i)), i, g - 1, X, 1)>>

\* node n of shard q takes the sum of step i, or every other shard's part
TakeSum(n, q, i) ==
    LET g == StageOf(q)
        o == SeqOf(ShardsOf(g) \ {q})
    IN IF P = 1 THEN <<>>
       ELSE IF HeldUp(W0, Sum(g, i)) THEN <<E("Take", n, Holder(Sum(g, i)), i, g, X, 2)>>
       ELSE [j \in 1 .. Len(o) |-> E("Take", n, Holder(Part(o[j], i)), i, o[j], X, 0)]

FinishEvents(n, i) ==
    LET q == shard[n] IN
    (IF Part(q, i) \in vals[n] THEN <<>>
     ELSE TakeIn(n, StageOf(q), i) \o (IF P > 1 THEN <<E("Part", n, X, i, X, X, X)>> ELSE <<>>))
    \o TakeSum(n, q, i) \o <<E("Finish", n, X, i, X, X, X)>>

FollowEvents(n) ==
    <<E("Follow", n, X, X, X, cur, X)>>
    \o IF n \notin role /\ StateAvailable(W0, shard[n], start) THEN <<E("TakeStart", n, X, start, X, X, X)>> ELSE <<>>

GInit == Init /\ hist = <<E("Prompt", X, X, X, X, 0, X)>> /\ did = <<>>

GNext ==
    \/ \E n \in Nodes, i \in Steps :
          Half(n, i) /\ Do("Half", TakeIn(n, StageOf(shard[n]), i) \o <<E("Part", n, X, i, X, X, X)>>)
    \/ \E n \in Nodes, i \in Steps : Finish(n, i) /\ Do("Finish", FinishEvents(n, i))
    \/ \E n \in Nodes : Follow(n) /\ Do("Follow", FollowEvents(n))
    \/ \E n \in Nodes : TakeStart(n) /\ Do("TakeStart", <<E("TakeStart", n, X, start, X, X, X)>>)
    \/ \E n, m \in Nodes : CatchUp(n, m) /\
          Do("CatchUp", <<E("Snapshot", m, X, st[m], X, X, 0), E("CatchUp", n, m, st[m], X, X, X)>>)
    \/ \E n, m \in Nodes : Save(n, m) /\
          Do("Save", <<E("Snapshot", n, X, st[n], X, X, 1), E("Save", m, n, st[n], shard[n], X, X)>>)
    \/ \E n \in Nodes, p \in Shards : Fill(n, p) /\ Do("Fill", <<E("Assign", n, X, X, p, X, X)>>)
    \/ \E n \in Nodes : TakeOver(n) /\ Do("TakeOver", <<E("TakeOver", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : EarlyTakeOver(n) /\ Do("EarlyTakeOver", <<E("TakeOver", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Yield(n) /\ Do("Yield", <<E("StepDown", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : PullReq(n) /\ Do("PullReq", <<E("PullReq", n, X, X, X, X, X)>>)
    \/ Tok /\ Do("Tok", <<E("Tok", X, X, X, X, ct + 1, X)>>)
    \/ Recompute /\ Do("Recompute", <<E("Recompute", X, X, X, X, NewStart, X)>>)
    \/ \E c \in CP : Advance(c) /\ Do("Advance", <<E("Advance", X, X, X, X, c, X)>>)
    \/ \E n \in Nodes : Stop(n) /\ Do("Stop", <<E("Off", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Gone(n) /\ Do("Gone", <<E("Judge", n, X, X, X, X, 0)>>)
    \/ \E n \in Nodes : Restart(n) /\ Do("Restart", <<E("Restart", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Wipe(n) /\ Do("Wipe", <<E("Wipe", n, X, X, X, X, X)>>)
    \/ \E n \in Nodes : Hide(n) /\ Do("Hide", <<E("Judge", n, X, X, X, X, 0)>>)
    \/ \E n \in Nodes : Show(n) /\ Do("Show", <<E("Judge", n, X, X, X, X, 1)>>)

GSpec == GInit /\ [][GNext]_<<vars, hist, did>>

\* fails once the behaviour is Depth steps long or the request is answered (with Want, only if it took Want and
\* After steps more): TLC then prints the behaviour
Took == Want = "" \/ \E k \in 1 .. Len(did) : did[k] = Want /\ Len(did) >= k + After
Short == ~(Took /\ (Len(did) >= Depth \/ (ct = L /\ Len(did) > 0)))
=============================================================================
