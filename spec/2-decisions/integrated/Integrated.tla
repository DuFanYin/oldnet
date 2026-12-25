----------------------------- MODULE Integrated -----------------------------
(***************************************************************************)
(* The integrated model of the protocol: one model with no exceptions. One *)
(* request is a graph of named values, and every bit of a value is fixed   *)
(* by its name, so a value can be taken from anyone who has it and made    *)
(* again on any node.                                                      *)
(*                                                                         *)
(* A shard that has lost its KV cache cannot progress by itself: under     *)
(* tensor parallelism its next step needs its stage's all-reduces, and     *)
(* nobody keeps them for long. So the request is recomputed: the           *)
(* coordinator starts a new attempt, and every node starts again from the  *)
(* attempt's start, the completed checkpoint or the empty KV cache. The    *)
(* pipeline from stage 0 is the smallest computation whose input is always *)
(* there (the tokens), so the whole request starts again: with one request *)
(* at a time the stages after the lost shard recompute in its shadow; with *)
(* several at once they take time from the others, never their bits.       *)
(*                                                                         *)
(* One concept says when. A value is lost when no believed node holds it   *)
(* and it will not be made again, by how it is made: a shard's part, when  *)
(* no node of its shard will make the step; what every node of a stage     *)
(* makes, when no shard of the stage will; a sum, when one of its parts is *)
(* lost. Who lacks a value says it is lost, by answers: it asks the other  *)
(* nodes, each answers with what it says of itself when it answers, and    *)
(* the value is lost when every believed node has answered and no answer   *)
(* holds it or will make it (one that says it is stuck makes nothing). An  *)
(* answer stands for the question it answers,                              *)
(* in its attempt, until the answerer is declared failed or a later life   *)
(* of it is heard. A node that does not go on (by its own position and the *)
(* low watermark it is told), or whose next step needs a lost value, says  *)
(* it is stuck; a shard all of whose believed nodes follow the attempt and *)
(* say so is stalled, and the coordinator recomputes, from a start it     *)
(* takes by the storage the nodes answer it. A node of the last stage      *)
(* past a step holds that step's token until it is collected (it catches  *)
(* up no farther than the tokens collected): a token held by nobody will   *)
(* be made, or a node lacks something itself and says so. Everything else  *)
(* (retention, catching up from a node of the same shard, checkpoints)     *)
(* makes recomputing rarer or shorter. A node that follows a new attempt   *)
(* drops its values but the tokens: every shard's progress is at the start *)
(* then, so each value after it is made again.                             *)
(*                                                                         *)
(* Values of a step. S(q, i): shard q's KV cache after step i (S(q, -1) is *)
(* the empty KV cache); a node holds one KV cache. A step has rounds of    *)
(* all-reduce: Part(q, i, r) is shard q's part of round r of step i,       *)
(* Sum(g, i, r) the sum of stage g's parts. Round 0 is the step's own: a   *)
(* node needs its sum to finish the step. On a stage before the last, with *)
(* several shards a stage, round 1 is the handoff: each shard makes its    *)
(* part at the end of the step, and the next stage adds them. Handed(g, i) *)
(* is the rest of what stage g hands on, which every node of the stage     *)
(* makes. So the input of step i of stage g is the request (g = 0, i = 0), *)
(* T(i - 1) (g = 0), or Handed(g - 1, i) and, with several shards a stage, *)
(* Sum(g - 1, i, 1). On the last stage the sum of round 0 is the token     *)
(* T(i). With one shard a stage there are no parts: a sum is made at the   *)
(* step.                                                                   *)
(*                                                                         *)
(* The evidence is the world's, stale in the ways the real one is: a node  *)
(* that has stopped is believed to hold what it held until it is declared  *)
(* failed; a node that is up may be declared failed by mistake (misjudged) *)
(* and heard again later; a node hears of a new attempt some time after it *)
(* starts.                                                                 *)
(*                                                                         *)
(* No datagram is modelled, and two things are taken for granted of them:  *)
(* the coordinator comes to know what every believed node holds, and a     *)
(* value an up node holds comes to the node whose step needs it (HeldUp    *)
(* enables the step). Both stand on the datagrams between two nodes that   *)
(* are up getting through in the end; from that, the model Taking checks   *)
(* the second, with the datagrams, their loss and the paths' cuts.         *)
(*                                                                         *)
(* The coordinator is either outside the network and never fails (ROLE =   *)
(* FALSE), or a role that a node takes on (ROLE = TRUE). It keeps five     *)
(* things: the tokens collected, the assignments, the completed            *)
(* checkpoint, the attempt and the low watermark it told in the attempt.   *)
(* Only a coordinator tells the low watermark, and a node computes at most *)
(* J steps past it (its memory holds no more): while no coordinator is up  *)
(* the nodes come to a halt there, until one takes the role over.          *)
(*                                                                         *)
(* Requests at once share the nodes, their shards and the coordinator's    *)
(* role, which is a device's and outlives a request: each request is this  *)
(* model, begun with the nodes on the shards the requests before it left   *)
(* them on and the role held or not (Init). A node leaves its shard only   *)
(* as every request it computes lets it, so that each request sees an      *)
(* Assign, a TakeOver or a LeaveKept of its own.                           *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    G,      \* stages
    P,      \* shards per stage: shard q is of stage q \div P
    N,      \* nodes; node n's home shard is n % (G * P)
    L,      \* steps (tokens) of the request
    K,      \* retention: a node drops a value of step i once the low watermark is K steps past it
    J,      \* steps in flight: a node computes step i only while i <= the low watermark + J (L or more: always)
    CP,     \* the checkpoint steps
    F, RS,  \* at most F stops, at most RS restarts
    WP,     \* at most WP storage wipes
    HB,     \* at most HB misjudgements: a node that is up is declared failed by everyone
    ROLE,   \* TRUE: the coordinator is a role a node takes on; FALSE: a coordinator outside that never fails
    MJ      \* at most MJ take-overs while a coordinator is up (a misjudged silence: two coordinators)

ASSUME /\ G \in Nat \ {0} /\ P \in Nat \ {0} /\ N >= G * P /\ L \in Nat \ {0}
       /\ K \in Nat \ {0} /\ J \in Nat \ {0} /\ CP \subseteq 0 .. L - 1
       /\ F \in Nat /\ RS \in Nat /\ WP \in Nat /\ HB \in Nat /\ ROLE \in BOOLEAN /\ MJ \in Nat

VARIABLES
    status, \* status[n]: "up"; "stopped" (not yet declared failed); "failed"; "misjudged" (up, declared failed)
    shard,  \* shard[n]: the shard whose weights the node has; it serves it unless it holds the coordinator's role
    cache,  \* cache[n]: the step i of the KV cache S(shard[n], i) it holds (-1: the empty KV cache; NONE: none)
    attempt, \* attempt[n]: the attempt it follows
    values, \* values[n]: the sums and parts it holds
    storage, \* storage[n]: the checkpoints <<q, c>> in its storage (they survive a stop, not a wipe)
    collected, \* tokens collected (T(0) .. T(collected - 1)): by the coordinator, or with the coordinator a role by the requester
    completed, \* the completed checkpoint (-1: the empty KV cache)
    current, \* the request's attempt, as the coordinator started it
    start,  \* the attempt's start (-1: the empty KV cache)
    told,   \* the low watermark in the attempt: the greatest lowest progress the coordinator told in it
    role,   \* the nodes that hold the coordinator's role
    requestLocations, \* the nodes that hold the request and its tokens
    stops, restarts, wipes, misjudgements, misjudgedTakeOvers, \* stops, restarts, wipes, misjudgements and misjudged take-overs so far
    life,   \* life[n]: how many times node n has started again
    hl,     \* hl[j][x]: the latest life of x that j has heard (j: a node, or REQ: the coordinator)
    ans,    \* ans[j][x]: x's answer to j's question (NOANS: none)
    cans,   \* cans[j]: the collector's answer to j: how many tokens it has collected
    sans,   \* sans[x]: x's answer to the coordinator's question, what it stores
    since,  \* ghost: attempts started since the last fault (see StartGone)
    moved   \* ghost: a node left a shard whose believed nodes are all up and moved its farthest KV cache, by no later fault

vars == <<status, shard, cache, attempt, values, storage, collected, completed, current, start, told, role, requestLocations, stops, restarts, wipes, misjudgements, misjudgedTakeOvers,
          life, hl, ans, cans, sans, since, moved>>

NONE == -2
Nodes == 0 .. N - 1
Stages == 0 .. G - 1
Shards == 0 .. G * P - 1
Steps == 0 .. L - 1
LAST == G - 1
StageOf(q) == q \div P
ShardsOf(g) == {q \in Shards : StageOf(q) = g}
Home(n) == n % (G * P)

\* the values of a step, each with its step third: a shard's part of a round, a stage's sum of it, and the rest of
\* what a stage hands on
Part(q, i, r) == <<"part", q, i, r>>
Sum(g, i, r) == <<"sum", g, i, r>>
Handed(g, i) == <<"handed", g, i>>
\* a token: the last stage's sum of a step
IsToken(v) == v[1] = "sum" /\ v[2] = LAST

MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m
MinOf(T) == CHOOSE m \in T : \A y \in T : m <= y

-----------------------------------------------------------------------------
(* What the evidence says, over a world w (a record of the variables).     *)

Believed(w, n) == w.status[n] \in {"up", "stopped"}
IsUp(w, n) == w.status[n] = "up"
\* n serves shard q: it has q's weights and does not hold the coordinator's role
Serves(w, n, q) == w.shard[n] = q /\ n \notin w.role

\* the request has ended: every token is collected
Ended(w) == w.collected = L

\* T(i) is collected: the coordinator and the requester hold it for good. It is stage 0's input of step i + 1; it does
\* not stand in for the last stage's sum of step i, which a shard of the last stage needs to make the step again
\* (with several shards a stage, the sums of its all-reduces)
TokenCollected(w, i) == i < w.collected
HeldUp(w, v) == \E n \in Nodes : IsUp(w, n) /\ v \in w.values[n]
HeldBelieved(w, v) == \E n \in Nodes : Believed(w, n) /\ v \in w.values[n]

\* S(q, k) can be had now from a node that is up (its memory, serving q; or its storage); -1 always
CacheAvailable(w, q, k) ==
    k = -1 \/ \E m \in Nodes : IsUp(w, m) /\ ((Serves(w, m, q) /\ w.cache[m] = k) \/ <<q, k>> \in w.storage[m])

\* S(q, k) is in the storage of a believed node (as the coordinator sees the checkpoints); -1 always
StoredBelieved(w, q, k) == k = -1 \/ \E m \in Nodes : Believed(w, m) /\ <<q, k>> \in w.storage[m]

\* the step node n works from in the attempt: its KV cache, if it follows the attempt and holds one;
\* otherwise the attempt's start, which it will take
WorksFrom(w, n) == IF w.attempt[n] = w.current /\ w.cache[n] # NONE THEN w.cache[n] ELSE w.start

\* the progress of shard q in the attempt: the farthest step a believed node of it works from, and the attempt's
\* start for a shard no believed node serves (the node assigned to it will work from there). A shard's progress
\* moves only forward in an attempt but at a fault.
ShardProgress(w, q) == MaxOf({w.start} \cup {WorksFrom(w, n) : n \in {m \in Nodes : Believed(w, m) /\ Serves(w, m, q)}})

\* the lowest progress, which the coordinator tells
LowestProgress(w) == MinOf({ShardProgress(w, q) : q \in Shards})

\* a coordinator is up to tell the nodes: the one outside, or a node that holds the role
Tells(w) == ~ROLE \/ \E c \in w.role : IsUp(w, c)

\* the low watermark: the greatest lowest progress told in the attempt (a node takes only a greater one); it starts
\* at the attempt's start and does not go back in it, when a fault takes a shard's progress back. While no
\* coordinator is up to tell it, it stays where it was told last
LowWatermark(w) == IF Tells(w) THEN MaxOf({w.told, LowestProgress(w)}) ELSE w.told

\* in retention: a value of step i is kept until the low watermark has been K steps past it in the attempt. Only a
\* shard that has not passed step i can use it; a node behind its shard's progress takes the KV cache there.
\* lw: the low watermark (LowWatermark), computed once by whoever asks for many values
InRetention(lw, i) == i > lw - K

\* what stage g hands on after step i: on the last stage the token; before it what every node of the stage makes,
\* and with several shards a stage the handoff's sum
HandsOn(g, i) == IF g = LAST THEN {Sum(LAST, i, 0)} ELSE {Handed(g, i)} \cup (IF P > 1 THEN {Sum(g, i, 1)} ELSE {})

\* the input of step i of stage g: what the stage before hands on of the step; on stage 0 the token of the step
\* before, and at step 0 the request, which is always there
Input(g, i) == IF g > 0 THEN HandsOn(g - 1, i) ELSE IF i > 0 THEN HandsOn(LAST, i - 1) ELSE {}

\* node n goes on by computing: each value its next step takes of another node is kept, whoever holds it. The step
\* takes its input, and the other shards' parts of its sum (as the sum, or one by one). A token is kept until it is
\* collected, and the coordinator and the requester hold it after; any other value while its step is in retention.
\* A node left behind takes a KV cache farther on, or waits for the next attempt.
GoesOn(w, n) ==
    LET q == w.shard[n]
        i == WorksFrom(w, n) + 1
        lw == LowWatermark(w)
    IN \A v \in Input(StageOf(q), i) \cup {Part(q2, i, 0) : q2 \in ShardsOf(StageOf(q)) \ {q}} :
           IsToken(v) \/ InRetention(lw, v[3])

\* shard q will make its part (or, with one shard a stage, the sum) of step i in the attempt: a believed node of
\* it works from before step i; or no believed node serves it and the attempt's start is before step i (the node
\* assigned to it will work from there). Node by node: how far one node has come says nothing of what another holds
\* or is still to make. Whether a node before step i can go on is not worked out for it: if it cannot, it lacks a
\* value itself and says so, and a node that says it is stuck makes nothing. (A node that caught up is past steps whose
\* values it never had; the node behind it may be the only one before step i, and stuck, while its shard is not stalled)
WillMake(w, q, i) ==
    LET Q == {n \in Nodes : Believed(w, n) /\ Serves(w, n, q)}
    IN IF Q = {} THEN w.start < i ELSE \E n \in Q \ w.stuck : WorksFrom(w, n) < i

\* a value is lost when no believed node holds it and it will not be made again, by how it is made: a shard's part,
\* by the shard at the step; what every node of a stage makes, by any shard of the stage at the step; a sum, of its
\* parts (with one shard a stage there are none: no believed node holds one, so the sum is lost when the shard
\* will not make the step again)
PartLost(w, q, i, r) == ~HeldBelieved(w, Part(q, i, r)) /\ ~WillMake(w, q, i)
HandedLost(w, g, i) == ~HeldBelieved(w, Handed(g, i)) /\ \A q \in ShardsOf(g) : ~WillMake(w, q, i)
SumLost(w, g, i, r) == ~HeldBelieved(w, Sum(g, i, r)) /\ \E q \in ShardsOf(g) : PartLost(w, q, i, r)

\* the input of step i of stage g is lost (the request never is)
InputLost(w, g, i) ==
    IF g = 0 THEN i > 0 /\ ~TokenCollected(w, i - 1) /\ SumLost(w, LAST, i - 1, 0)
    ELSE HandedLost(w, g - 1, i) \/ (P > 1 /\ SumLost(w, g - 1, i, 1))

\* a node of shard q that holds S(q, j) can progress: the next step's input is not lost, and its sum is held
\* or no other shard's part of it is lost (the node makes its own)
CanProgressFrom(w, q, j) ==
    /\ ~InputLost(w, StageOf(q), j + 1)
    /\ \/ HeldBelieved(w, Sum(StageOf(q), j + 1, 0))
       \/ \A q2 \in ShardsOf(StageOf(q)) \ {q} : ~PartLost(w, q2, j + 1, 0)

-----------------------------------------------------------------------------
(* Questions and answers. A node j asks the others about what it lacks    *)
(* now: its question is its key (its attempt, its shard, how far it is).   *)
(* An answer is what the answerer says of itself when it answers: the      *)
(* shard it serves, how far it is, its attempt, which of the values of the *)
(* question it holds, which of the checkpoints of j's shard it stores, its *)
(* life, and whether it is stuck. An answer stands for its question in its *)
(* attempt; it is void                                                     *)
(* once j's key changes, once the answerer is declared failed, or once j   *)
(* hears a later life of it. Who collects the tokens answers the nodes    *)
(* how many it has collected; the coordinator (REQ) asks the nodes what    *)
(* they store. What happens after an answer and is not yet heard is a      *)
(* later fault's.                                                          *)

REQ == N
NOANS == [key |-> <<>>, srv |-> NONE, cache |-> NONE, att |-> NONE, held |-> {}, sto |-> {}, life |-> NONE, stuck |-> FALSE]
NOCANS == [key |-> <<>>, col |-> NONE]
NOSANS == [key |-> NONE, sto |-> {}, life |-> NONE]

\* j's question: its attempt, its shard and how far it is (none while it is not up or the request has ended)
Key(w, j) == IF IsUp(w, j) /\ ~Ended(w) THEN <<w.attempt[j], w.shard[j], w.cache[j]>> ELSE <<>>

\* one node asks at a time, for a world too large when every node may: a world swaps it in ("Key <- KeyOneAsker"). With
\* no fault and a node on every shard, a node's answers tell nothing but whether that node is stuck, so whatever a
\* shard's one node can come to say is said here too; with a fault it is not so (two nodes may have to be stuck at once)
KeyOneAsker(w, j) ==
    IF IsUp(w, j) /\ ~Ended(w) /\ \A k \in Nodes \ {j} : w.cans[k] = NOCANS /\ \A x \in Nodes : w.ans[k][x] = NOANS
    THEN <<w.attempt[j], w.shard[j], w.cache[j]>> ELSE <<>>

\* what voids j's answers when it changes: its question
Question(w, j) == Key(w, j)
\* an answer to the question k still stands for j's question: it is the same question
SameQuestion(w, j, k) == k = Key(w, j)

\* how far the answerer is, as the question needs it: it is only compared with the asker's step c (before it,
\* at it, past it)
Clamp(a, c) == IF a = NONE \/ c = NONE THEN a
               ELSE IF a > c THEN c + 1 ELSE IF a < c THEN (IF c - 1 < -1 THEN -1 ELSE c - 1) ELSE c

CAnswerOf(w, j) == [key |-> Key(w, j), col |-> w.collected]

\* the attempt an answer is of, as j takes it
AnsAttempt(w, j, a) == a.att
\* j's answer from x is one it may use: to its present question, of its own attempt
AnsOK(w, j, x) ==
    LET a == w.ans[j][x] IN a.key # <<>> /\ SameQuestion(w, j, a.key) /\ AnsAttempt(w, j, a) = w.attempt[j]
CansOK(w, j) == w.cans[j].key # <<>> /\ SameQuestion(w, j, w.cans[j].key)

\* j has heard a later life of x than the life l an answer was said in
LaterLife(w, j, x, l) == l # NONE /\ l < w.hl[j][x]

\* the world as node j has it: its own as it is; of each other believed node what that one answered (one with no
\* answer j may use counted absent); who holds the coordinator's role only as answered; the tokens collected as the
\* collector answered
AView(w, j) ==
    LET A == w.ans[j]
        own(x) == x = j \/ ~Believed(w, x)
    IN [w EXCEPT !.status = [x \in Nodes |-> IF own(x) THEN w.status[x] ELSE IF AnsOK(w, j, x) THEN "up" ELSE "failed"],
                 !.shard = [x \in Nodes |-> IF own(x) THEN w.shard[x] ELSE A[x].srv],
                 !.cache = [x \in Nodes |-> IF own(x) THEN w.cache[x] ELSE A[x].cache],
                 !.attempt = [x \in Nodes |-> IF own(x) THEN w.attempt[x] ELSE AnsAttempt(w, j, A[x])],
                 !.values = [x \in Nodes |-> IF own(x) THEN w.values[x] ELSE A[x].held],
                 !.storage = [x \in Nodes |-> IF own(x) THEN w.storage[x] ELSE {<<w.shard[j], c>> : c \in A[x].sto}],
                 !.role = {},
                 !.collected = IF CansOK(w, j) THEN w.cans[j].col ELSE 0,
                 !.stuck = {x \in Nodes : ~own(x) /\ A[x].stuck}]

\* every believed node and the collector have answered j's present question, in its attempt
AllAnswered(w, n) == (\A x \in Nodes \ {n} : Believed(w, x) => AnsOK(w, n, x)) /\ CansOK(w, n)

\* Node n is stuck: it follows the attempt, and either it does not go on (by its own position and the low watermark
\* it is told: no answers), or, by its own state as it is and its answers, what it does next it cannot do: with no
\* KV cache, the attempt's start is nowhere to be had; with one, the input of its next step is lost or the step's sum
\* cannot be had. A node at the request's last step is not stuck by answers
Stuck(w, n) ==
    LET q == w.shard[n]
        V == AView(w, n)
    IN /\ IsUp(w, n) /\ n \notin w.role /\ ~Ended(w) /\ w.attempt[n] = w.current
       /\ \/ ~GoesOn(w, n)
          \/ /\ AllAnswered(w, n)
             /\ IF w.cache[n] = NONE THEN ~StoredBelieved(V, q, w.start)
                ELSE w.cache[n] < L - 1 /\ ~CanProgressFrom(V, q, w.cache[n])

\* x's answer to the question k: what x says of itself now
AnswerOf(w, x, k) ==
    [key |-> k, srv |-> IF x \in w.role THEN NONE ELSE w.shard[x],
     cache |-> IF k = <<>> THEN w.cache[x] ELSE Clamp(w.cache[x], k[3]), att |-> w.attempt[x],
     held |-> IF k = <<>> \/ k[3] = NONE THEN {} ELSE {v \in w.values[x] : v[3] \in {k[3], k[3] + 1}},
     sto |-> IF k # <<>> /\ k[3] = NONE THEN {c \in CP : <<k[2], c>> \in w.storage[x]} ELSE {},
     life |-> w.life[x], stuck |-> Stuck(w, x)]

-----------------------------------------------------------------------------
(* What a node keeps, applied at once after every action. A node that is   *)
(* up keeps, until the request ends: a token not yet collected; a value in *)
(* retention, a part only until the node holds the sum it goes into.       *)
(* Values are the request's, not a shard's: a node keeps them when it      *)
(* leaves its shard. Storage keeps the completed checkpoint and later      *)
(* ones, and the attempt's start. A stopped or misjudged node's memory is  *)
(* not touched: it stands for what the others still believe it holds. The  *)
(* coordinator's role outlives the request.                                *)

W0 == [status |-> status, shard |-> shard, cache |-> cache, attempt |-> attempt, values |-> values, storage |-> storage, collected |-> collected,
       completed |-> completed, current |-> current, start |-> start, told |-> told, role |-> role, requestLocations |-> requestLocations,
       stops |-> stops, restarts |-> restarts, wipes |-> wipes, misjudgements |-> misjudgements, misjudgedTakeOvers |-> misjudgedTakeOvers,
       life |-> life, hl |-> hl, ans |-> ans, cans |-> cans, sans |-> sans,
       stuck |-> {}] \* who says it is stuck: known of an answer alone (AView)

Retains(w, lw, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.collected
       \/ /\ InRetention(lw, v[3])
          /\ v[1] = "part" => Sum(StageOf(v[2]), v[3], v[4]) \notin w.values[n]

DropValues(w) == LET lw == LowWatermark(w) IN
    /\ status' = w.status /\ shard' = w.shard /\ attempt' = w.attempt /\ collected' = w.collected /\ completed' = w.completed
    /\ current' = w.current /\ start' = w.start /\ requestLocations' = w.requestLocations
    /\ told' = lw
    /\ role' = w.role
    /\ stops' = w.stops /\ restarts' = w.restarts /\ wipes' = w.wipes /\ misjudgements' = w.misjudgements /\ misjudgedTakeOvers' = w.misjudgedTakeOvers
    /\ values' = [n \in Nodes |-> IF IsUp(w, n) THEN {v \in w.values[n] : Retains(w, lw, n, v)} ELSE w.values[n]]
    /\ cache' = [n \in Nodes |-> IF IsUp(w, n) /\ Ended(w) THEN NONE ELSE w.cache[n]]
    /\ storage' = [n \in Nodes |-> IF ~IsUp(w, n) THEN w.storage[n]
                              ELSE IF Ended(w) THEN {}
                              ELSE {qc \in w.storage[n] : qc[2] >= w.completed \/ qc[2] = w.start}]
    \* answers go void: j's once its question changes (W0 is the state before the action); x's once x is believed no
    \* more or a later life of it is heard; the coordinator's once the attempt changes
    /\ life' = w.life /\ hl' = w.hl
    /\ ans' = [j \in Nodes |-> [x \in Nodes |->
                IF Question(w, j) # Question(W0, j) \/ ~Believed(w, x) \/ LaterLife(w, j, x, w.ans[j][x].life)
                THEN NOANS ELSE w.ans[j][x]]]
    /\ cans' = [j \in Nodes |-> IF Question(w, j) # Question(W0, j) THEN NOCANS ELSE w.cans[j]]
    /\ sans' = [x \in Nodes |-> IF w.current # current \/ ~Believed(w, x) \/ LaterLife(w, REQ, x, w.sans[x].life)
                               THEN NOSANS ELSE w.sans[x]]



\* the farthest KV cache of shard q of the attempt among the nodes that are really up (memory, of a node that
\* follows the attempt, or storage; a node that took the coordinator's role over keeps its KV cache until it may
\* leave). A KV cache of an earlier attempt is dropped as its node follows
ActualProgress(w, q) ==
    MaxOf({-1} \cup {w.cache[n] : n \in {m \in Nodes : IsUp(w, m) /\ w.shard[m] = q /\ w.attempt[m] = w.current}}
               \cup {c \in CP : \E n \in Nodes : IsUp(w, n) /\ <<q, c>> \in w.storage[n]})

-----------------------------------------------------------------------------
\* a request begins with the nodes on any shards (where the requests before it left them) and, the coordinator a
\* role, at most one node holding it, which holds no KV cache of the request
Init ==
    /\ status = [n \in Nodes |-> "up"]
    /\ shard \in [Nodes -> Shards]
    /\ role \in IF ROLE THEN {{}} \cup {{n} : n \in Nodes} ELSE {{}}
    /\ cache = [n \in Nodes |-> IF n \in role THEN NONE ELSE -1]
    /\ attempt = [n \in Nodes |-> 0]
    /\ values = [n \in Nodes |-> {}]
    /\ storage = [n \in Nodes |-> {}]
    /\ collected = 0 /\ completed = -1 /\ current = 0 /\ start = -1 /\ told = -1 /\ requestLocations = Nodes
    /\ stops = 0 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0 /\ misjudgedTakeOvers = 0
    /\ life = [n \in Nodes |-> 0] /\ hl = [j \in Nodes \cup {REQ} |-> [x \in Nodes |-> 0]]
    /\ ans = [j \in Nodes |-> [x \in Nodes |-> NOANS]] /\ cans = [j \in Nodes |-> NOCANS]
    /\ sans = [x \in Nodes |-> NOSANS]
    /\ since = 0 /\ moved = FALSE

\* one start alone, for a world too large from every start: the nodes on the shards in turn (node n on n % (G * P)), and,
\* the coordinator a role, the last node holding it. What such a world shows is of this start only
InitOne == Init /\ shard = [n \in Nodes |-> Home(n)] /\ role = IF ROLE THEN {N - 1} ELSE {}

\* the moment a world is begun at (three stages, 6 nodes, 2 steps, a retention of 1, no restart), 13 steps from Init:
\* nodes 0 and 1 made both steps of stages 0 and 1, nodes 3 and 4 caught up with them, so they are past step 1 and hold
\* nothing of it, and nodes 0 and 1 stopped. Node 2 (stage 2) lacks what stage 1 hands on of step 1; node 5, the one
\* node of stage 1 before step 1, lacks what stage 0 handed on of it; and node 4 lacks nothing yet
InitCaughtUp ==
    /\ status = [n \in Nodes |-> IF n \in {0, 1} THEN "failed" ELSE "up"]
    /\ shard = [n \in Nodes |-> CASE n \in {0, 3} -> 0 [] n \in {1, 4, 5} -> 1 [] n = 2 -> 2]
    /\ role = {}
    /\ cache = [n \in Nodes |-> CASE n \in {0, 1} -> NONE [] n \in {3, 4} -> 1 [] n \in {2, 5} -> 0]
    /\ attempt = [n \in Nodes |-> 0]
    /\ values = [n \in Nodes |-> IF n = 2 THEN {Sum(2, 0, 0)} ELSE IF n = 5 THEN {Handed(1, 0)} ELSE {}]
    /\ storage = [n \in Nodes |-> {}]
    /\ collected = 1 /\ completed = -1 /\ current = 0 /\ start = -1 /\ told = 0 /\ requestLocations = Nodes
    /\ stops = 2 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0 /\ misjudgedTakeOvers = 0
    /\ life = [n \in Nodes |-> 0] /\ hl = [j \in Nodes \cup {REQ} |-> [x \in Nodes |-> 0]]
    /\ ans = [j \in Nodes |-> [x \in Nodes |-> NOANS]] /\ cans = [j \in Nodes |-> NOCANS]
    /\ sans = [x \in Nodes |-> NOSANS]
    /\ since = 0 /\ moved = FALSE

NoGhost == UNCHANGED <<since, moved>>
\* a fault: what follows it may cost another attempt
Fault == since' = 0 /\ UNCHANGED moved

-----------------------------------------------------------------------------
(* A node.                                                                 *)

\* node n is up and serves a shard (it does not hold the coordinator's role)
OnShard(n) == IsUp(W0, n) /\ n \notin role

\* the input of step i of stage g is there. The request is always there: the coordinator outside has it, and
\* with the coordinator a role the requester gives it to whoever asks; so are the tokens collected
\* the sum of round r of step i on stage g can be had by a node that makes the parts of the shards in X: the sum
\* itself, or every other shard's part
SumThere(w, g, i, r, X) == HeldUp(w, Sum(g, i, r)) \/ \A q \in ShardsOf(g) \ X : HeldUp(w, Part(q, i, r))

InputThere(w, g, i) ==
    IF g = 0 THEN i = 0 \/ TokenCollected(w, i - 1) \/ HeldUp(w, Sum(LAST, i - 1, 0))
    ELSE HeldUp(w, Handed(g - 1, i)) /\ (P > 1 => SumThere(w, g - 1, i, 1, {}))

\* what a node of a stage after the first holds once it took step i's input: with several shards a stage, the
\* handoff's sum (held, or added up of its parts); else nothing (what is handed on is used, not kept)
Took(q, i) == IF StageOf(q) > 0 /\ P > 1 THEN {Sum(StageOf(q) - 1, i, 1)} ELSE {}

\* what a node of shard q makes at step i besides the KV cache: on the last stage the sum (the token); before it
\* what every node of the stage hands on, and with several shards a stage the step's sum and the shard's part of the
\* handoff
Made(q, i) == IF StageOf(q) = LAST THEN {Sum(LAST, i, 0)}
              ELSE {Handed(StageOf(q), i)} \cup (IF P > 1 THEN {Sum(StageOf(q), i, 0), Part(q, i, 1)} ELSE {})

\* the sum of step i can be had by a node of shard q that makes its own part
OutputThere(w, q, i) == SumThere(w, StageOf(q), i, 0, {q})

\* step i is in flight: a node computes no step more than J past the low watermark (it keeps what it made of the
\* steps since, and its memory holds that many)
InFlight(w, i) == i <= LowWatermark(w) + J

\* the first half of step i, when there is an all-reduce: the node makes its part from S(q, i - 1) and the
\* input, when it cannot finish the step at once (another shard's part is missing and nobody has the sum)
MakePart(n, i) ==
    LET q == shard[n] IN
    /\ P > 1 /\ OnShard(n) /\ i \in Steps /\ cache[n] = i - 1 /\ InRetention(LowWatermark(W0), i)
    /\ InFlight(W0, i)
    /\ Part(q, i, 0) \notin values[n]
    /\ InputThere(W0, StageOf(q), i)
    /\ ~OutputThere(W0, q, i)
    /\ DropValues([W0 EXCEPT !.values[n] = @ \cup {Part(q, i, 0)} \cup Took(q, i)])
    /\ NoGhost

\* step i, from S(q, i - 1): its own part (made in its first half, or now from the input) and the sum (held,
\* or added up from the other shards' parts). With one shard a stage this is the whole step at once.
Finish(n, i) ==
    LET q == shard[n]
        g == StageOf(q)
    IN /\ OnShard(n) /\ i \in Steps /\ cache[n] = i - 1 /\ InFlight(W0, i)
       /\ Part(q, i, 0) \in values[n] \/ InputThere(W0, g, i)
       /\ OutputThere(W0, q, i)
       /\ DropValues([W0 EXCEPT !.cache[n] = i, !.values[n] = @ \cup Made(q, i) \cup (IF Part(q, i, 0) \in values[n] THEN {} ELSE Took(q, i))])
       /\ NoGhost

\* the values node n keeps as it comes to the attempt of world w: its tokens alone if it was in an earlier
\* one (each value after the start is made again in the new attempt, by its own shard)
ValuesFollowing(w, n) == IF w.attempt[n] < w.current THEN {v \in w.values[n] : IsToken(v)} ELSE w.values[n]

\* a node hears of a greater attempt and follows it: it drops its KV cache and its values but the tokens, and
\* takes the attempt's start if it can have it (a node holding the coordinator's role only notes the attempt)
Follow(n) ==
    /\ IsUp(W0, n) /\ attempt[n] < current
    /\ DropValues([W0 EXCEPT !.attempt[n] = current, !.values[n] = ValuesFollowing(W0, n),
                             !.cache[n] = IF n \notin role /\ CacheAvailable(W0, shard[n], start) THEN start ELSE NONE])
    /\ NoGhost

\* a node of the attempt with no KV cache takes the attempt's start (from storage, another node, or the
\* empty KV cache)
TakeStart(n) ==
    /\ OnShard(n) /\ attempt[n] = current /\ cache[n] = NONE
    /\ CacheAvailable(W0, shard[n], start)
    /\ DropValues([W0 EXCEPT !.cache[n] = start])
    /\ NoGhost

\* a node of the attempt with no KV cache, or more than a step behind node m of its shard in the attempt,
\* takes m's KV cache; on the last stage no farther than the tokens collected (the token of each step it skips is
\* the collector's already)
CatchUp(n, m) ==
    /\ OnShard(n) /\ OnShard(m) /\ m # n /\ shard[m] = shard[n]
    /\ attempt[n] = current /\ attempt[m] = current
    /\ cache[m] # NONE /\ (cache[n] = NONE \/ cache[m] > cache[n] + 1)
    /\ StageOf(shard[n]) = LAST => cache[m] < collected
    /\ DropValues([W0 EXCEPT !.cache[n] = cache[m]])
    /\ NoGhost

\* the protocol's core, without catching up: a world swaps it in ("CatchUp <- NoCatchUp")
NoCatchUp(n, m) == FALSE

\* a checkpoint is written to a node's storage
Save(n, m) ==
    LET q == shard[n] IN
    /\ OnShard(n) /\ IsUp(W0, m) /\ cache[n] \in CP /\ cache[n] >= completed /\ <<q, cache[n]>> \notin storage[m]
    /\ DropValues([W0 EXCEPT !.storage[m] = @ \cup {<<q, cache[n]>>}])
    /\ NoGhost

-----------------------------------------------------------------------------
(* The coordinator: the tokens collected, the assignments, the completed   *)
(* checkpoint and the attempt. Tokens need no coordinator: with the        *)
(* coordinator a role the requester takes them by name from any node. The  *)
(* other three need a coordinator that is up, until the request ends; the  *)
(* completed checkpoint and the attempt, one that holds the request.       *)

\* a coordinator is up: it assigns the nodes to shards, which are the devices' (the request is not needed)
CoordinatorUp == ~Ended(W0) /\ Tells(W0)
\* ... and it holds the request: it decides of it
CoordinatorThere == ~Ended(W0) /\ (~ROLE \/ \E c \in role : IsUp(W0, c) /\ c \in requestLocations)

CollectToken ==
    /\ collected < L /\ HeldUp(W0, Sum(LAST, collected, 0))
    /\ DropValues([W0 EXCEPT !.collected = collected + 1])
    /\ NoGhost

\* every shard's S(q, c) is in some believed node's storage, and the token of step c is collected: an attempt
\* from step c makes every later token, so every earlier one, and T(c), which stage 0 takes as its input,
\* must have been delivered
Advance(c) ==
    /\ CoordinatorThere
    /\ c \in CP /\ c > completed /\ c < collected
    /\ \A q \in Shards : \E n \in Nodes : Believed(W0, n) /\ <<q, c>> \in storage[n]
    /\ DropValues([W0 EXCEPT !.completed = c])
    /\ NoGhost

\* a shard is stalled: believed nodes serve it, each follows the attempt, and each says itself that it is stuck. The
\* coordinator concludes nothing of what is lost: it hears the nodes that lack it
ShardStalled(q) ==
    LET Q == {n \in Nodes : Believed(W0, n) /\ Serves(W0, n, q)}
    IN ~Ended(W0) /\ Q # {} /\ \A n \in Q : attempt[n] = current /\ Stuck(W0, n)

\* the coordinator wants a new attempt
RecomputeWanted == CoordinatorThere /\ \E q \in Shards : ShardStalled(q)

\* every believed node has answered the coordinator what it stores, in the attempt
StorageAnswered == \A x \in Nodes : Believed(W0, x) => sans[x].key = current

\* the start of a new attempt: the completed checkpoint if, by the answers, every shard's is in storage, else the
\* empty KV cache
NewStart == IF \A q \in Shards : completed = -1 \/ \E x \in Nodes : Believed(W0, x) /\ sans[x].key = current /\ <<q, completed>> \in sans[x].sto
            THEN completed ELSE -1

\* the start chosen is in no storage any more: one that answered that it holds it was emptied after it answered. The
\* coordinator cannot know it, as it decides by what it was answered
StartGone == NewStart # -1 /\ \E q \in Shards : \A x \in Nodes : Believed(W0, x) => <<q, completed>> \notin storage[x]

\* a shard is stalled: a new attempt, from its start; the low watermark told starts there. A fault that took the start
\* away after the answer is a later fault than this attempt, though it came before it in time
Recompute ==
    /\ RecomputeWanted /\ StorageAnswered
    /\ DropValues([W0 EXCEPT !.current = current + 1, !.start = NewStart, !.told = NewStart])
    /\ since' = (IF StartGone THEN 0 ELSE since + 1) /\ UNCHANGED moved

\* leaving a shard (the guard): the node holds no KV cache, or a believed node ranks before it (a farther KV cache,
\* then a lower id) by its answer to the node's present question, of the node's attempt, against the node's own
\* position as it is
Rank(w, n) == <<w.cache[n], -n>>
Before(a, b) == a[1] > b[1] \/ (a[1] = b[1] /\ a[2] > b[2])
\* the nodes n's leave goes by
GoesBy(n) == {m \in Nodes \ {n} : Believed(W0, m) /\ AnsOK(W0, n, m) /\ ans[n][m].srv = shard[n]
                                  /\ Before(<<ans[n][m].cache, -m>>, Rank(W0, n))}
LeaveOK(n) == cache[n] = NONE \/ GoesBy(n) # {}

\* n's leave is a later fault's: every node it goes by has stopped since it answered, or started again since and
\* n has not heard that later life
LaterFault(n) ==
    /\ cache[n] # NONE /\ GoesBy(n) # {}
    /\ \A m \in GoesBy(n) : ~IsUp(W0, m) \/ (life[m] # ans[n][m].life /\ hl[n][m] < life[m])

\* leaving shard q moved its farthest KV cache though every believed node of q is up (w2: after)
Moves(q, w2) == /\ \A m \in Nodes : (Believed(W0, m) /\ Serves(W0, m, q)) => IsUp(W0, m)
                /\ ActualProgress(w2, q) < ActualProgress(W0, q)

\* the coordinator assigns node n to shard p, which no believed node serves; the assignment carries the attempt,
\* which the node follows if it had not
Assign(n, p) ==
    LET q == shard[n]
        w2 == [W0 EXCEPT !.shard[n] = p, !.cache[n] = NONE, !.values[n] = ValuesFollowing(W0, n), !.attempt[n] = current]
    IN /\ OnShard(n) /\ p # q
       /\ ~\E m \in Nodes : Believed(W0, m) /\ Serves(W0, m, p)
       /\ CoordinatorUp /\ LeaveOK(n)
       /\ DropValues(w2)
       /\ moved' = (moved \/ (Moves(q, w2) /\ ~LaterFault(n)))
       /\ UNCHANGED since

-----------------------------------------------------------------------------
(* The coordinator as a role, a device's: it outlives the request. Every   *)
(* node holds the request and its tokens; a node that lacks them pulls     *)
(* them (the requester always has them). When no coordinator is heard, a   *)
(* node that can be spared takes the role over, whatever it holds of the   *)
(* request: it decides of a request once it holds it. It keeps its         *)
(* weights and values, and its KV cache until it may leave its shard (the  *)
(* guard), which the node that lets it be spared soon lets it. The nodes   *)
(* are in one order, the greatest id first: a coordinator that hears a     *)
(* coordinator earlier in it steps down and is on its shard again, with    *)
(* the KV cache it kept, if any. A coordinator that stops is heard until   *)
(* it is declared failed, so nobody takes over before then.                *)

\* the greatest id first: of a shard's nodes, those that can be spared (Spare) before its lowest
Order(n) == N - 1 - n
\* n can be spared: its shard keeps a believed node that ranks before it for good (the guard, LeaveOK, lets n go
\* then, at once or a step after n stops). Of the nodes that go on, each but the one of the lowest id, while a
\* lower one keeps up, a step behind it at most: not the guard's rank, which turns with each step, so that the
\* nodes after n in the order judge it as n does. A node that does not go on (left behind, past the retention)
\* computes no more: the rank stands, and it is spared for any node that ranks before it
Spare(n) == \E m \in Nodes \ {n} :
    /\ Believed(W0, m) /\ Serves(W0, m, shard[n])
    /\ IF GoesOn(W0, n) THEN m < n /\ GoesOn(W0, m) /\ attempt[m] = attempt[n] /\ cache[m] >= cache[n] - 1
       ELSE Before(Rank(W0, m), Rank(W0, n))
CoordinatorHeard == \E c \in role : Believed(W0, c)

\* any node that can be spared: which one, the other requests on the nodes may decide (one that one of them keeps
\* from being spared is not), so none is put first
TakeOver(n) ==
    /\ ROLE /\ ~Ended(W0) /\ OnShard(n) /\ ~CoordinatorHeard /\ Spare(n)
    /\ DropValues([W0 EXCEPT !.role = @ \cup {n}])
    /\ NoGhost

\* a misjudged silence: a node takes the role over while a coordinator is up (two coordinators)
EarlyTakeOver(n) ==
    /\ ROLE /\ misjudgedTakeOvers < MJ /\ ~Ended(W0) /\ OnShard(n) /\ CoordinatorHeard /\ Spare(n)
    /\ DropValues([W0 EXCEPT !.role = @ \cup {n}, !.misjudgedTakeOvers = @ + 1])
    /\ Fault

\* a coordinator drops the KV cache it kept as it took the role over, once it may leave its shard
LeaveKept(c) ==
    LET w2 == [W0 EXCEPT !.cache[c] = NONE] IN
    /\ c \in role /\ IsUp(W0, c) /\ cache[c] # NONE /\ LeaveOK(c)
    /\ DropValues(w2)
    /\ moved' = (moved \/ (Moves(shard[c], w2) /\ ~LaterFault(c)))
    /\ UNCHANGED since

StepDown(c) ==
    /\ c \in role /\ IsUp(W0, c)
    /\ \E d \in role \ {c} : IsUp(W0, d) /\ Order(d) < Order(c)
    /\ DropValues([W0 EXCEPT !.role = @ \ {c}])
    /\ NoGhost

PullRequest(n) ==
    /\ ROLE /\ ~Ended(W0) /\ IsUp(W0, n) /\ n \notin requestLocations
    /\ DropValues([W0 EXCEPT !.requestLocations = @ \cup {n}])
    /\ NoGhost

-----------------------------------------------------------------------------
(* Faults                                                                  *)

Stop(n) ==
    /\ IsUp(W0, n) /\ stops < F
    /\ DropValues([W0 EXCEPT !.status[n] = "stopped", !.stops = stops + 1])
    /\ Fault

\* the only timeout: a stopped node is declared failed
DeclareFailed(n) ==
    /\ status[n] = "stopped"
    /\ DropValues([W0 EXCEPT !.status[n] = "failed", !.cache[n] = NONE, !.values[n] = {}])
    /\ Fault

\* a node's process starts again on its home shard with an empty memory, in a new life; it knows no attempt yet
Restart(n) ==
    /\ status[n] # "up" /\ restarts < RS
    /\ DropValues([W0 EXCEPT !.status[n] = "up", !.shard[n] = Home(n), !.cache[n] = NONE, !.values[n] = {},
                         !.attempt[n] = 0, !.role = @ \ {n}, !.requestLocations = IF ROLE THEN @ \ {n} ELSE @, !.restarts = restarts + 1,
                         !.life[n] = @ + 1])
    /\ Fault

\* a node's storage is emptied (a disk lost)
Wipe(n) ==
    /\ IsUp(W0, n) /\ storage[n] # {} /\ wipes < WP
    /\ DropValues([W0 EXCEPT !.storage[n] = {}, !.wipes = wipes + 1])
    /\ Fault

\* a misjudgement: everyone declares node n failed while it is up. It is cut off and does nothing meanwhile;
\* what it holds is not believed, and its shard may be filled again.
Misjudge(n) ==
    /\ IsUp(W0, n) /\ misjudgements < HB
    /\ DropValues([W0 EXCEPT !.status[n] = "misjudged", !.misjudgements = misjudgements + 1])
    /\ Fault

\* the misjudged node is heard again, as it was. This is not a fault: nothing is lost.
HeardAgain(n) ==
    /\ status[n] = "misjudged"
    /\ DropValues([W0 EXCEPT !.status[n] = "up"])
    /\ NoGhost

-----------------------------------------------------------------------------
(* Questions and answers. An ask carries only its question and goes void  *)
(* with it, so an ask and its later answer are one action: x answers j's   *)
(* question at some moment while it stands, and j keeps the answer. j      *)
(* hears x's life with it.                                                 *)

\* x answers j's present question (x = REQ: the collector answers how many tokens it has); asked again only when the
\* answer would differ
Answer(x, j) ==
    /\ IsUp(W0, j) /\ Key(W0, j) # <<>>
    /\ IF x = REQ THEN cans[j] # CAnswerOf(W0, j) /\ DropValues([W0 EXCEPT !.cans[j] = CAnswerOf(W0, j)])
       ELSE /\ x # j /\ Believed(W0, x) /\ IsUp(W0, x) /\ ans[j][x] # AnswerOf(W0, x, Key(W0, j))
            /\ DropValues([W0 EXCEPT !.ans[j][x] = AnswerOf(W0, x, Key(W0, j)), !.hl[j][x] = life[x]])
    /\ NoGhost

\* x answers the coordinator, which wants a new attempt, what it stores
SAnswer(x) ==
    /\ RecomputeWanted /\ Believed(W0, x) /\ IsUp(W0, x)
    /\ sans[x] # [key |-> current, sto |-> storage[x], life |-> life[x]]
    /\ DropValues([W0 EXCEPT !.sans[x] = [key |-> current, sto |-> storage[x], life |-> life[x]], !.hl[REQ][x] = life[x]])
    /\ NoGhost

\* the first word of x's later life reaches j (or the coordinator)
HearLife(j, x) ==
    /\ (IF j = REQ THEN TRUE ELSE IsUp(W0, j)) /\ IsUp(W0, x) /\ hl[j][x] < life[x]
    /\ DropValues([W0 EXCEPT !.hl[j][x] = life[x]])
    /\ NoGhost

Asking ==
    \/ \E j \in Nodes : \E x \in Nodes \cup {REQ} : Answer(x, j)
    \/ \E x \in Nodes : SAnswer(x)
    \/ \E j \in Nodes \cup {REQ} : \E x \in Nodes : HearLife(j, x)

-----------------------------------------------------------------------------
Progress ==
    \/ \E n \in Nodes : \/ \E i \in Steps : MakePart(n, i) \/ Finish(n, i)
                        \/ Follow(n) \/ TakeStart(n)
                        \/ \E m \in Nodes : CatchUp(n, m) \/ Save(n, m)
                        \/ DeclareFailed(n)
                        \/ \E p \in Shards : Assign(n, p)
                        \/ TakeOver(n) \/ LeaveKept(n) \/ StepDown(n) \/ PullRequest(n)
    \/ CollectToken \/ Recompute \/ \E c \in CP : Advance(c)
    \/ Asking

Next == \/ Progress
        \/ \E n \in Nodes : Stop(n) \/ Restart(n) \/ Wipe(n) \/ Misjudge(n) \/ HeardAgain(n) \/ EarlyTakeOver(n)

Spec == Init /\ [][Next]_vars
\* ... from the one start
SpecOne == InitOne /\ [][Next]_vars
\* ... from the moment of InitCaughtUp
SpecCaughtUp == InitCaughtUp /\ [][Next]_vars
\* a world followed only until a new attempt starts (a CONSTRAINT)
FirstAttempt == current = 0

FairNode(n) ==
    /\ \A i \in Steps : WF_vars(MakePart(n, i)) /\ WF_vars(Finish(n, i))
    /\ WF_vars(Follow(n)) /\ WF_vars(TakeStart(n))
    /\ \A m \in Nodes : WF_vars(CatchUp(n, m)) /\ WF_vars(Save(n, m))
    /\ \A p \in Shards : WF_vars(Assign(n, p))
    /\ WF_vars(TakeOver(n)) /\ WF_vars(LeaveKept(n)) /\ WF_vars(StepDown(n)) /\ WF_vars(PullRequest(n))
FairCoordinator == WF_vars(CollectToken) /\ WF_vars(Recompute) /\ \A c \in CP : WF_vars(Advance(c))
FairAsking == /\ \A j \in Nodes : \A x \in Nodes \cup {REQ} : WF_vars(Answer(x, j))
              /\ \A x \in Nodes : WF_vars(SAnswer(x))
              /\ \A j \in Nodes \cup {REQ} : \A x \in Nodes : WF_vars(HearLife(j, x))

\* the protocol's acts are taken when they can be, and the only timeout fires: a stopped node is declared
\* failed in the end
Fairness == FairCoordinator /\ FairAsking /\ \A n \in Nodes : FairNode(n) /\ WF_vars(DeclareFailed(n))

FairSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

Finished == collected = L
\* enough nodes are up: one a shard, and one more for the coordinator when it is a role
Feasible == Cardinality({n \in Nodes : status[n] = "up"}) >= G * P + (IF ROLE THEN 1 ELSE 0)

\* no end state short of tokens in a feasible world
NoStall == Finished \/ ~Feasible \/ ENABLED Progress

\* liveness: if the world stays feasible from some time on, every token arrives
Live == <>[]Feasible => <>Finished

\* after the last fault (a misjudgement and a misjudged take-over among them), at most one attempt
\* starts: a fault costs at most one recomputation from the completed checkpoint. A storage emptied between its answer
\* and the attempt that starts by it counts as after that attempt (StartGone)
AtMostOneRecomputeAfterLastFault == since <= 1

\* with no fault, nothing is computed again: no attempt but the first
NoRecomputeWithoutAFault == stops + restarts + wipes + misjudgements + misjudgedTakeOvers = 0 => current = 0

\* leaving a shard never moves the farthest KV cache of the attempt of a shard whose believed nodes are all up, but
\* by a later fault (LaterFault)
NoMove == ~moved

\* a node of the last stage that is up and past a step holds that step's token until it is collected: a token held by
\* nobody is one no node of the last stage is past
LastStagePastHoldsToken ==
    \A n \in Nodes : (IsUp(W0, n) /\ n \notin role /\ StageOf(shard[n]) = LAST /\ cache[n] # NONE) =>
        \A i \in collected .. cache[n] : Sum(LAST, i, 0) \in values[n]

\* a new attempt starts only while every shard has a believed node on it (a shard with none is Assign's)
RecomputeOnlyWhenServed == [][current' # current => \A q \in Shards : \E n \in Nodes : Believed(W0, n) /\ Serves(W0, n, q)]_vars

\* once every token is collected, no node that is up keeps anything of the request but the request
NothingLeft == Finished => \A n \in Nodes : IsUp(W0, n) => cache[n] = NONE /\ values[n] = {} /\ storage[n] = {}

\* the tokens grow one at a time (Ideal's safety; the bits are right because a value's name fixes them)
I == INSTANCE Ideal WITH delivered <- collected, correct <- TRUE
IdealSafe == I!SafeSpec
IdealLive == <>[]Feasible => I!Answered

=============================================================================
