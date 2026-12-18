----------------------------- MODULE Integrated -----------------------------
(***************************************************************************)
(* The integrated model of the protocol: one model with no exceptions. One *)
(* request is a graph of named values, and every bit of a value is fixed   *)
(* by its name, so a value can be taken from anyone who has it and made    *)
(* again on any node.                                                      *)
(*                                                                         *)
(* A shard that has lost its state cannot go on by itself: under tensor    *)
(* parallelism its next step needs its stage's all-reduces, and nobody     *)
(* keeps them for long. So the request is recomputed: the client starts a  *)
(* new attempt, and every node starts again from the attempt's start, the  *)
(* common checkpoint or the empty state. The pipeline from stage 0 is the  *)
(* smallest computation whose input is always there (the tokens), and with *)
(* one request at a time the stages after the lost shard's recompute in    *)
(* its shadow, so the whole request starts again.                          *)
(*                                                                         *)
(* One concept says when. A value is at a dead end when no believed node   *)
(* holds it and no node will make it in the attempt. A node whose next     *)
(* step needs a value at a dead end cannot go on. A shard none of whose    *)
(* nodes can go on, nor could from the attempt's start, is stuck, and a    *)
(* stuck shard makes the client recompute. Each node sees a dead end      *)
(* itself, by asking the nodes that may hold the value: one with no state  *)
(* asks of the attempt's start and of the first step from it. Everything   *)
(* else (the window of kept values, catching up from a node of the same    *)
(* shard, checkpoints) makes recomputing rarer or shorter. A node that     *)
(* follows a new attempt drops its values but the tokens: every shard's    *)
(* front is at the start then, so each value after it is made again.       *)
(*                                                                         *)
(* Values. S(q, i): the state of shard q after step i (S(q, -1) is the     *)
(* empty state); a node holds one state. Part(q, i): shard q's partial sum *)
(* of step i, made from S(q, i - 1) and the step's input. Sum(g, i): the   *)
(* sum of stage g's parts of step i; it is what step i hands on, and on    *)
(* the last stage the token T(i). The input of step i of stage g is the    *)
(* request (g = 0, i = 0), T(i - 1) (g = 0) or Sum(g - 1, i). With one     *)
(* shard a stage there is no all-reduce and Part never appears.            *)
(*                                                                         *)
(* The evidence is the world's, stale in the ways the real one is: a node  *)
(* that has stopped is believed to hold what it held until it is judged    *)
(* gone; a node that is up may be judged gone by mistake and heard again   *)
(* later; a node hears of a new attempt some time after it starts.         *)
(*                                                                         *)
(* The client is either outside the network and never fails (ROLE =        *)
(* FALSE), or a role that a node takes on (ROLE = TRUE). It keeps five     *)
(* things: the tokens collected, the assignments, the common checkpoint,   *)
(* the attempt and the window it told in the attempt.                      *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    G,      \* stages
    P,      \* shards per stage: shard q is of stage q \div P
    N,      \* nodes; node n's home shard is n % (G * P)
    L,      \* steps (tokens) of the request
    K,      \* the window: a node drops a value of step i once every shard's front is K steps past it
    CP,     \* the checkpoint steps
    F, RS,  \* at most F stops, at most RS restarts
    WP,     \* at most WP storage wipes
    HB,     \* at most HB misjudgements: a node that is up is judged gone by everyone
    ROLE,   \* TRUE: the client is a role a node takes on; FALSE: a client outside that never fails
    MJ      \* at most MJ take-overs while a client is there (a misjudged silence: two clients)

ASSUME /\ G \in Nat \ {0} /\ P \in Nat \ {0} /\ N >= G * P /\ L \in Nat \ {0}
       /\ K \in Nat \ {0} /\ CP \subseteq 0 .. L - 1
       /\ F \in Nat /\ RS \in Nat /\ WP \in Nat /\ HB \in Nat /\ ROLE \in BOOLEAN /\ MJ \in Nat

VARIABLES
    status, \* status[n]: "up"; "dead" (stopped, not yet judged gone); "gone"; "hidden" (up, judged gone)
    shard,  \* shard[n]: the shard whose weights the node has; it serves it unless it holds the client's role
    st,     \* st[n]: the step i of the state S(shard[n], i) it holds (-1: the empty state; NONE: none)
    att,    \* att[n]: the attempt it follows
    vals,   \* vals[n]: the sums and parts it holds
    sto,    \* sto[n]: the checkpoints <<q, c>> in its storage (they survive a stop, not a wipe)
    ct,     \* tokens collected (T(0) .. T(ct - 1)): by the client, or with the client a role by the requester
    fr,     \* the common checkpoint (-1: the empty state)
    cur,    \* the request's attempt, as the client started it
    start,  \* the attempt's start (-1: the empty state)
    told,   \* the window in the attempt: the greatest least of the shards' fronts the client told in it
    role,   \* the nodes that hold the client's role
    req,    \* the nodes that hold the request and its tokens
    fu, ru, wu, hu, mu, \* stops, restarts, wipes, misjudgements and misjudged take-overs so far
    since,  \* ghost: attempts started since the last fault
    moved   \* ghost: a node left a shard whose believed nodes are all up and moved its farthest state

vars == <<status, shard, st, att, vals, sto, ct, fr, cur, start, told, role, req, fu, ru, wu, hu, mu, since, moved>>

NONE == -2
Nodes == 0 .. N - 1
Stages == 0 .. G - 1
Shards == 0 .. G * P - 1
Steps == 0 .. L - 1
LAST == G - 1
StageOf(q) == q \div P
ShardsOf(g) == {q \in Shards : StageOf(q) = g}
Home(n) == n % (G * P)

Sum(g, i) == <<"sum", g, i>>
Part(q, i) == <<"part", q, i>>
\* a token: the last stage's sum of a step
IsToken(v) == v[1] = "sum" /\ v[2] = G - 1

MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m
MinOf(T) == CHOOSE m \in T : \A y \in T : m <= y

-----------------------------------------------------------------------------
(* What the evidence says, over a world w (a record of the variables).    *)

Believed(w, n) == w.status[n] \in {"up", "dead"}
IsUp(w, n) == w.status[n] = "up"
\* n serves shard q: it has q's weights and does not hold the client's role
Serves(w, n, q) == w.shard[n] = q /\ n \notin w.role

\* the request has ended: every token is collected
Ended(w) == w.ct = L

\* T(i) is collected: the client and the requester hold it for good. It is stage 0's input of step i + 1; it does
\* not stand in for the last stage's sum of step i, which a shard of the last stage needs to make the step again
\* (with several shards a stage, the sums of its all-reduces)
TokenCollected(w, i) == i < w.ct
HeldUp(w, v) == \E n \in Nodes : IsUp(w, n) /\ v \in w.vals[n]
HeldBelieved(w, v) == \E n \in Nodes : Believed(w, n) /\ v \in w.vals[n]

\* S(q, k) can be had now from a node that is up (its memory, serving q; or its storage); -1 always
StateAvailable(w, q, k) ==
    k = -1 \/ \E m \in Nodes : IsUp(w, m) /\ ((Serves(w, m, q) /\ w.st[m] = k) \/ <<q, k>> \in w.sto[m])

\* S(q, k) is in the storage of a believed node (as the client sees the checkpoints); -1 always
StoredBelieved(w, q, k) == k = -1 \/ \E m \in Nodes : Believed(w, m) /\ <<q, k>> \in w.sto[m]

\* the step node n works from in the attempt: its state, if it follows the attempt and holds one;
\* otherwise the attempt's start, which it will take
WorksFrom(w, n) == IF w.att[n] = w.cur /\ w.st[n] # NONE THEN w.st[n] ELSE w.start

\* the front of shard q in the attempt: the farthest step a believed node of it works from, and the attempt's
\* start for a shard no believed node serves (the node assigned to it will work from there). A shard's front
\* moves only forward in an attempt but at a fault.
ShardFront(w, q) == MaxOf({w.start} \cup {WorksFrom(w, n) : n \in {m \in Nodes : Believed(w, m) /\ Serves(w, m, q)}})

\* shard q will make its part (or, with one shard a stage, the sum) of step i in the attempt: its front is
\* before step i. A node behind the front takes the front's whole state; it does not count on the steps
\* in between being made again.
WillMake(w, q, i) == ShardFront(w, q) < i

\* shard q's part of step i is at a dead end: no believed node holds it and the shard will not make it
PartDeadEnd(w, q, i) == ~HeldBelieved(w, Part(q, i)) /\ ~WillMake(w, q, i)

\* Sum(g, i) is at a dead end: no believed node holds it, and some shard's part of it is at a dead end
SumDeadEnd(w, g, i) == ~HeldBelieved(w, Sum(g, i)) /\ \E q \in ShardsOf(g) : PartDeadEnd(w, q, i)

\* the input of step i of stage g is at a dead end (the request never is)
InputDeadEnd(w, g, i) ==
    IF g = 0 THEN i > 0 /\ ~TokenCollected(w, i - 1) /\ SumDeadEnd(w, LAST, i - 1)
    ELSE SumDeadEnd(w, g - 1, i)

\* a node of shard q that holds S(q, j) can go on: the next step's input is not at a dead end, and its sum
\* is held or no other shard's part of it is at a dead end (the node makes its own)
CanGoOnFrom(w, q, j) ==
    /\ ~InputDeadEnd(w, StageOf(q), j + 1)
    /\ \/ HeldBelieved(w, Sum(StageOf(q), j + 1))
       \/ \A q2 \in ShardsOf(StageOf(q)) \ {q} : ~PartDeadEnd(w, q2, j + 1)

\* what stage g hands on after step i is still to be used: on the last stage, a token not yet collected;
\* otherwise a shard of the next stage will make step i
OutputUsed(w, g, i) == IF g = LAST THEN i >= w.ct ELSE \E q \in ShardsOf(g + 1) : WillMake(w, q, i)

\* shard q must make step i: its stage's output of step i is still to be used, and no believed node holds
\* that output or the shard's part of it
MustMake(w, q, i) ==
    /\ OutputUsed(w, StageOf(q), i)
    /\ ~HeldBelieved(w, Sum(StageOf(q), i))
    /\ ~HeldBelieved(w, Part(q, i))

\* the least of the shards' fronts, which the client tells
LeastFront(w) == MinOf({ShardFront(w, q) : q \in Shards})

\* the window: the greatest least front told in the attempt (a node takes only a greater one); it starts at the
\* attempt's start and does not go back in it, when a fault takes a shard's front back
Window(w) == MaxOf({w.told, LeastFront(w)})

\* node n of shard q can go on toward step i0, as it sees itself: it works from before step i0 (its state, or with
\* none the attempt's start, which it can have), and neither the next step's input nor its sum is at a dead end. A
\* node with no state asks of the start and of the first step from it while it gets its shard's weights
NodeCanGoOn(w, n, q, i0) ==
    /\ WorksFrom(w, n) < i0
    /\ w.st[n] # NONE \/ StoredBelieved(w, q, w.start)
    /\ CanGoOnFrom(w, q, WorksFrom(w, n))

\* shard q is stuck: it must make a step, believed nodes serve it and all of them follow the attempt, and none of
\* them can go on toward the earliest step it must make (a shard no believed node serves is Fill's)
Stuck(w, q) ==
    LET W == {i \in Steps : MustMake(w, q, i)}
        i0 == CHOOSE i \in W : \A j \in W : i <= j
        Q == {n \in Nodes : Believed(w, n) /\ Serves(w, n, q)}
    IN /\ ~Ended(w)
       /\ W # {}
       /\ Q # {}
       /\ \A n \in Q : w.att[n] = w.cur
       /\ ~\E n \in Q : NodeCanGoOn(w, n, q, i0)

\* within the window: a value of step i is kept until every shard's front has been K steps past it in the attempt.
\* Only a shard that has not passed step i can use it; a node behind its shard's front takes the front's whole state.
InWindow(w, i) == i > Window(w) - K

-----------------------------------------------------------------------------
(* What a node keeps, applied at once after every action. A node that is  *)
(* up keeps, until the request ends: a token not yet collected; a value   *)
(* within the window, a part only until the node holds the sum it goes    *)
(* into. Values are the request's, not a shard's: a node keeps them when  *)
(* it leaves its shard. Storage keeps the common checkpoint and later     *)
(* ones, and the attempt's start. A stopped or hidden node's memory is    *)
(* not touched: it stands for what the others still believe it holds. The *)
(* client's role ends with the request.                                   *)

Keeps(w, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.ct
       \/ /\ InWindow(w, v[3])
          /\ v[1] = "part" => Sum(StageOf(v[2]), v[3]) \notin w.vals[n]

DropValues(w) ==
    /\ status' = w.status /\ shard' = w.shard /\ att' = w.att /\ ct' = w.ct /\ fr' = w.fr
    /\ cur' = w.cur /\ start' = w.start /\ req' = w.req
    /\ told' = Window(w)
    /\ role' = IF Ended(w) THEN {} ELSE w.role
    /\ fu' = w.fu /\ ru' = w.ru /\ wu' = w.wu /\ hu' = w.hu /\ mu' = w.mu
    /\ vals' = [n \in Nodes |-> IF IsUp(w, n) THEN {v \in w.vals[n] : Keeps(w, n, v)} ELSE w.vals[n]]
    /\ st' = [n \in Nodes |-> IF IsUp(w, n) /\ Ended(w) THEN NONE ELSE w.st[n]]
    /\ sto' = [n \in Nodes |-> IF ~IsUp(w, n) THEN w.sto[n]
                              ELSE IF Ended(w) THEN {}
                              ELSE {qc \in w.sto[n] : qc[2] >= w.fr \/ qc[2] = w.start}]

W0 == [status |-> status, shard |-> shard, st |-> st, att |-> att, vals |-> vals, sto |-> sto, ct |-> ct,
       fr |-> fr, cur |-> cur, start |-> start, told |-> told, role |-> role, req |-> req,
       fu |-> fu, ru |-> ru, wu |-> wu, hu |-> hu, mu |-> mu]

\* the farthest state of shard q among the nodes that are really up (memory or storage)
ActualFront(w, q) ==
    MaxOf({-1} \cup {w.st[n] : n \in {m \in Nodes : IsUp(w, m) /\ Serves(w, m, q)}}
               \cup {c \in CP : \E n \in Nodes : IsUp(w, n) /\ <<q, c>> \in w.sto[n]})

-----------------------------------------------------------------------------
Init ==
    /\ status = [n \in Nodes |-> "up"]
    /\ shard = [n \in Nodes |-> Home(n)]
    /\ st = [n \in Nodes |-> -1]
    /\ att = [n \in Nodes |-> 0]
    /\ vals = [n \in Nodes |-> {}]
    /\ sto = [n \in Nodes |-> {}]
    /\ ct = 0 /\ fr = -1 /\ cur = 0 /\ start = -1 /\ told = -1 /\ role = {} /\ req = Nodes
    /\ fu = 0 /\ ru = 0 /\ wu = 0 /\ hu = 0 /\ mu = 0
    /\ since = 0 /\ moved = FALSE

NoGhost == UNCHANGED <<since, moved>>
\* a fault: what follows it may cost another attempt
Fault == since' = 0 /\ UNCHANGED moved

-----------------------------------------------------------------------------
(* A node.                                                                *)

\* node n is up and serves a shard (it does not hold the client's role)
OnShard(n) == IsUp(W0, n) /\ n \notin role

\* the input of step i of stage g is there. The request is always there: the client outside has it, and
\* with the client a role the requester gives it to whoever asks; so are the tokens collected
InputThere(w, g, i) ==
    IF g = 0 THEN i = 0 \/ TokenCollected(w, i - 1) \/ HeldUp(w, Sum(LAST, i - 1))
    ELSE HeldUp(w, Sum(g - 1, i))

\* the sum of step i can be had by a node of shard q that makes its own part: the sum itself, or every
\* other shard's part
SumThere(w, q, i) ==
    HeldUp(w, Sum(StageOf(q), i)) \/ \A q2 \in ShardsOf(StageOf(q)) \ {q} : HeldUp(w, Part(q2, i))

\* the first half of step i, when there is an all-reduce: the node makes its part from S(q, i - 1) and the
\* input, when it cannot finish the step at once (another shard's part is missing and nobody has the sum)
Half(n, i) ==
    LET q == shard[n] IN
    /\ P > 1 /\ OnShard(n) /\ i \in Steps /\ st[n] = i - 1 /\ InWindow(W0, i)
    /\ Part(q, i) \notin vals[n]
    /\ InputThere(W0, StageOf(q), i)
    /\ ~SumThere(W0, q, i)
    /\ DropValues([W0 EXCEPT !.vals[n] = @ \cup {Part(q, i)}])
    /\ NoGhost

\* step i, from S(q, i - 1): its own part (made in its first half, or now from the input) and the sum (held,
\* or added up from the other shards' parts). With one shard a stage this is the whole step at once.
Finish(n, i) ==
    LET q == shard[n]
        g == StageOf(q)
    IN /\ OnShard(n) /\ i \in Steps /\ st[n] = i - 1
       /\ Part(q, i) \in vals[n] \/ InputThere(W0, g, i)
       /\ SumThere(W0, q, i)
       /\ DropValues([W0 EXCEPT !.st[n] = i, !.vals[n] = @ \cup {Sum(g, i)}])
       /\ NoGhost

\* the values node n keeps as it comes to the attempt of world w: its tokens alone if it was in an earlier
\* one (each value after the start is made again in the new attempt, by its own shard)
ValuesFollowing(w, n) == IF w.att[n] < w.cur THEN {v \in w.vals[n] : IsToken(v)} ELSE w.vals[n]

\* a node hears of a greater attempt and follows it: it drops its state and its values but the tokens, and
\* takes the attempt's start if it can have it (a node holding the client's role only notes the attempt)
Follow(n) ==
    /\ IsUp(W0, n) /\ att[n] < cur
    /\ DropValues([W0 EXCEPT !.att[n] = cur, !.vals[n] = ValuesFollowing(W0, n),
                             !.st[n] = IF n \notin role /\ StateAvailable(W0, shard[n], start) THEN start ELSE NONE])
    /\ NoGhost

\* a node of the attempt with no state takes the attempt's start (from storage, another node, or the
\* empty state)
TakeStart(n) ==
    /\ OnShard(n) /\ att[n] = cur /\ st[n] = NONE
    /\ StateAvailable(W0, shard[n], start)
    /\ DropValues([W0 EXCEPT !.st[n] = start])
    /\ NoGhost

\* a node of the attempt with no state, or more than a step behind node m of its shard in the attempt,
\* takes m's whole state
CatchUp(n, m) ==
    /\ OnShard(n) /\ OnShard(m) /\ m # n /\ shard[m] = shard[n]
    /\ att[n] = cur /\ att[m] = cur
    /\ st[m] # NONE /\ (st[n] = NONE \/ st[m] > st[n] + 1)
    /\ DropValues([W0 EXCEPT !.st[n] = st[m]])
    /\ NoGhost

\* a checkpoint is written to a node's storage
Save(n, m) ==
    LET q == shard[n] IN
    /\ OnShard(n) /\ IsUp(W0, m) /\ st[n] \in CP /\ st[n] >= fr /\ <<q, st[n]>> \notin sto[m]
    /\ DropValues([W0 EXCEPT !.sto[m] = @ \cup {<<q, st[n]>>}])
    /\ NoGhost

-----------------------------------------------------------------------------
(* The client: the tokens collected, the assignments, the common          *)
(* checkpoint and the attempt. Tokens need no client: with the client a   *)
(* role the requester takes them by name from any node. The other three   *)
(* need a client that is up, until the request ends.                      *)

ClientThere == ~Ended(W0) /\ (~ROLE \/ \E c \in role : IsUp(W0, c))

Tok ==
    /\ ct < L /\ HeldUp(W0, Sum(LAST, ct))
    /\ DropValues([W0 EXCEPT !.ct = ct + 1])
    /\ NoGhost

\* every shard's S(q, c) is in some believed node's storage, and the token of step c is collected: an attempt
\* from step c makes every later token, so every earlier one, and T(c), which stage 0 takes as its input,
\* must have been delivered
Advance(c) ==
    /\ ClientThere
    /\ c \in CP /\ c > fr /\ c < ct
    /\ \A q \in Shards : \E n \in Nodes : Believed(W0, n) /\ <<q, c>> \in sto[n]
    /\ DropValues([W0 EXCEPT !.fr = c])
    /\ NoGhost

\* the start of a new attempt: the common checkpoint if every shard's is in storage, else the empty state
NewStart == IF \A q \in Shards : StoredBelieved(W0, q, fr) THEN fr ELSE -1

\* a shard is stuck: a new attempt, from its start; the window told starts there
Recompute ==
    /\ ClientThere
    /\ \E q \in Shards : Stuck(W0, q)
    /\ DropValues([W0 EXCEPT !.cur = cur + 1, !.start = NewStart, !.told = NewStart])
    /\ since' = since + 1 /\ UNCHANGED moved

\* leaving a shard (the guard): the node holds no state, or a believed node of the same shard ranks
\* before it (a farther state, then a lower id)
Rank(w, n) == <<w.st[n], -n>>
Before(a, b) == a[1] > b[1] \/ (a[1] = b[1] /\ a[2] > b[2])
LeaveOK(n) ==
    \/ st[n] = NONE
    \/ \E m \in Nodes \ {n} : Believed(W0, m) /\ Serves(W0, m, shard[n]) /\ Before(Rank(W0, m), Rank(W0, n))

\* leaving shard q moved its farthest state though every believed node of q is up (w2: after)
Moves(q, w2) == /\ \A m \in Nodes : (Believed(W0, m) /\ Serves(W0, m, q)) => IsUp(W0, m)
                /\ ActualFront(w2, q) < ActualFront(W0, q)

\* the client assigns node n to shard p, which no believed node serves; the assignment carries the attempt,
\* which the node follows if it had not
Fill(n, p) ==
    LET q == shard[n]
        w2 == [W0 EXCEPT !.shard[n] = p, !.st[n] = NONE, !.vals[n] = ValuesFollowing(W0, n), !.att[n] = cur]
    IN /\ OnShard(n) /\ p # q
       /\ ~\E m \in Nodes : Believed(W0, m) /\ Serves(W0, m, p)
       /\ ClientThere /\ LeaveOK(n)
       /\ DropValues(w2)
       /\ moved' = (moved \/ Moves(q, w2))
       /\ UNCHANGED since

-----------------------------------------------------------------------------
(* The client as a role. Every node holds the request and its tokens; a   *)
(* node that lacks them pulls them (the requester always has them). The   *)
(* nodes are in one order, fixed by the request's name (here their ids).  *)
(* When no client is heard, the first node in the order that holds the    *)
(* request and can be spared takes the role over: it leaves its shard as  *)
(* if assigned (the guard), drops the request's state and keeps its       *)
(* weights and values. A client that hears a client earlier in the order  *)
(* yields and is on its shard again, with no state. A client that stops   *)
(* is heard until it is judged gone, so nobody takes over before then.    *)

Order(n) == n
Spare(n) == LeaveOK(n)
ClientHeard == \E c \in role : Believed(W0, c)
ReqTaker(n) == TRUE

TakeOver(n) ==
    LET w2 == [W0 EXCEPT !.role = @ \cup {n}, !.st[n] = NONE] IN
    /\ ROLE /\ ~Ended(W0) /\ OnShard(n) /\ n \in req /\ ~ClientHeard /\ Spare(n)
    /\ \A m \in Nodes : Order(m) < Order(n) => ~(OnShard(m) /\ m \in req /\ Spare(m))
    /\ DropValues(w2)
    /\ moved' = (moved \/ Moves(shard[n], w2))
    /\ UNCHANGED since

\* a misjudged silence: a node takes the role over while a client is there (two clients)
EarlyTakeOver(n) ==
    LET w2 == [W0 EXCEPT !.role = @ \cup {n}, !.st[n] = NONE, !.mu = @ + 1] IN
    /\ ROLE /\ mu < MJ /\ ~Ended(W0) /\ OnShard(n) /\ n \in req /\ ClientHeard /\ Spare(n)
    /\ DropValues(w2)
    /\ moved' = (moved \/ Moves(shard[n], w2))
    /\ since' = 0

Yield(c) ==
    /\ c \in role /\ IsUp(W0, c)
    /\ \E d \in role \ {c} : IsUp(W0, d) /\ Order(d) < Order(c)
    /\ DropValues([W0 EXCEPT !.role = @ \ {c}])
    /\ NoGhost

PullReq(n) ==
    /\ ROLE /\ ~Ended(W0) /\ IsUp(W0, n) /\ n \notin req /\ ReqTaker(n)
    /\ DropValues([W0 EXCEPT !.req = @ \cup {n}])
    /\ NoGhost

-----------------------------------------------------------------------------
(* Faults                                                                 *)

Stop(n) ==
    /\ IsUp(W0, n) /\ fu < F
    /\ DropValues([W0 EXCEPT !.status[n] = "dead", !.fu = fu + 1])
    /\ Fault

\* the only timeout: a stopped node is judged gone
Gone(n) ==
    /\ status[n] = "dead"
    /\ DropValues([W0 EXCEPT !.status[n] = "gone", !.st[n] = NONE, !.vals[n] = {}])
    /\ Fault

\* a node's process starts again on its home shard with an empty memory; it knows no attempt yet
Restart(n) ==
    /\ status[n] # "up" /\ ru < RS
    /\ DropValues([W0 EXCEPT !.status[n] = "up", !.shard[n] = Home(n), !.st[n] = NONE, !.vals[n] = {},
                         !.att[n] = 0, !.role = @ \ {n}, !.req = IF ROLE THEN @ \ {n} ELSE @, !.ru = ru + 1])
    /\ Fault

\* a node's storage is emptied (a disk lost)
Wipe(n) ==
    /\ IsUp(W0, n) /\ sto[n] # {} /\ wu < WP
    /\ DropValues([W0 EXCEPT !.sto[n] = {}, !.wu = wu + 1])
    /\ Fault

\* a misjudgement: everyone judges node n gone while it is up. It is cut off and does nothing meanwhile;
\* what it holds is not believed, and its shard may be filled again.
Hide(n) ==
    /\ IsUp(W0, n) /\ hu < HB
    /\ DropValues([W0 EXCEPT !.status[n] = "hidden", !.hu = hu + 1])
    /\ Fault

\* the hidden node is heard again, as it was. This is not a fault: nothing is lost.
Show(n) ==
    /\ status[n] = "hidden"
    /\ DropValues([W0 EXCEPT !.status[n] = "up"])
    /\ NoGhost

-----------------------------------------------------------------------------
Progress ==
    \/ \E n \in Nodes : \/ \E i \in Steps : Half(n, i) \/ Finish(n, i)
                        \/ Follow(n) \/ TakeStart(n)
                        \/ \E m \in Nodes : CatchUp(n, m) \/ Save(n, m)
                        \/ Gone(n)
                        \/ \E p \in Shards : Fill(n, p)
                        \/ TakeOver(n) \/ Yield(n) \/ PullReq(n)
    \/ Tok \/ Recompute \/ \E c \in CP : Advance(c)

Next == \/ Progress
        \/ \E n \in Nodes : Stop(n) \/ Restart(n) \/ Wipe(n) \/ Hide(n) \/ Show(n) \/ EarlyTakeOver(n)

Spec == Init /\ [][Next]_vars

FairNode(n) ==
    /\ \A i \in Steps : WF_vars(Half(n, i)) /\ WF_vars(Finish(n, i))
    /\ WF_vars(Follow(n)) /\ WF_vars(TakeStart(n))
    /\ \A m \in Nodes : WF_vars(CatchUp(n, m)) /\ WF_vars(Save(n, m))
    /\ \A p \in Shards : WF_vars(Fill(n, p))
    /\ WF_vars(TakeOver(n)) /\ WF_vars(Yield(n)) /\ WF_vars(PullReq(n))
FairClient == WF_vars(Tok) /\ WF_vars(Recompute) /\ \A c \in CP : WF_vars(Advance(c))

\* the protocol's acts are taken when they can be, and the only timeout fires: a stopped node is judged
\* gone in the end
Fairness == FairClient /\ \A n \in Nodes : FairNode(n) /\ WF_vars(Gone(n))

FairSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                             *)

Finished == ct = L
\* enough nodes are up: one a shard, and one more for the client when it is a role
Feasible == Cardinality({n \in Nodes : status[n] = "up"}) >= G * P + (IF ROLE THEN 1 ELSE 0)

\* no end state short of tokens in a feasible world
NoStall == Finished \/ ~Feasible \/ ENABLED Progress

\* liveness: if the world stays feasible from some time on, every token arrives
Live == <>[]Feasible => <>Finished

\* after the last fault (a misjudgement and a misjudged take-over among them), at most one attempt
\* starts: a fault costs at most one recomputation from the common checkpoint
AtMostOneRecomputeAfterLastFault == since <= 1

\* leaving a shard never moves the farthest state of a shard whose believed nodes are all up
NoMove == ~moved

\* once every token is collected, no node that is up keeps anything of the request but the request
NothingLeft == Finished => \A n \in Nodes : IsUp(W0, n) => st[n] = NONE /\ vals[n] = {} /\ sto[n] = {}

\* the tokens grow one at a time (Ideal's safety; the bits are right because a value's name fixes them)
I == INSTANCE Ideal WITH delivered <- ct, good <- TRUE
IdealSafe == I!SafeSpec
IdealLive == <>[]Feasible => I!Answered

-----------------------------------------------------------------------------
(* Broken variants, swapped in by a .cfg ("Op <- Other"); each must be    *)
(* caught.                                                                *)

\* the client counts a shard stuck while some of its nodes have not heard of the attempt
StuckCountingUnheard(w, q) ==
    LET W == {i \in Steps : MustMake(w, q, i)}
        i0 == CHOOSE i \in W : \A j \in W : i <= j
        Q == {n \in Nodes : Believed(w, n) /\ Serves(w, n, q)}
    IN /\ ~Ended(w)
       /\ W # {}
       /\ Q # {}
       /\ ~\E n \in Q : w.att[n] = w.cur /\ NodeCanGoOn(w, n, q, i0)

\* a new attempt starts from the common checkpoint whether or not every shard's is in storage
RecomputeFromCommonAlways ==
    /\ ClientThere
    /\ \E q \in Shards : Stuck(W0, q)
    /\ DropValues([W0 EXCEPT !.cur = cur + 1, !.start = fr, !.told = fr])
    /\ since' = since + 1 /\ UNCHANGED moved

\* the window does not start again with a new attempt
RecomputeKeepingTold ==
    /\ ClientThere
    /\ \E q \in Shards : Stuck(W0, q)
    /\ DropValues([W0 EXCEPT !.cur = cur + 1, !.start = NewStart])
    /\ since' = since + 1 /\ UNCHANGED moved

\* a node that hears of a new attempt keeps its state and goes on from it
FollowKeepingState(n) ==
    /\ IsUp(W0, n) /\ att[n] < cur
    /\ DropValues([W0 EXCEPT !.att[n] = cur, !.vals[n] = ValuesFollowing(W0, n),
                             !.st[n] = IF st[n] # NONE THEN st[n]
                                       ELSE IF n \notin role /\ StateAvailable(W0, shard[n], start) THEN start
                                       ELSE NONE])
    /\ NoGhost

\* a node leaves without checking (no guard)
LeaveUnchecked(n) == TRUE

\* a node assigned to another shard drops the values it holds but the tokens, also when it is in the
\* current attempt
FillDroppingValues(n, p) ==
    LET q == shard[n]
        w2 == [W0 EXCEPT !.shard[n] = p, !.st[n] = NONE, !.vals[n] = {v \in @ : IsToken(v)}, !.att[n] = cur]
    IN /\ OnShard(n) /\ p # q
       /\ ~\E m \in Nodes : Believed(W0, m) /\ Serves(W0, m, p)
       /\ ClientThere /\ LeaveOK(n)
       /\ DropValues(w2)
       /\ moved' = (moved \/ Moves(q, w2))
       /\ UNCHANGED since

\* a client never yields
YieldNever(c) == FALSE

\* storage keeps only the common checkpoint and later ones, not the attempt's start
DropValuesNoStart(w) ==
    /\ status' = w.status /\ shard' = w.shard /\ att' = w.att /\ ct' = w.ct /\ fr' = w.fr
    /\ cur' = w.cur /\ start' = w.start /\ req' = w.req
    /\ told' = Window(w)
    /\ role' = IF Ended(w) THEN {} ELSE w.role
    /\ fu' = w.fu /\ ru' = w.ru /\ wu' = w.wu /\ hu' = w.hu /\ mu' = w.mu
    /\ vals' = [n \in Nodes |-> IF IsUp(w, n) THEN {v \in w.vals[n] : Keeps(w, n, v)} ELSE w.vals[n]]
    /\ st' = [n \in Nodes |-> IF IsUp(w, n) /\ Ended(w) THEN NONE ELSE w.st[n]]
    /\ sto' = [n \in Nodes |-> IF ~IsUp(w, n) THEN w.sto[n]
                              ELSE IF Ended(w) THEN {}
                              ELSE {qc \in w.sto[n] : qc[2] >= w.fr}]

\* a part nobody holds is at a dead end even while its shard's front is before it, so the shard will make it
PartDeadEndIgnoringFront(w, q, i) == ~HeldBelieved(w, Part(q, i))

\* a node drops a value once its own shard's front is K steps past it, not once every shard's is
KeepsByOwnShard(w, n, v) ==
    /\ ~Ended(w)
    /\ \/ IsToken(v) /\ v[3] >= w.ct
       \/ /\ v[3] > ShardFront(w, w.shard[n]) - K
          /\ v[1] = "part" => Sum(StageOf(v[2]), v[3]) \notin w.vals[n]

\* the only timeout never fires: a stopped node is never judged gone
FairSpecNoGone == Spec /\ FairClient /\ \A n \in Nodes : FairNode(n)

=============================================================================
