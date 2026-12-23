-------------------------------- MODULE Sides --------------------------------
(***************************************************************************)
(* Two coordinators. Integrated has one attempt, one start, one low        *)
(* watermark and one completed checkpoint for the whole world, so what two *)
(* coordinators decide apart is one decision there. Here a cut parts the   *)
(* nodes into two sides, each with a coordinator of its own; every node    *)
(* and each coordinator has what it is told, and two of them that hear one *)
(* another join it by the protocol's rule: the greater (attempt, start) is *)
(* taken whole, of one attempt the greater low watermark, and the greater  *)
(* completed checkpoint whatever the attempt. So what is told after the    *)
(* cut heals may be what neither coordinator decided: one side's attempt   *)
(* with the other's completed checkpoint.                                  *)
(*                                                                         *)
(* A coordinator says that something is not there (a shard none of whose   *)
(* nodes can go on: a new attempt) only once it has heard everyone within  *)
(* its reach, and only if what it reaches is feasible: every shard has a   *)
(* node there. It cannot tell nodes that are gone from nodes it is cut off *)
(* from; where a shard is out of reach the request could not be answered   *)
(* anyway, and an attempt started there would only take the other side     *)
(* back to its start once the cut heals. Two sides that are both feasible  *)
(* each go on, and each may start an attempt: neither knows of the other.  *)
(* That is the price of needing no majority, and it is bounded: an attempt *)
(* a side, and one more after the cut heals.                               *)
(*                                                                         *)
(* A request is only its KV caches' steps here (no values: Integrated has  *)
(* them). The shards are of one stage: a node's step waits for the other   *)
(* shards' parts of it, which a node keeps while the step is in retention. *)
(* Nodes stay on their shards and do not stop, and a coordinator sees the  *)
(* nodes within its reach as they are; what a node is told is as old as    *)
(* the last time it heard. Who holds the role is Succession's: the second  *)
(* coordinator is there from the cut on.                                   *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    S,      \* shards, of one stage; node n is on shard n % S
    N,      \* nodes
    A,      \* the nodes of one side of the cut (the others are of the other side)
    L,      \* steps of the request: a KV cache goes from -1 (empty) to L - 1
    K,      \* retention: a part of step i is kept until the low watermark is K steps past it
    CP      \* the checkpoint steps

ASSUME /\ S \in Nat \ {0} /\ N >= S /\ A \subseteq 0 .. N - 1 /\ L \in Nat \ {0} /\ K \in Nat \ {0}
       /\ CP \subseteq 0 .. L - 1

VARIABLES
    cut,     \* "whole" (not cut yet), "cut", "healed"
    cache,   \* cache[n]: the step of the KV cache node n holds (-1: the empty one; NONE: none)
    told,    \* told[x]: what node or coordinator x is told: [n |-> the attempt, s |-> its start,
             \*          lw |-> the low watermark in it, c |-> the completed checkpoint]
    storage, \* storage[n]: the checkpoints <<q, k>> in node n's storage
    before, during, after, \* ghost: the attempts started before the cut, by each coordinator while cut, since it healed
    vain,    \* ghost: the attempts (attempt, start) started where a shard was out of reach
    takenBack \* ghost: a node dropped its KV cache for one of those

vars == <<cut, cache, told, storage, before, during, after, vain, takenBack>>

NONE == -2
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Coordinators == {N, N + 1}
Shard(n) == n % S
Side(x) == IF x \in A \/ x = N THEN 0 ELSE 1

MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m
MinOf(T) == CHOOSE m \in T : \A y \in T : m <= y

\* x is there: a node; the first coordinator; the second from the cut on
Present(x) == x \in Nodes \/ x = N \/ cut # "whole"
\* x and y hear one another
Reach(x, y) == cut # "cut" \/ Side(x) = Side(y)
\* the nodes coordinator c reaches
View(c) == {n \in Nodes : Reach(c, n)}

\* what is told, a lattice: of two attempts the greater (attempt, start) taken whole; of one, the greater low
\* watermark; the greater completed checkpoint whatever the attempt
Key(t) == <<t.n, t.s>>
Below(a, b) == a[1] < b[1] \/ (a[1] = b[1] /\ a[2] < b[2])
Join(t, o) ==
    LET top == IF Below(Key(t), Key(o)) THEN o ELSE t IN
    [n |-> top.n, s |-> top.s,
     lw |-> IF Key(t) = Key(o) THEN MaxOf({t.lw, o.lw}) ELSE top.lw,
     c |-> MaxOf({t.c, o.c})]
\* x is told all that y is
Knows(x, y) == Join(told[x], told[y]) = told[x]

InRetention(lw, i) == i > lw - K
\* storage keeps the completed checkpoint and later ones, and the attempt's start
Keeps(t, qk) == qk[2] >= t.c \/ qk[2] = t.s

-----------------------------------------------------------------------------
(* What coordinator c judges, of the nodes within its reach.               *)

\* it has heard everyone within its reach (the other coordinator too)
Settled(c) == \A x \in View(c) \cup {d \in Coordinators : Present(d) /\ Reach(c, d)} : Knows(c, x)
\* what it reaches is feasible: every shard has a node there
Feasible(c) == \A q \in Shards : \E n \in View(c) : Shard(n) = q

\* the step node n works from in c's attempt: its KV cache if it follows the attempt and holds one, else the start
WorksFrom(c, n) == IF Key(told[n]) = Key(told[c]) /\ cache[n] # NONE THEN cache[n] ELSE told[c].s
\* a shard's progress: the farthest step a node of it works from; the start for a shard with no node within reach
ShardProgress(c, q) == MaxOf({told[c].s} \cup {WorksFrom(c, n) : n \in {m \in View(c) : Shard(m) = q}})
Lowest(c) == MinOf({ShardProgress(c, q) : q \in Shards})

\* the attempt's start of shard q is in storage within reach (the empty KV cache always)
StartStored(c, q) == told[c].s = -1 \/ \E m \in View(c) : <<q, told[c].s>> \in storage[m]
\* node n goes on by computing: the other shards' parts of its next step are kept
GoesOn(c, n) == \A q \in Shards \ {Shard(n)} : InRetention(told[c].lw, WorksFrom(c, n) + 1)

\* shard q is stalled: it has steps to make, nodes of it are within reach and all follow the attempt, and none of
\* them can progress: each has no KV cache and cannot have the start, or does not go on
Stalled(c, q) ==
    LET Q == {n \in View(c) : Shard(n) = q} IN
    /\ ShardProgress(c, q) < L - 1
    /\ Q # {}
    /\ \A n \in Q : Key(told[n]) = Key(told[c])
    /\ ~\E n \in Q : (cache[n] # NONE \/ StartStored(c, q)) /\ GoesOn(c, n)

\* the start of a new attempt: the completed checkpoint if every shard's is in storage within reach, else the
\* empty KV cache
NewStart(c) ==
    IF told[c].c = -1 \/ \A q \in Shards : \E m \in View(c) : <<q, told[c].c>> \in storage[m] THEN told[c].c ELSE -1

-----------------------------------------------------------------------------
Init ==
    /\ cut = "whole"
    /\ cache = [n \in Nodes |-> -1]
    /\ told = [x \in 0 .. N + 1 |-> [n |-> 0, s |-> -1, lw |-> -1, c |-> -1]]
    /\ storage = [n \in Nodes |-> {}]
    /\ before = 0 /\ during = [c \in Coordinators |-> 0] /\ after = 0
    /\ vain = {} /\ takenBack = FALSE

Ghosts == <<before, during, after, vain, takenBack>>

\* x hears y: what y is told is joined into what x is. A node that comes to a greater attempt drops its KV cache,
\* and its storage keeps what its new completed checkpoint and start have it keep. (One of the two is a coordinator:
\* what is told is a lattice, so what a node comes to be told is the same whoever carries it there)
Hear(x, y) ==
    LET t == Join(told[x], told[y])
        follows == x \in Nodes /\ Key(t) # Key(told[x])
    IN /\ x # y /\ Present(x) /\ Present(y) /\ Reach(x, y)
       /\ x \in Coordinators \/ y \in Coordinators
       /\ t # told[x]
       /\ told' = [told EXCEPT ![x] = t]
       /\ cache' = IF follows THEN [cache EXCEPT ![x] = NONE] ELSE cache
       /\ storage' = IF x \in Nodes THEN [storage EXCEPT ![x] = {qk \in @ : Keeps(t, qk)}] ELSE storage
       /\ takenBack' = (takenBack \/ (follows /\ cache[x] # NONE /\ Key(t) \in vain))
       /\ UNCHANGED <<cut, before, during, after, vain>>

\* a node with no KV cache takes its attempt's start: from storage, or of a node of its shard that holds it
TakeStart(n) ==
    LET s == told[n].s IN
    /\ cache[n] = NONE
    /\ \/ s = -1
       \/ \E m \in Nodes : Reach(n, m) /\ <<Shard(n), s>> \in storage[m]
       \/ \E m \in Nodes : Reach(n, m) /\ Shard(m) = Shard(n) /\ Key(told[m]) = Key(told[n]) /\ cache[m] = s
    /\ cache' = [cache EXCEPT ![n] = s]
    /\ UNCHANGED <<cut, told, storage, Ghosts>>

\* a step: it is in retention as the node is told, and of each other shard a node within reach in the attempt has
\* made its part of the step and keeps it, or makes it now
Step(n) ==
    LET j == cache[n] IN
    /\ j # NONE /\ j < L - 1 /\ InRetention(told[n].lw, j + 1)
    /\ \A q \in Shards \ {Shard(n)} : \E m \in Nodes :
           /\ Shard(m) = q /\ Reach(n, m) /\ Key(told[m]) = Key(told[n])
           /\ cache[m] # NONE /\ cache[m] >= j /\ InRetention(told[m].lw, j + 1)
    /\ cache' = [cache EXCEPT ![n] = j + 1]
    /\ UNCHANGED <<cut, told, storage, Ghosts>>

\* a checkpoint is written to the node's storage
Save(n) ==
    LET qk == <<Shard(n), cache[n]>> IN
    /\ cache[n] \in CP /\ qk \notin storage[n] /\ Keeps(told[n], qk)
    /\ storage' = [storage EXCEPT ![n] = @ \cup {qk}]
    /\ UNCHANGED <<cut, cache, told, Ghosts>>

\* a coordinator tells the lowest progress it sees, if it is past the low watermark
Tell(c) ==
    /\ c \in Coordinators /\ Present(c) /\ Lowest(c) > told[c].lw
    /\ told' = [told EXCEPT ![c].lw = Lowest(c)]
    /\ UNCHANGED <<cut, cache, storage, Ghosts>>

\* ... and moves the completed checkpoint up to a step every shard has in storage within its reach. This says that
\* something is there: it needs neither to have heard everyone nor a feasible reach
Advance(c, k) ==
    /\ c \in Coordinators /\ Present(c) /\ k \in CP /\ k > told[c].c
    /\ \A q \in Shards : \E m \in View(c) : <<q, k>> \in storage[m]
    /\ told' = [told EXCEPT ![c].c = k]
    /\ UNCHANGED <<cut, cache, storage, Ghosts>>

\* a new attempt, from its start
Starts(c) ==
    LET s == NewStart(c)
        key == <<told[c].n + 1, s>>
    IN /\ told' = [told EXCEPT ![c] = [n |-> key[1], s |-> s, lw |-> s, c |-> @.c]]
       /\ before' = IF cut = "whole" THEN before + 1 ELSE before
       /\ during' = IF cut = "cut" THEN [during EXCEPT ![c] = @ + 1] ELSE during
       /\ after' = IF cut = "healed" THEN after + 1 ELSE after
       /\ vain' = IF Feasible(c) THEN vain ELSE vain \cup {key}
       /\ UNCHANGED <<cut, cache, storage, takenBack>>

\* a shard is stalled: the coordinator starts a new attempt, once it has heard everyone within its reach and if what
\* it reaches is feasible
Recompute(c) ==
    /\ c \in Coordinators /\ Present(c)
    /\ Settled(c) /\ Feasible(c)
    /\ \E q \in Shards : Stalled(c, q)
    /\ Starts(c)

Cut == cut = "whole" /\ cut' = "cut" /\ UNCHANGED <<cache, told, storage, Ghosts>>
Heal == cut = "cut" /\ cut' = "healed" /\ UNCHANGED <<cache, told, storage, Ghosts>>

\* every shard's last step is made: the request is answered
Finished == \A q \in Shards : \E n \in Nodes : Shard(n) = q /\ cache[n] = L - 1

Progress ==
    \/ \E x, y \in 0 .. N + 1 : Hear(x, y)
    \/ \E n \in Nodes : TakeStart(n) \/ Step(n) \/ Save(n)
    \/ \E c \in Coordinators : Tell(c) \/ Recompute(c) \/ \E k \in CP : Advance(c, k)

\* (until the request is answered: what happens after is nothing of this module's)
Next == ~Finished /\ (Progress \/ Cut \/ Heal)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Properties                                                              *)

\* the world with no cut is feasible
ASSUME \A q \in Shards : \E n \in Nodes : Shard(n) = q

\* with no fault there is no new attempt, and the cut costs each side one at most
OneASide == before = 0 /\ \A c \in Coordinators : during[c] <= 1

\* ... and what is told once the two sides hear one another, one more at most
OneMoreOnceHealed == after <= 1

\* no node drops its KV cache for an attempt started where a shard was out of reach
NoneTakenBack == ~takenBack

\* while the nodes all hear one another, the request is answered or something more can be done
NoStall == Finished \/ cut = "cut" \/ ENABLED Progress

=============================================================================
