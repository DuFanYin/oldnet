------------------------------- MODULE Lanes --------------------------------
(***************************************************************************)
(* Requests at once (protocol/node.h): what they share. The nodes have C   *)
(* lanes, a request in each at a time; Integrated.tla is one lane's        *)
(* request. Here a request is only its KV caches' steps, a shard's apart   *)
(* from the others' (no values, no attempts: Integrated has them), and     *)
(* what is shared between the lanes is all there is: the shards the nodes  *)
(* are on, the coordinator's role, and what every node is told of each     *)
(* lane.                                                                   *)
(*                                                                         *)
(* A lane as a node is told it is a lattice: the coordinator admits a      *)
(* request into a free lane under a new epoch, and of two the greater      *)
(* (epoch, request) is taken whole; the requester says it is done. A node  *)
(* drops a lane's KV cache when the lane's request changes or is done.     *)
(* The coordinator admits only once it has heard every node (settled), so  *)
(* it never writes an epoch below one a node holds.                        *)
(*                                                                         *)
(* A node leaves its shard (Move; LeaveKept, a coordinator's) only as      *)
(* every lane lets it (LeaveOK, the conjunction), and a node the           *)
(* coordinator would have elsewhere starts no step meanwhile, so that      *)
(* every lane's guard comes to hold at once.                               *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    C,      \* lanes
    N,      \* nodes
    S,      \* shards
    L,      \* steps of a request: its KV cache goes from -1 (empty) to L - 1
    R,      \* the requests (numbers, not 0)
    F,      \* at most F stops
    MJ      \* at most MJ take-overs while a coordinator is up (two coordinators)

ASSUME /\ C \in Nat \ {0} /\ N \in Nat \ {0} /\ S \in Nat \ {0} /\ L \in Nat \ {0}
       /\ R \subseteq Nat \ {0} /\ F \in Nat /\ MJ \in Nat

VARIABLES
    up,     \* up[n]: it is up (a stop: everyone knows at once; Integrated has the stale evidence)
    shard,  \* shard[n]: the shard whose weights it has; it serves it unless it holds the role
    role,   \* the nodes holding the coordinator's role
    wish,   \* wish[n]: the shard the coordinator would have n on (shard[n]: none)
    told,   \* told[n][k]: lane k as n is told it: [e |-> epoch, r |-> request (0: none), done |-> BOOLEAN]
    cache,  \* cache[n][k]: the step of lane k's KV cache n holds (-1: the empty one; NONE: none)
    done,   \* done[r]: r's requester has every token
    stops, mj,
    moved   \* ghost: leaving a shard moved a lane's farthest KV cache of it

vars == <<up, shard, role, wish, told, cache, done, stops, mj, moved>>

NONE == -2
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Lanes == 0 .. C - 1
Free == [e |-> 0, r |-> 0, done |-> FALSE]

Key(t) == <<t.e, t.r>>
Below(a, b) == a[1] < b[1] \/ (a[1] = b[1] /\ a[2] < b[2])
\* the lattice: of two admissions the greater taken whole; of one, done if either says so
Join(t, o) == IF Key(o) # Key(t) THEN (IF Below(Key(t), Key(o)) THEN o ELSE t) ELSE [t EXCEPT !.done = t.done \/ o.done]
LiveLane(t) == t.e # 0 /\ ~t.done

Serves(n, q) == up[n] /\ shard[n] = q /\ n \notin role
Leaving(n) == wish[n] # shard[n]
MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m

\* a lane's farthest KV cache of shard q among the nodes up on it (a coordinator's kept one too) of the request k, but X's
Far(q, k, key, X) == MaxOf({NONE} \cup {cache[m][k] : m \in {x \in Nodes \ X : up[x] /\ shard[x] = q /\ Key(told[x][k]) = key}})

\* LeaveOK, the conjunction: of every lane it holds a KV cache of, a node of its shard in the lane's request ranks
\* before it (a farther KV cache, then a lower id)
LeaveOKLane(n, k) ==
    \/ cache[n][k] = NONE
    \/ \E m \in Nodes \ {n} : Serves(m, shard[n]) /\ Key(told[m][k]) = Key(told[n][k])
                             /\ (cache[m][k] > cache[n][k] \/ (cache[m][k] = cache[n][k] /\ m < n))
LeaveOK(n) == \A k \in Lanes : LeaveOKLane(n, k)

\* leaving moves a lane's farthest KV cache of its shard
Moves(n) == \E k \in Lanes : cache[n][k] # NONE /\ Far(shard[n], k, Key(told[n][k]), {n}) < cache[n][k]

\* it can be spared: in every lane it holds a KV cache of, a node of its shard with a lower id keeps up with it, a step
\* behind at most; and its shard keeps a node of a lower id. (This model has no retention: Integrated's Spare also
\* spares a node left behind, past it, which computes no more.)
Spare(n) ==
    /\ \E m \in Nodes : m < n /\ Serves(m, shard[n])
    /\ \A k \in Lanes : cache[n][k] # NONE =>
           \E m \in Nodes : m < n /\ Serves(m, shard[n]) /\ Key(told[m][k]) = Key(told[n][k])
                            /\ cache[m][k] # NONE /\ cache[m][k] >= cache[n][k] - 1

CoordinatorUp == \E c \in role : up[c]
\* c has heard every node: no node that is up holds a lane later than c does
Settled(c) == \A n \in Nodes, k \in Lanes : up[n] => ~Below(Key(told[c][k]), Key(told[n][k]))

-----------------------------------------------------------------------------
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ shard \in [Nodes -> Shards]
    /\ role = {}
    /\ wish = shard
    /\ told = [n \in Nodes |-> [k \in Lanes |-> Free]]
    /\ cache = [n \in Nodes |-> [k \in Lanes |-> NONE]]
    /\ done = [r \in R |-> FALSE]
    /\ stops = 0 /\ mj = 0 /\ moved = FALSE

\* told to m: lane k as n is told it, joined; its KV cache of the lane goes with a request changed or done
Hear(n, m, k) ==
    LET t == Join(told[m][k], told[n][k]) IN
    /\ up[n] /\ up[m] /\ n # m /\ t # told[m][k]
    /\ told' = [told EXCEPT ![m][k] = t]
    /\ cache' = IF Key(t) # Key(told[m][k]) \/ ~LiveLane(t) THEN [cache EXCEPT ![m][k] = NONE] ELSE cache
    /\ UNCHANGED <<up, shard, role, wish, done, stops, mj, moved>>

\* the coordinator admits request r into lane k, free as it is told it, under an epoch above all it holds
Admit(c, k, r) ==
    LET e == 1 + MaxOf({told[c][j].e : j \in Lanes}) IN
    /\ c \in role /\ up[c] /\ Settled(c)
    /\ ~LiveLane(told[c][k]) /\ ~done[r]
    /\ \A j \in Lanes : ~(LiveLane(told[c][j]) /\ told[c][j].r = r)
    /\ told' = [told EXCEPT ![c][k] = [e |-> e, r |-> r, done |-> FALSE]]
    /\ cache' = [cache EXCEPT ![c][k] = NONE]
    /\ UNCHANGED <<up, shard, role, wish, done, stops, mj, moved>>

\* a node of a lane with no KV cache takes the empty one
TakeStart(n, k) ==
    /\ up[n] /\ n \notin role /\ LiveLane(told[n][k]) /\ cache[n][k] = NONE
    /\ cache' = [cache EXCEPT ![n][k] = -1]
    /\ UNCHANGED <<up, shard, role, wish, told, done, stops, mj, moved>>

\* a step; a node the coordinator would have elsewhere starts none
Step(n, k) ==
    /\ up[n] /\ n \notin role /\ ~Leaving(n) /\ LiveLane(told[n][k]) /\ cache[n][k] \in -1 .. L - 2
    /\ cache' = [cache EXCEPT ![n][k] = @ + 1]
    /\ UNCHANGED <<up, shard, role, wish, told, done, stops, mj, moved>>

\* a node takes the KV cache of a node of its shard farther on in the lane's request
CatchUp(n, m, k) ==
    /\ Serves(n, shard[n]) /\ Serves(m, shard[n]) /\ m # n
    /\ LiveLane(told[n][k]) /\ Key(told[m][k]) = Key(told[n][k]) /\ cache[m][k] # NONE
    /\ cache[n][k] = NONE \/ cache[m][k] > cache[n][k] + 1
    /\ cache' = [cache EXCEPT ![n][k] = cache[m][k]]
    /\ UNCHANGED <<up, shard, role, wish, told, done, stops, mj, moved>>

\* r's requester has every token: every shard's last step made in a lane of r
Collect(r) ==
    /\ ~done[r]
    /\ \E k \in Lanes : \E e \in {told[x][k].e : x \in Nodes} :
           \A q \in Shards : \E n \in Nodes : Serves(n, q) /\ Key(told[n][k]) = <<e, r>> /\ cache[n][k] = L - 1
    /\ done' = [done EXCEPT ![r] = TRUE]
    /\ UNCHANGED <<up, shard, role, wish, told, cache, stops, mj, moved>>

\* the requester tells a node that holds its request in a lane that it is done
SayDone(n, k) ==
    /\ up[n] /\ LiveLane(told[n][k]) /\ done[told[n][k].r]
    /\ told' = [told EXCEPT ![n][k].done = TRUE]
    /\ cache' = [cache EXCEPT ![n][k] = NONE]
    /\ UNCHANGED <<up, shard, role, wish, done, stops, mj, moved>>

\* the coordinator would have n on p, which no node serves
Assign(c, n, p) ==
    /\ c \in role /\ up[c] /\ Serves(n, shard[n]) /\ ~Leaving(n) /\ p # shard[n]
    /\ ~\E m \in Nodes : Serves(m, p)
    /\ Spare(n)
    /\ wish' = [wish EXCEPT ![n] = p]
    /\ UNCHANGED <<up, shard, role, told, cache, done, stops, mj, moved>>

\* ... and no longer, once another serves p or n cannot be spared
WishGone(n) ==
    /\ Leaving(n) /\ (\E m \in Nodes : Serves(m, wish[n]) \/ ~Spare(n) \/ n \in role)
    /\ wish' = [wish EXCEPT ![n] = shard[n]]
    /\ UNCHANGED <<up, shard, role, told, cache, done, stops, mj, moved>>

\* n goes where the coordinator would have it, as every lane lets it
Move(n) ==
    /\ up[n] /\ n \notin role /\ Leaving(n) /\ LeaveOK(n)
    /\ shard' = [shard EXCEPT ![n] = wish[n]]
    /\ cache' = [cache EXCEPT ![n] = [k \in Lanes |-> NONE]]
    /\ moved' = (moved \/ Moves(n))
    /\ UNCHANGED <<up, role, wish, told, done, stops, mj>>

\* no coordinator is up: a node that can be spared takes the role over, keeping its KV caches until it may leave
TakeOver(n) ==
    /\ ~CoordinatorUp /\ Serves(n, shard[n]) /\ Spare(n)
    /\ role' = role \cup {n}
    /\ wish' = [wish EXCEPT ![n] = shard[n]]
    /\ UNCHANGED <<up, shard, told, cache, done, stops, mj, moved>>

EarlyTakeOver(n) ==
    /\ mj < MJ /\ CoordinatorUp /\ Serves(n, shard[n]) /\ Spare(n)
    /\ role' = role \cup {n}
    /\ wish' = [wish EXCEPT ![n] = shard[n]]
    /\ mj' = mj + 1
    /\ UNCHANGED <<up, shard, told, cache, done, stops, moved>>

LeaveKept(c) ==
    /\ c \in role /\ up[c] /\ \E k \in Lanes : cache[c][k] # NONE
    /\ LeaveOK(c)
    /\ cache' = [cache EXCEPT ![c] = [k \in Lanes |-> NONE]]
    /\ moved' = (moved \/ Moves(c))
    /\ UNCHANGED <<up, shard, role, wish, told, done, stops, mj>>

\* the greatest id first
StepDown(c) ==
    /\ c \in role /\ up[c] /\ \E d \in role : d > c /\ up[d]
    /\ role' = role \ {c}
    /\ UNCHANGED <<up, shard, wish, told, cache, done, stops, mj, moved>>

Stop(n) ==
    /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ cache' = [cache EXCEPT ![n] = [k \in Lanes |-> NONE]]
    /\ stops' = stops + 1
    /\ UNCHANGED <<shard, role, wish, told, done, mj, moved>>

-----------------------------------------------------------------------------
Progress ==
    \/ \E n, m \in Nodes, k \in Lanes : Hear(n, m, k) \/ CatchUp(n, m, k)
    \/ \E c \in Nodes, k \in Lanes, r \in R : Admit(c, k, r)
    \/ \E n \in Nodes, k \in Lanes : TakeStart(n, k) \/ Step(n, k) \/ SayDone(n, k)
    \/ \E r \in R : Collect(r)
    \/ \E c, n \in Nodes, p \in Shards : Assign(c, n, p)
    \/ \E n \in Nodes : WishGone(n) \/ Move(n) \/ TakeOver(n) \/ LeaveKept(n) \/ StepDown(n)

Next == Progress \/ \E n \in Nodes : Stop(n) \/ EarlyTakeOver(n)

Spec == Init /\ [][Next]_vars

Fairness ==
    /\ \A n, m \in Nodes, k \in Lanes : WF_vars(Hear(n, m, k)) /\ WF_vars(CatchUp(n, m, k))
    /\ \A c \in Nodes, k \in Lanes, r \in R : WF_vars(Admit(c, k, r))
    /\ \A n \in Nodes, k \in Lanes : WF_vars(TakeStart(n, k)) /\ WF_vars(Step(n, k)) /\ WF_vars(SayDone(n, k))
    /\ \A r \in R : WF_vars(Collect(r))
    /\ \A c, n \in Nodes, p \in Shards : WF_vars(Assign(c, n, p))
    /\ \A n \in Nodes : WF_vars(WishGone(n)) /\ WF_vars(Move(n)) /\ WF_vars(TakeOver(n)) /\ WF_vars(LeaveKept(n)) /\ WF_vars(StepDown(n))

FairSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

\* enough nodes are up: one a shard, and one for the coordinator
Feasible == Cardinality({n \in Nodes : up[n]}) >= S + 1

\* leaving a shard never moves a lane's farthest KV cache of it
NoMove == ~moved

\* a node computes a lane's request only as it is told of it: its KV cache is of a lane it is told is live
CachedLive == \A n \in Nodes, k \in Lanes : cache[n][k] # NONE => LiveLane(told[n][k])

\* if the world stays feasible from some time on, every request is done
Live == <>[]Feasible => <>(\A r \in R : done[r])

\* ... and then no node holds a KV cache
NothingLeft == <>[]Feasible => <>[](\A n \in Nodes, k \in Lanes : up[n] => cache[n][k] = NONE)

=============================================================================
