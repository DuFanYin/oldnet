----------------------------- MODULE Integrated -----------------------------
(***************************************************************************)
(* The integrated model (the design notes), first layer: one  *)
(* request, values, what is needed, the two rules and the client's three  *)
(* acts, with faults and a memory that holds at most M states per node.   *)
(* There are no rounds, no dead ends, no restart decision and no kept      *)
(* line: a missing value is made again by its shard from the newest state *)
(* it can get, at worst the empty state.                                   *)
(*                                                                         *)
(* This layer has one shard per group (P = 1), one sync per step, and no  *)
(* connectivity: what every node and the client knows is the same, and it *)
(* is stale in one way only. A node that has stopped but is not yet       *)
(* judged gone is still believed to hold what it held (the "just gone"    *)
(* window). Connectivity (who hears whom, one-way cuts, relays) is the     *)
(* next layer.                                                             *)
(*                                                                         *)
(* Values. S(g, i): the state of group g after step i (S(g, -1) is the    *)
(* empty state). H(g, i): what group g's step i hands on; for the last    *)
(* group it is the token T(i). Step i of group g needs S(g, i - 1) and its *)
(* input: the request (g = 0, i = 0), T(i - 1) (g = 0), or H(g - 1, i).    *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    G,      \* groups (one shard each)
    N,      \* nodes; node n's home group is n % G
    L,      \* steps (tokens) of the request
    M,      \* states a node can hold in memory at once
    CP,     \* the checkpoint steps
    F, RS   \* at most F stops, at most RS restarts

ASSUME /\ G \in Nat \ {0} /\ N >= G /\ L \in Nat \ {0} /\ M \in Nat \ {0}
       /\ CP \subseteq 0 .. L - 1 /\ F \in Nat /\ RS \in Nat

VARIABLES
    status, \* status[n]: "up", "dead" (stopped, not yet judged gone), "gone"
    group,  \* group[n]: the group (shard) the node is on
    sts,    \* sts[n]: the steps i of the states S(group[n], i) it holds in memory (-1: empty state)
    outs,   \* outs[n]: the handed-on values <<g, i>> it holds in memory
    sto,    \* sto[n]: the checkpoints <<g, c>> in its storage (they survive a stop)
    ct,     \* tokens the client has (T(0) .. T(ct - 1))
    fr,     \* the frontier the client announced (-1: the empty state)
    fu, ru, \* stops and restarts so far
    done,   \* ghost: <<n, g, i>> computed since the last fault (stop, gone, restart)
    redo,   \* ghost: a node computed the same value twice with no fault in between
    moved   \* ghost: an assignment moved the farthest state of a group whose nodes are all up

vars == <<status, group, sts, outs, sto, ct, fr, fu, ru, done, redo, moved>>

Nodes == 0 .. N - 1
Groups == 0 .. G - 1
Steps == 0 .. L - 1
LAST == G - 1

MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m
MinOf(T) == CHOOSE m \in T : \A y \in T : m <= y

-----------------------------------------------------------------------------
(* What everybody knows, over a world w (a record of the variables).      *)

Believed(w, n) == w.status[n] \in {"up", "dead"}
IsUp(w, n) == w.status[n] = "up"

\* the front of group g: its newest state that a believed node holds, in memory or storage
Front(w, g) ==
    MaxOf({-1} \cup {k \in Steps : \E n \in Nodes : Believed(w, n) /\ w.group[n] = g /\ k \in w.sts[n]}
               \cup {c \in CP : \E n \in Nodes : Believed(w, n) /\ <<g, c>> \in w.sto[n]})

HeldUp(w, g, i) == \E n \in Nodes : IsUp(w, n) /\ <<g, i>> \in w.outs[n]

\* S(g, k) can be had now from a node that is up (memory on group g, or storage); -1 always
Source(w, g, k) ==
    k = -1 \/ \E m \in Nodes : IsUp(w, m) /\ ((w.group[m] = g /\ k \in w.sts[m]) \/ <<g, k>> \in w.sto[m])

\* the newest state of group h before step j that can be had now: where making step j starts
Anc(w, h, j) == CHOOSE k \in -1 .. j - 1 : Source(w, h, k) /\ \A k2 \in k + 1 .. j - 1 : ~Source(w, h, k2)

\* is H(g, i) still needed? The token: until the client has it. Otherwise: until the next
\* group's front is past step i; or while a step j >= i of the next group must be made again
\* and it can only start before step i (making a needed value needs its inputs: need goes back
\* along the dependencies).
RECURSIVE NeededOut(_, _, _)
NeededOut(w, g, i) ==
    IF g = LAST THEN i >= w.ct
    ELSE \/ Front(w, g + 1) < i
         \/ \E j \in i .. L - 1 : /\ NeededOut(w, g + 1, j) /\ ~HeldUp(w, g + 1, j)
                                 /\ Anc(w, g + 1, j) < i

\* step i of group g must be made: its output is needed and no node that is up has it
Wanted(w, g, i) == i \in Steps /\ NeededOut(w, g, i) /\ ~HeldUp(w, g, i)

\* the input of step i of group g is there
InputThere(w, g, i) ==
    IF g = 0 THEN i = 0 \/ i - 1 < w.ct \/ HeldUp(w, LAST, i - 1)
    ELSE HeldUp(w, g - 1, i)

\* node n itself holds a state after step k and before step i (a node does not rely on another
\* node's state here: that node may leave with it)
Nearer(w, n, k, i) == \E k2 \in w.sts[n] : k < k2 /\ k2 < i

-----------------------------------------------------------------------------
(* Rule 2 applied at once to what is plainly not needed (clause 1). A    *)
(* node that is up keeps: the outputs still needed; its newest state; an  *)
(* older state while it is its own nearest state before a wanted step of  *)
(* its group. Storage                                                      *)
(* keeps the checkpoints from the frontier on. A stopped node's memory is *)
(* not touched: it stands for what the others still believe it holds.     *)

Settle(w) ==
    /\ status' = w.status /\ group' = w.group /\ ct' = w.ct /\ fr' = w.fr
    /\ fu' = w.fu /\ ru' = w.ru
    /\ outs' = [n \in Nodes |-> IF IsUp(w, n)
                                THEN {v \in w.outs[n] : NeededOut(w, v[1], v[2])}
                                ELSE w.outs[n]]
    /\ sts' = [n \in Nodes |->
                 IF IsUp(w, n) /\ w.sts[n] # {}
                 THEN {k \in w.sts[n] : k = MaxOf(w.sts[n])
                                        \/ \E i \in Steps : /\ Wanted(w, w.group[n], i) /\ k < i
                                                            /\ ~Nearer(w, n, k, i)}
                 ELSE w.sts[n]]
    /\ sto' = [n \in Nodes |-> {gc \in w.sto[n] : gc[2] >= w.fr}]

W0 == [status |-> status, group |-> group, sts |-> sts, outs |-> outs, sto |-> sto,
       ct |-> ct, fr |-> fr, fu |-> fu, ru |-> ru]

\* the farthest state of group g among the nodes that are really up (memory or storage)
ActualFront(w, g) ==
    MaxOf({-1} \cup {k \in Steps : \E n \in Nodes : IsUp(w, n) /\ w.group[n] = g /\ k \in w.sts[n]}
               \cup {c \in CP : \E n \in Nodes : IsUp(w, n) /\ <<g, c>> \in w.sto[n]})

-----------------------------------------------------------------------------
Init ==
    /\ status = [n \in Nodes |-> "up"]
    /\ group = [n \in Nodes |-> n % G]
    /\ sts = [n \in Nodes |-> {-1}]
    /\ outs = [n \in Nodes |-> {}]
    /\ sto = [n \in Nodes |-> {}]
    /\ ct = 0 /\ fr = -1 /\ fu = 0 /\ ru = 0
    /\ done = {} /\ redo = FALSE /\ moved = FALSE

NoGhost == UNCHANGED <<done, redo, moved>>

-----------------------------------------------------------------------------
(* Rule 1: a node makes its group's needed values held.                   *)

\* compute step i from S(g, i - 1) it holds (it lacks S(g, i) or H(g, i)): on the way to a wanted step of its group (that
\* step itself, or one after it), or catching up to the front from its newest state; but earlier steps first: not
\* while an earlier step of its group is wanted
Compute(n, i) ==
    LET g == group[n] IN
    /\ IsUp(W0, n) /\ i \in Steps
    /\ (i - 1) \in sts[n] /\ (i \notin sts[n] \/ <<g, i>> \notin outs[n])
    /\ InputThere(W0, g, i)
    /\ (\E j \in i .. L - 1 : Wanted(W0, g, j)) \/ (i <= Front(W0, g) /\ i - 1 = MaxOf(sts[n]))
    /\ ~\E j \in 0 .. i - 1 : Wanted(W0, g, j)
    /\ Settle([W0 EXCEPT !.sts[n] = (@ \ {i - 1}) \cup {i}, !.outs[n] = @ \cup {<<g, i>>}])
    /\ redo' = (redo \/ <<n, g, i>> \in done)
    /\ done' = done \cup {<<n, g, i>>}
    /\ UNCHANGED moved

\* a node behind its group's front takes the front state (a replica catching up; a node with
\* nothing taking the newest checkpoint), unless a step of its group up to the front is wanted
CatchUp(n) ==
    LET g == group[n]
        f == Front(W0, g)
        mine == IF sts[n] = {} THEN -2 ELSE MaxOf(sts[n])
    IN /\ IsUp(W0, n) /\ f > mine /\ Source(W0, g, f)
       /\ ~\E j \in Steps : j <= f /\ Wanted(W0, g, j)
       /\ Settle([W0 EXCEPT !.sts[n] = {f}])
       /\ NoGhost

\* the earliest wanted step of group g cannot be computed by any node that is up (none holds a
\* state before it): take the newest state before it that can be had, at worst the empty one.
\* With no room, drop the newest own state first (it can be made again: rule 2, clause 3).
Rebuild(n) ==
    LET g == group[n]
        W == {j \in Steps : Wanted(W0, g, j)}
        i == MinOf(W)
        c == MaxOf({k \in -1 .. i - 1 : Source(W0, g, k)})
        keep == IF Cardinality(sts[n]) >= M THEN sts[n] \ {MaxOf(sts[n])} ELSE sts[n]
    IN /\ IsUp(W0, n) /\ W # {}
       /\ ~\E m \in Nodes : IsUp(W0, m) /\ group[m] = g /\ \E k \in sts[m] : k <= i - 1
       /\ Settle([W0 EXCEPT !.sts[n] = keep \cup {c}])
       /\ NoGhost

\* a node pulls a needed output of its own group that a node that is up holds (rule 1: every node
\* of a group holds the group's needed values)
PullOut(n, i) ==
    LET g == group[n] IN
    /\ IsUp(W0, n) /\ i \in Steps /\ <<g, i>> \notin outs[n]
    /\ NeededOut(W0, g, i) /\ HeldUp(W0, g, i)
    /\ Settle([W0 EXCEPT !.outs[n] = @ \cup {<<g, i>>}])
    /\ NoGhost

\* a checkpoint is written to a node's storage
Save(n, m) ==
    LET g == group[n] IN
    /\ IsUp(W0, n) /\ IsUp(W0, m)
    /\ \E c \in sts[n] : /\ c \in CP /\ c >= fr /\ <<g, c>> \notin sto[m]
                         /\ Settle([W0 EXCEPT !.sto[m] = @ \cup {<<g, c>>}])
    /\ NoGhost

-----------------------------------------------------------------------------
(* The client                                                             *)

Tok ==
    /\ ct < L /\ HeldUp(W0, LAST, ct)
    /\ Settle([W0 EXCEPT !.ct = ct + 1])
    /\ NoGhost

\* every group's S(g, c) is in some believed node's storage
Advance(c) ==
    /\ c \in CP /\ c > fr
    /\ \A g \in Groups : \E n \in Nodes : Believed(W0, n) /\ <<g, c>> \in sto[n]
    /\ Settle([W0 EXCEPT !.fr = c])
    /\ NoGhost

\* rule 2 on leaving: nothing held, or a believed node of the same group ranks before it
\* (farther state, then lower id) and holds every output it holds. An older state the node
\* holds to make an earlier value again is not protected: it can be made again from an earlier
\* one, at worst the empty state (protecting it can leave an empty group unfilled for ever)
Rank(w, n) == <<IF w.sts[n] = {} THEN -2 ELSE MaxOf(w.sts[n]), -n>>
Before(a, b) == a[1] > b[1] \/ (a[1] = b[1] /\ a[2] > b[2])
LeaveOK(n) ==
    \/ sts[n] = {} /\ outs[n] = {}
    \/ \E m \in Nodes \ {n} : /\ Believed(W0, m) /\ group[m] = group[n] /\ sts[m] # {}
                              /\ Before(Rank(W0, m), Rank(W0, n))
                              /\ outs[n] \subseteq outs[m]

\* the client assigns node n to group p, which has no believed node
Fill(n, p) ==
    LET g == group[n]
        w2 == [W0 EXCEPT !.group[n] = p, !.sts[n] = {}, !.outs[n] = {}]
    IN /\ IsUp(W0, n) /\ p # g
       /\ ~\E m \in Nodes : Believed(W0, m) /\ group[m] = p
       /\ LeaveOK(n)
       /\ Settle(w2)
       /\ moved' = (moved \/ (/\ \A m \in Nodes : (Believed(W0, m) /\ group[m] = g) => IsUp(W0, m)
                              /\ ActualFront(w2, g) < ActualFront(W0, g)))
       /\ UNCHANGED <<done, redo>>

-----------------------------------------------------------------------------
(* Faults                                                                 *)

Stop(n) ==
    /\ IsUp(W0, n) /\ fu < F
    /\ Settle([W0 EXCEPT !.status[n] = "dead", !.fu = fu + 1])
    /\ done' = {} /\ UNCHANGED <<redo, moved>>

Gone(n) ==
    /\ status[n] = "dead"
    /\ Settle([W0 EXCEPT !.status[n] = "gone", !.sts[n] = {}, !.outs[n] = {}])
    /\ done' = {} /\ UNCHANGED <<redo, moved>>

Restart(n) ==
    /\ status[n] # "up" /\ ru < RS
    /\ Settle([W0 EXCEPT !.status[n] = "up", !.group[n] = n % G, !.sts[n] = {}, !.outs[n] = {},
                         !.ru = ru + 1])
    /\ done' = {} /\ UNCHANGED <<redo, moved>>

-----------------------------------------------------------------------------
Progress ==
    \/ \E n \in Nodes : \/ \E i \in Steps : Compute(n, i) \/ PullOut(n, i)
                        \/ CatchUp(n) \/ Rebuild(n) \/ Gone(n)
                        \/ \E m \in Nodes : Save(n, m)
                        \/ \E p \in Groups : Fill(n, p)
    \/ Tok \/ \E c \in CP : Advance(c)

Next == Progress \/ \E n \in Nodes : Stop(n) \/ Restart(n)

Spec == Init /\ [][Next]_vars

Fairness ==
    /\ \A n \in Nodes : /\ \A i \in Steps : WF_vars(Compute(n, i)) /\ WF_vars(PullOut(n, i))
                        /\ WF_vars(CatchUp(n)) /\ WF_vars(Rebuild(n)) /\ WF_vars(Gone(n))
                        /\ \A m \in Nodes : WF_vars(Save(n, m))
                        /\ \A p \in Groups : WF_vars(Fill(n, p))
    /\ WF_vars(Tok) /\ \A c \in CP : WF_vars(Advance(c))

FairSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                             *)

Finished == ct = L
Feasible == Cardinality({n \in Nodes : status[n] = "up"}) >= G

\* no end state short of tokens in a feasible world
NoStall == Finished \/ ~Feasible \/ ENABLED Progress

\* liveness: if the world stays feasible from some time on, every token arrives
Live == <>[]Feasible => <>Finished

\* after the last fault, no node makes the same value twice
NoRedo == ~redo

\* an assignment never moves the farthest state of a group whose believed nodes are all up
NoMove == ~moved

\* the client's tokens grow one at a time (Ideal's safety; the bits are right by F1)
I == INSTANCE Ideal WITH delivered <- ct, good <- TRUE
IdealSafe == I!SafeSpec
IdealLive == <>[]Feasible => I!Answered
-----------------------------------------------------------------------------
(* Broken variants, swapped in by a .cfg ("Op <- Other"); each must be caught. *)

\* need only by the next group's front (no need going back along the dependencies)
NeededOutFrontOnly(w, g, i) == IF g = LAST THEN i >= w.ct ELSE Front(w, g + 1) < i

\* compute in any order (not earlier steps first)
ComputeAnyOrder(n, i) ==
    LET g == group[n] IN
    /\ IsUp(W0, n) /\ i \in Steps
    /\ (i - 1) \in sts[n] /\ (i \notin sts[n] \/ <<g, i>> \notin outs[n])
    /\ InputThere(W0, g, i)
    /\ (\E j \in i .. L - 1 : Wanted(W0, g, j)) \/ (i <= Front(W0, g) /\ i - 1 = MaxOf(sts[n]))
    /\ Settle([W0 EXCEPT !.sts[n] = (@ \ {i - 1}) \cup {i}, !.outs[n] = @ \cup {<<g, i>>}])
    /\ redo' = (redo \/ <<n, g, i>> \in done)
    /\ done' = done \cup {<<n, g, i>>}
    /\ UNCHANGED moved

\* a node never pulls its group's outputs
NoPullOut(n, i) == FALSE

\* a node leaves without checking (no rule 2 on leaving)
LeaveUnchecked(n) == TRUE
=============================================================================
