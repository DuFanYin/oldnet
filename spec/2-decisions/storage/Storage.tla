------------------------------- MODULE Storage -------------------------------
(***************************************************************************)
(* Which shards' weights the nodes' storages hold, and what goes by it:    *)
(* whether the world is feasible, which node is assigned to a shard nobody *)
(* serves, and of whom a node pulls the weights it lacks. There is no      *)
(* request here. Integrated and Lanes have the request, and take for       *)
(* granted what is checked here: a node assigned to a shard comes to have  *)
(* its weights.                                                            *)
(*                                                                         *)
(* A storage outlives its node's stop, and is lost when it is emptied.     *)
(* What it holds is its node's own to say, the whole of it. A coordinator  *)
(* hears every node. A node that lacks its shard's weights does not: it    *)
(* hears the nodes the layout has hold them, those on its shard and the    *)
(* coordinator, and of any other that holds them only as the coordinator   *)
(* tells it. So a storage the coordinator counts is one the node can ask.  *)
(*                                                                         *)
(* A coordinator assigns a node that can be spared to a shard no believed  *)
(* node is on, and only while what it hears of is feasible. The role is    *)
(* taken when no coordinator is heard, so two may hold it for a while; of  *)
(* two, the one of the lower id steps down.                                *)
(*                                                                         *)
(* What a node says is heard some time after it is so, and at once by all  *)
(* that hear it. A shard's weights come whole, once a node that is up and  *)
(* holds them can be asked (Taken).                                        *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,      \* nodes; node n's home shard is n % S
    S,      \* shards
    F, RS,  \* at most F stops, at most RS restarts
    WP,     \* at most WP storages emptied
    MJ      \* at most MJ misjudgements: a node that is up is taken as absent

VARIABLES
    up,     \* up[n]: it is up
    shard,  \* shard[n]: the shard it is on, or was on when it took the coordinator's role
    role,   \* the nodes that hold the coordinator's role: on no shard while they do
    store,  \* store[n]: the shards whose weights its storage holds
    said,   \* said[n]: what n was last heard to say of itself (ABSENT: it is taken as absent)
    told,   \* told[n]: the nodes a coordinator told n of, that hold its shard's weights besides the layout's
    stops, restarts, wipes, misjudgements

faults == <<stops, restarts, wipes, misjudgements>>
vars == <<up, shard, role, store, said, told, faults>>

NONE == -1
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Home(n) == n % S
\* the nodes whose storages hold shard q by the layout: those whose home it is
Storers(q) == {n \in Nodes : Home(n) = q}

On(n) == IF n \in role THEN NONE ELSE shard[n]
\* what n says its storage holds: all of it
Says(n) == store[n]
Word(n) == [there |-> TRUE, on |-> On(n), store |-> Says(n)]
ABSENT == [there |-> FALSE, on |-> NONE, store |-> {}]
Believed(n) == said[n].there
CoordinatorHeard(n) == Believed(n) /\ said[n].on = NONE
\* what n's storage holds, as the others take it: as n last said
StoreOf(n) == said[n].store

-----------------------------------------------------------------------------
\* each node on its home shard, its storage holding that one and any others it pulled before
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ shard = [n \in Nodes |-> Home(n)]
    /\ role = {}
    /\ store \in {f \in [Nodes -> SUBSET Shards] : \A n \in Nodes : Home(n) \in f[n]}
    /\ said = [n \in Nodes |-> Word(n)]
    /\ told = [n \in Nodes |-> {}]
    /\ stops = 0 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0

\* n's word is heard, as it is now
Hear(n) ==
    /\ up[n] /\ said[n] # Word(n)
    /\ said' = [said EXCEPT ![n] = Word(n)]
    /\ UNCHANGED <<up, shard, role, store, told, faults>>

\* the only timeout: a node that is down is taken as absent
DeclareAbsent(n) ==
    /\ ~up[n] /\ Believed(n)
    /\ said' = [said EXCEPT ![n] = ABSENT]
    /\ UNCHANGED <<up, shard, role, store, told, faults>>

-----------------------------------------------------------------------------
(* A node whose storage lacks its shard's weights                          *)

Lacks(n) == up[n] /\ On(n) # NONE /\ shard[n] \notin store[n]

\* the nodes n can ask: those it hears by where it is, and those it was told of
Hears(n) == Storers(shard[n]) \cup {m \in Nodes : said[m].on = shard[n] \/ CoordinatorHeard(m)} \cup told[n]

\* one of them says it holds them, is up and does: they come into n's storage, and are loaded from there
Take(n) ==
    /\ Lacks(n)
    /\ \E m \in Hears(n) \ {n} : shard[n] \in StoreOf(m) /\ up[m] /\ shard[n] \in store[m]
    /\ store' = [store EXCEPT ![n] = @ \cup {shard[n]}]
    /\ told' = [told EXCEPT ![n] = {}]
    /\ UNCHANGED <<up, shard, role, said, faults>>

-----------------------------------------------------------------------------
(* The coordinator                                                         *)

\* the nodes a coordinator tells of to one that lacks shard q's weights: those that say they hold them and are not of the
\* layout's
Holders(q) == {m \in Nodes : q \in StoreOf(m)} \ Storers(q)

Tell(c, n) ==
    /\ c \in role /\ CoordinatorHeard(c) /\ Lacks(n) /\ told[n] # Holders(shard[n])
    /\ told' = [told EXCEPT ![n] = Holders(shard[n])]
    /\ UNCHANGED <<up, shard, role, store, said, faults>>

\* n, on shard q, can be spared: a node of a lower id is on q, as it last said
Spared(n, q) == \E m \in Nodes : m < n /\ said[m].on = q

\* no coordinator is heard: a node that can be spared takes the role, and serves no shard while it holds it
TakeOver(n) ==
    /\ up[n] /\ n \notin role /\ Spared(n, shard[n])
    /\ \A c \in Nodes \ {n} : ~CoordinatorHeard(c)
    /\ role' = role \cup {n}
    /\ told' = [told EXCEPT ![n] = {}]
    /\ UNCHANGED <<up, shard, store, said, faults>>

\* c hears a coordinator of a greater id: it is on its shard again
StepDown(c) ==
    /\ c \in role /\ \E d \in Nodes : d > c /\ CoordinatorHeard(d)
    /\ role' = role \ {c}
    /\ UNCHANGED <<up, shard, store, said, told, faults>>

\* what coordinator c hears of is feasible: as many nodes besides it as shards, and each shard's weights in the storage
\* of one of them, or its own
FeasibleTo(c) ==
    /\ Cardinality({x \in Nodes \ {c} : Believed(x)}) >= S
    /\ \A q \in Shards : q \in store[c] \/ \E x \in Nodes \ {c} : q \in StoreOf(x)
\* a coordinator that looks at no feasibility, and assigns whatever it hears of: the worlds named -unchecked swap it
\* in (FeasibleTo <- FeasibleAlways); on the worlds that look, it breaks NoVainMove (assign-whatever-is-heard)
FeasibleAlways(c) == TRUE

\* c, heard as a coordinator, assigns n, which can be spared by what is heard, to q, which no believed node is on. Which
\* node, of those that can be spared, is left open: one whose storage holds q pulls nothing, a matter of time alone
Assign(c, n, q) ==
    /\ c \in role /\ CoordinatorHeard(c) /\ FeasibleTo(c)
    /\ \A x \in Nodes : said[x].on # q
    /\ said[n].on # NONE /\ Spared(n, said[n].on)
    /\ up[n] /\ n \notin role /\ shard[n] # q
    /\ shard' = [shard EXCEPT ![n] = q]
    /\ told' = [told EXCEPT ![n] = {}]
    /\ UNCHANGED <<up, role, store, said, faults>>

-----------------------------------------------------------------------------
(* Faults                                                                  *)

Stop(n) ==
    /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ role' = role \ {n}
    /\ told' = [told EXCEPT ![n] = {}]
    /\ stops' = stops + 1
    /\ UNCHANGED <<shard, store, said, restarts, wipes, misjudgements>>

\* on its home shard; its storage as it was
Restart(n) ==
    /\ ~up[n] /\ restarts < RS
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ shard' = [shard EXCEPT ![n] = Home(n)]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<role, store, said, told, stops, wipes, misjudgements>>

\* a storage is emptied, its node up or down
Wipe(n) ==
    /\ store[n] # {} /\ wipes < WP
    /\ store' = [store EXCEPT ![n] = {}]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<up, shard, role, said, told, stops, restarts, misjudgements>>

\* a node that is up is taken as absent, until it is heard again
Misjudge(n) ==
    /\ up[n] /\ Believed(n) /\ misjudgements < MJ
    /\ said' = [said EXCEPT ![n] = ABSENT]
    /\ misjudgements' = misjudgements + 1
    /\ UNCHANGED <<up, shard, role, store, told, stops, restarts, wipes>>

-----------------------------------------------------------------------------
Assigns == \E c, n \in Nodes, q \in Shards : Assign(c, n, q)

Next ==
    \/ \E n \in Nodes : \/ Hear(n) \/ DeclareAbsent(n) \/ Take(n) \/ TakeOver(n) \/ StepDown(n)
                        \/ \E c \in Nodes : Tell(c, n)
                        \/ Stop(n) \/ Restart(n) \/ Wipe(n) \/ Misjudge(n)
    \/ Assigns

\* every act of the protocol's, and the timeout, is taken when it goes on being possible
Fairness ==
    /\ \A n \in Nodes : /\ WF_vars(Hear(n)) /\ WF_vars(DeclareAbsent(n)) /\ WF_vars(Take(n)) /\ WF_vars(StepDown(n))
                        /\ WF_vars(\E c \in Nodes : Tell(c, n))
    /\ WF_vars(\E n \in Nodes : TakeOver(n))
    /\ \A q \in Shards : WF_vars(\E c, n \in Nodes : Assign(c, n, q))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

\* a node up for each shard and one more for the coordinator's role, and each shard's weights in the storage of a node
\* that is up
Feasible ==
    /\ Cardinality({n \in Nodes : up[n]}) >= S + 1
    /\ \A q \in Shards : \E n \in Nodes : up[n] /\ q \in store[n]

\* each shard has a node on it that is up and has its weights
AllServed == \A q \in Shards : \E n \in Nodes : up[n] /\ On(n) = q /\ q \in store[n]

\* if the world stays feasible from some time on, every shard is served from some time on
Live == <>[]Feasible => <>[]AllServed

\* a node is assigned in a world that is not feasible only while something of it is not heard yet
Unheard == \E n \in Nodes : IF up[n] THEN said[n] # Word(n) ELSE Believed(n)
NoVainMove == [][Assigns => Feasible \/ Unheard]_vars

\* a node is assigned finitely many times, in any world: what a move in vain costs is one move
MovesEnd == <>[][~Assigns]_vars

=============================================================================
