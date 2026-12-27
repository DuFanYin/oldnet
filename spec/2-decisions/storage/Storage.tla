------------------------------- MODULE Storage -------------------------------
(***************************************************************************)
(* Which shards' weights the nodes' storages hold, and what goes by it:    *)
(* which node goes to a shard nobody serves, and of whom a node pulls the  *)
(* weights it lacks. There is no request here. Whole has the request, and  *)
(* takes for granted what is checked here: a node on a shard comes to have *)
(* its weights.                                                            *)
(*                                                                         *)
(* A storage outlives its node's stop, and is lost when it is emptied.     *)
(* What it holds is its node's own to say, the whole of it, and every node *)
(* comes to hear it (Listed). The last copy of a shard's weights may be in *)
(* the storage of a node that pulled them and left the shard since: who    *)
(* lacks them asks whoever says it holds them, wherever that one is.       *)
(*                                                                         *)
(* A node that can be spared goes by itself to a shard no believed node is *)
(* on: of the pairs of such a node and such a shard, taken in one order,   *)
(* the one it is in says where (../filling/, which has each node judge by  *)
(* a roster of its own). First in that order come the pairs where the node *)
(* has the shard's weights in its storage already, then those that leave a *)
(* node with its own shard's weights behind. It does not ask whether the   *)
(* world is feasible: a move in vain costs the move, and there are         *)
(* finitely many.                                                          *)
(*                                                                         *)
(* What a node says is heard some time after it is so, and at once by all. *)
(* A shard's weights come whole, once a node that is up and holds them can *)
(* be asked (Taken).                                                       *)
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
    shard,  \* shard[n]: the shard it is on
    store,  \* store[n]: the shards whose weights its storage holds
    said,   \* said[n]: what n was last heard to say of itself (ABSENT: it is taken as absent)
    stops, restarts, wipes, misjudgements

faults == <<stops, restarts, wipes, misjudgements>>
vars == <<up, shard, store, said, faults>>

NONE == -1
Nodes == 0 .. N - 1
Shards == 0 .. S - 1
Home(n) == n % S

\* what n says its storage holds: all of it
Says(n) == store[n]
Word(n) == [there |-> TRUE, on |-> shard[n], store |-> Says(n)]
ABSENT == [there |-> FALSE, on |-> NONE, store |-> {}]
Believed(n) == said[n].there
\* what n's storage holds, as the others take it: as n last said
StoreOf(n) == said[n].store

-----------------------------------------------------------------------------
\* each node on its home shard, its storage holding that one and any others it pulled before
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ shard = [n \in Nodes |-> Home(n)]
    /\ store \in {f \in [Nodes -> SUBSET Shards] : \A n \in Nodes : Home(n) \in f[n]}
    /\ said = [n \in Nodes |-> Word(n)]
    /\ stops = 0 /\ restarts = 0 /\ wipes = 0 /\ misjudgements = 0

\* n's word is heard, as it is now
Hear(n) ==
    /\ up[n] /\ said[n] # Word(n)
    /\ said' = [said EXCEPT ![n] = Word(n)]
    /\ UNCHANGED <<up, shard, store, faults>>

\* the only timeout: a node that is down is taken as absent
DeclareAbsent(n) ==
    /\ ~up[n] /\ Believed(n)
    /\ said' = [said EXCEPT ![n] = ABSENT]
    /\ UNCHANGED <<up, shard, store, faults>>

-----------------------------------------------------------------------------
(* A node whose storage lacks its shard's weights                          *)

Lacks(n) == up[n] /\ shard[n] \notin store[n]

\* a node says it holds them, is up and does: they come into n's storage, and are loaded from there
Take(n) ==
    /\ Lacks(n)
    /\ \E m \in Nodes \ {n} : shard[n] \in StoreOf(m) /\ up[m] /\ shard[n] \in store[m]
    /\ store' = [store EXCEPT ![n] = @ \cup {shard[n]}]
    /\ UNCHANGED <<up, shard, said, faults>>

-----------------------------------------------------------------------------
(* A shard no node is on                                                   *)

\* n, on shard q, can be spared: a node of a lower id is on q, as it last said
Spared(n, q) == \E m \in Nodes : m < n /\ said[m].on = q

Spares == {n \in Nodes : Believed(n) /\ Spared(n, said[n].on)}
Empties == {q \in Shards : \A n \in Nodes : said[n].on # q}
\* the order of the pairs, by what is heard: the shard's weights in the node's storage first; then one left behind on
\* its shard that has that shard's; then any order that is the same for all
Key(n, q) == (IF q \in StoreOf(n) THEN 0 ELSE 1000)
             + (IF \E m \in Nodes \ {n} : said[m].on = said[n].on /\ said[n].on \in StoreOf(m) THEN 0 ELSE 500)
             + ((n + q) % S) * N * S + n * S + q
RECURSIVE Paired(_, _)
Paired(X, Q) ==
    IF X = {} \/ Q = {} THEN {}
    ELSE LET first == CHOOSE pr \in X \X Q : \A r \in X \X Q : Key(pr[1], pr[2]) <= Key(r[1], r[2])
         IN {first} \cup Paired(X \ {first[1]}, Q \ {first[2]})

\* a node of a lower id, asked by n, answers that it is on n's shard: so it is up. (That one that answered may stop
\* before n goes is ../filling/'s, where a word and the move are two steps.)
Answered(n) == \E m \in Nodes : m < n /\ said[m].on = shard[n] /\ up[m] /\ shard[m] = shard[n]

\* n finds itself paired with q, and goes there on such an answer
Fill(n, q) ==
    /\ up[n] /\ shard[n] # q /\ Answered(n)
    /\ <<n, q>> \in Paired(Spares, Empties)
    /\ shard' = [shard EXCEPT ![n] = q]
    /\ UNCHANGED <<up, store, said, faults>>

-----------------------------------------------------------------------------
(* Faults                                                                  *)

Stop(n) ==
    /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ stops' = stops + 1
    /\ UNCHANGED <<shard, store, said, restarts, wipes, misjudgements>>

\* on its home shard; its storage as it was
Restart(n) ==
    /\ ~up[n] /\ restarts < RS
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ shard' = [shard EXCEPT ![n] = Home(n)]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<store, said, stops, wipes, misjudgements>>

\* a storage is emptied, its node up or down
Wipe(n) ==
    /\ store[n] # {} /\ wipes < WP
    /\ store' = [store EXCEPT ![n] = {}]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<up, shard, said, stops, restarts, misjudgements>>

\* a node that is up is taken as absent, until it is heard again
Misjudge(n) ==
    /\ up[n] /\ Believed(n) /\ misjudgements < MJ
    /\ said' = [said EXCEPT ![n] = ABSENT]
    /\ misjudgements' = misjudgements + 1
    /\ UNCHANGED <<up, shard, store, stops, restarts, wipes>>

-----------------------------------------------------------------------------
Fills == \E n \in Nodes, q \in Shards : Fill(n, q)

Next ==
    \/ \E n \in Nodes : \/ Hear(n) \/ DeclareAbsent(n) \/ Take(n)
                        \/ Stop(n) \/ Restart(n) \/ Wipe(n) \/ Misjudge(n)
    \/ Fills

\* every act of the protocol's, and the timeout, is taken when it goes on being possible
Fairness ==
    /\ \A n \in Nodes : /\ WF_vars(Hear(n)) /\ WF_vars(DeclareAbsent(n)) /\ WF_vars(Take(n))
                        /\ WF_vars(\E q \in Shards : Fill(n, q))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

\* a node up for each shard, and each shard's weights in the storage of a node that is up
Feasible ==
    /\ Cardinality({n \in Nodes : up[n]}) >= S
    /\ \A q \in Shards : \E n \in Nodes : up[n] /\ q \in store[n]

\* each shard has a node on it that is up and has its weights
AllServed == \A q \in Shards : \E n \in Nodes : up[n] /\ shard[n] = q /\ q \in store[n]

\* if the world stays feasible from some time on, every shard is served from some time on
Live == <>[]Feasible => <>[]AllServed

\* there are finitely many moves, in any world: what a move in vain costs is one move
MovesEnd == <>[][~Fills]_vars

=============================================================================
