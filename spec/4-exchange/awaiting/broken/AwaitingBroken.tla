--------------------------- MODULE AwaitingBroken ---------------------------
(***************************************************************************)
(* Awaiting's broken variants: a configuration of this directory swaps one *)
(* in ("Op <- Other"). Each must fail the property its configuration       *)
(* names.                                                                  *)
(***************************************************************************)
EXTENDS Awaiting

\* a node is refuted by whatever the taker last heard of it, however old: what the counterpart said before the taker
\* began to lack the value (it was not loaded yet) takes the taker off the plan
RefutedByOld(x) == quiet[x] \/ view[x] = "neither"

\* a node adds what a list names to what it kept, and takes nothing away: what the taker awaits no more stays
ListArrivesAdds(m) ==
    /\ m \in lists
    /\ lists' = lists \ {m}
    /\ LET x == m.to
           names == glist[x] \/ m.names
           ver == IF m.ver >= gver[x] THEN m.ver ELSE gver[x]
       IN /\ glist' = [glist EXCEPT ![x] = names]
          /\ gver' = [gver EXCEPT ![x] = ver]
          /\ IF names /\ holds[x] /\ (gen[x] = 0 \/ m.heard >= gen[x])
             THEN Gives(x, ver)
             ELSE /\ answers' = [answers EXCEPT ![x] = Append(@, [rec |-> Rec(x), ver |-> ver, gives |-> FALSE, gen |-> gen[x]])]
                  /\ UNCHANGED <<gen, gave, wasted>>
    /\ UNCHANGED <<world, need, evidence, list, search, finds, lostgive, ownfault, wasblocked, hist, counts>>

\* the search only with no source: while the value is awaited of a node, no other is asked, however long it takes
FindNoSource(x) ==
    /\ Lacks /\ Source = NONE
    /\ \A f \in finds : f.to # x
    /\ answers[x] = <<>>
    /\ TurnNext(Nodes, last, x, quiet, skipped)
    /\ skipped' = TurnCounted(Nodes, last, x, skipped)
    /\ last' = x
    /\ waiting' = [waiting EXCEPT ![x] = TRUE]
    /\ finds' = IF up[x] THEN finds \cup {[to |-> x, heard |-> heardgen[x]]} ELSE finds
    /\ UNCHANGED <<world, need, view, since, quiet, heardgen, list, copy, gen, lists, answers, history, counts>>
=============================================================================
