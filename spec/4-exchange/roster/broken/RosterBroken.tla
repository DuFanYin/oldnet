---------------------------- MODULE RosterBroken ----------------------------
(***************************************************************************)
(* Roster's broken variants: a configuration of this directory swaps one   *)
(* in ("Op <- Other"). Each must fail the property its configuration       *)
(* names.                                                                  *)
(***************************************************************************)
EXTENDS Roster

CONSTANT RELAY \* the one node the others exchange with (relay-only's alone)

\* rule 2, says no more: a node's entry says the shards the layout places in its storage, not what it holds
ToldByLayout(x, sh, st) == [sh |-> sh, st |-> {Home(x)}]
\* rule 2, says all: a node's entry says of its storage only what the layout places there
ToldLess(x, sh, st) == [sh |-> sh, st |-> st \cap {Home(x)}]

\* order: what came last stands, whatever was said first
TakesByArrival(x, g, h) == g # h
\* order: by the number alone, no start number (it begins again at a start)
TakesByNumber(x, g, h) == log[x][g].s > log[x][h].s

\* changed by its node alone: a node takes an entry of itself it hears like any other
TakesItselfBack == TRUE
\* ... and one whose storage was emptied never says itself again above what it hears of itself
LearnsNever(x, h) == FALSE

\* the round: a node exchanges only with one node, which goes round all (the roster told by that one)
TargetsRelay(a) == IF a = RELAY THEN {turn[a]} ELSE {RELAY}
\* the round: a node exchanges always with the same one, the next after it
TargetsOne(a) == {(a + 1) % N}
\* the round: it leaves out the nodes the node takes as absent
TargetsNotAbsent(a) ==
    LET d(x) == (x - turn[a] + N) % N
        c == {x \in Nodes \ {a} : ~absent[a][x]}
    IN IF c = {} THEN {} ELSE {CHOOSE x \in c : \A e \in c : d(x) <= d(e)}

\* both ways: a node asked never answers (only what the asker carried is taken)
AnswersNever(m, row) == FALSE

\* the layout's: an entry that says what the layout says is not sent (a node that says the layout's again, at a
\* later start, is not heard)
CarriedNotLayout(r) ==
    [x \in Nodes |-> IF log[x][r[x]].sh = Home(x) /\ log[x][r[x]].st = {Home(x)} THEN NOTHING ELSE r[x]]
=============================================================================
