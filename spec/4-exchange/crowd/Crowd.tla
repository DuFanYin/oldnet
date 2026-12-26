------------------------------- MODULE Crowd -------------------------------
(***************************************************************************)
(* Many nodes that ask the same one at once, each for a value of its own.  *)
(* Taking checks one asker, to which what others asked for is a count      *)
(* that goes down, and Places the asks a node keeps, for an asker that     *)
(* goes on asking that node. Here every asker goes by Taking's rule and    *)
(* may move on, and the asks a node keeps are the askers' own:             *)
(*                                                                         *)
(*   - A node keeps so many asks, each at its place, and gives for the     *)
(*     first of them. An ask said again stays at its place. One that is    *)
(*     given for has none any more: the asker asks for the next piece, and *)
(*     stands behind those that came meanwhile.                            *)
(*   - It tells an asker how much is before its value: what is before its  *)
(*     ask, or, where that finds no place, all the asks it keeps.          *)
(*   - An asker compares that with what it was told before, once the node  *)
(*     sent something in between (Taking's premise): with nothing given    *)
(*     and no less before it, it moves on to the next node, and round to   *)
(*     the first again. What was said before it left is not compared.      *)
(*                                                                         *)
(* So an asker whose ask finds no place goes round the nodes while others  *)
(* are given for. It checks that this costs time alone: every asker has    *)
(* its value in the end, and one whose ask is kept is never moved.         *)
(*                                                                         *)
(* An ask and its answer are one act: datagrams lost and late are          *)
(* Taking's. The askers are so many, and each wants one value: that the    *)
(* asks of others come to an end is Places' premise.                       *)
(***************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, Take

CONSTANTS
    N,        \* the nodes asked, 0 .. N - 1; every asker begins at node 0
    HOLD,     \* those of them that hold the values
    ASKERS,   \* the askers, 0 .. ASKERS - 1, each with a value of its own
    PIECES,   \* a value's pieces; an ask is for one of them, the next the asker lacks
    PLACES    \* the asks a node keeps

VARIABLES
    line,     \* line[x]: the asks x keeps, <<asker, piece>>, in the order they came
    at,       \* at[a]: the node a asks (NONE: none any more, in a broken variant)
    base,     \* base[a]: how much was before a's value in the answer the next one is compared with (NONE: no answer)
    sent,     \* sent[a]: the node a asks sent something since that answer
    gave,     \* gave[a]: ... a piece of a's
    got,      \* got[a]: the pieces a has, from the first on
    needless  \* a ghost: an asker once moved on from a node that kept its ask

vars == <<line, at, base, sent, gave, got, needless>>

NONE == -1
Nodes == 0 .. N - 1
Askers == 0 .. ASKERS - 1

Has(a) == got[a] = PIECES
\* where a's ask is among those x keeps (0: nowhere)
Place(x, a) == IF \E i \in DOMAIN line[x] : line[x][i][1] = a THEN CHOOSE i \in DOMAIN line[x] : line[x][i][1] = a ELSE 0
Without(q, i) == SubSeq(q, 1, i - 1) \o SubSeq(q, i + 1, Len(q))

\* rule: an ask said again, for what the asker lacks now, stays at its place
Again(q, i, ask) == [q EXCEPT ![i] = ask]
\* rule: what x says is before a's value: what is before a's ask; all x keeps, where that has no place
Before(x, a) == IF Place(x, a) > 0 THEN Place(x, a) - 1 ELSE Len(line[x])
\* rule: the turn goes round
After(x) == (x + 1) % N

Init ==
    /\ line = [x \in Nodes |-> <<>>]
    /\ at = [a \in Askers |-> 0]
    /\ base = [a \in Askers |-> NONE]
    /\ sent = [a \in Askers |-> FALSE] /\ gave = [a \in Askers |-> FALSE]
    /\ got = [a \in Askers |-> 0]
    /\ needless = FALSE

\* a goes by an answer: it stays, and compares the next with this one; or it asks the next node, and compares nothing
Stays(a, n) ==
    /\ base' = [base EXCEPT ![a] = n]
    /\ sent' = [sent EXCEPT ![a] = FALSE] /\ gave' = [gave EXCEPT ![a] = FALSE]
    /\ UNCHANGED <<at, needless>>
MovesOn(a, kept) ==
    /\ at' = [at EXCEPT ![a] = After(@)]
    /\ base' = [base EXCEPT ![a] = NONE]
    /\ sent' = [sent EXCEPT ![a] = FALSE] /\ gave' = [gave EXCEPT ![a] = FALSE]
    /\ needless' = (needless \/ kept)

\* a asks, as often as it likes. A node that lacks the value is passed. One that holds it keeps the ask, if it has a
\* place, and says how much is before the value
Ask(a) ==
    /\ ~Has(a) /\ at[a] # NONE
    /\ LET x == at[a]
           ask == <<a, got[a] + 1>>
           i == Place(x, a)
           n == Before(x, a)
           kept == i > 0 \/ Len(line[x]) < PLACES
       IN IF x \notin HOLD
          THEN MovesOn(a, FALSE) /\ UNCHANGED line
          ELSE /\ line' = [line EXCEPT ![x] = IF i > 0 THEN Again(@, i, ask) ELSE IF kept THEN Append(@, ask) ELSE @]
               /\ IF base[a] = NONE \/ gave[a] \/ (sent[a] /\ n < base[a]) THEN Stays(a, n)
                  ELSE IF sent[a] THEN MovesOn(a, kept)
                  ELSE UNCHANGED <<at, base, sent, gave, needless>>
    /\ UNCHANGED got

\* x gives for the first of the asks it keeps, whether that asker still asks it or not
Give(x) ==
    /\ line[x] # <<>>
    /\ LET a == Head(line[x])[1]
           p == Head(line[x])[2]
           heeds(b) == at[b] = x /\ base[b] # NONE /\ ~Has(b)
       IN /\ got' = IF p = got[a] + 1 THEN [got EXCEPT ![a] = p] ELSE got
          /\ sent' = [b \in Askers |-> sent[b] \/ heeds(b)]
          /\ gave' = [gave EXCEPT ![a] = @ \/ heeds(a)]
    /\ line' = [line EXCEPT ![x] = Tail(@)]
    /\ UNCHANGED <<at, base, needless>>

\* x lets go of the ask of one that says it no more (it asks another, or has its value)
Forget(x, a) ==
    /\ Place(x, a) > 0 /\ (at[a] # x \/ Has(a))
    /\ line' = [line EXCEPT ![x] = Without(@, Place(x, a))]
    /\ UNCHANGED <<at, base, sent, gave, got, needless>>

Next ==
    \/ \E a \in Askers : Ask(a)
    \/ \E x \in Nodes : Give(x) \/ \E a \in Askers : Forget(x, a)

Fairness == (\A a \in Askers : WF_vars(Ask(a))) /\ (\A x \in Nodes : WF_vars(Give(x)))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ \A x \in Nodes : /\ Len(line[x]) <= PLACES /\ (x \notin HOLD => line[x] = <<>>)
                        /\ \A i \in DOMAIN line[x] : line[x][i] \in Askers \X (1 .. PIECES)
                        /\ \A i, j \in DOMAIN line[x] : line[x][i][1] = line[x][j][1] => i = j
    /\ at \in [Askers -> Nodes \cup {NONE}] /\ base \in [Askers -> NONE .. PLACES]
    /\ sent \in [Askers -> BOOLEAN] /\ gave \in [Askers -> BOOLEAN]
    /\ got \in [Askers -> 0 .. PIECES] /\ needless \in BOOLEAN

\* every asker has its value in the end, however many ask
Taken == \A a \in Askers : TakenOf(HOLD # {}, Has(a))

\* an asker whose ask the node keeps is never moved on from it
KeptStays == ~needless

=============================================================================
