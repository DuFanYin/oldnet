----------------------------- MODULE ManyFetchers -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - many nodes that ask the same one at once cost each other time and       *)
(*   nothing else, by the rules of ../fetch/ and ../ask-places/              *)
(* In worlds of: three or four fetchers with a value of two pieces each, two *)
(* nodes, one or two places; no fault.                                       *)
(* Checked: three worlds to the end, the largest of 50,132 distinct          *)
(* states; three broken rules, each caught. All of it takes less than a      *)
(* minute on eight CPUs, four at a time (../../expected.tsv).                *)
(*                                                                           *)
(* Many nodes that ask the same one at once, each for a value of its own.    *)
(* Fetch checks one fetcher, to which what others asked for is a count that  *)
(* goes down, and AskPlaces the asks a node keeps, for a fetcher that goes   *)
(* on asking that node. Here every fetcher goes by Fetch's rule and may      *)
(* switch, and the asks a node keeps are the fetchers' own:                  *)
(*                                                                           *)
(* - A node keeps so many asks, each at its place, and provides for the      *)
(*   first of them. An ask said again stays at its place. One that is        *)
(*   provided for has none any more: the fetcher asks for the next piece,    *)
(*   and stands behind those that came meanwhile.                            *)
(* - It tells a fetcher how much is before its value: what is before its     *)
(*   ask, or, where that finds no place, all the asks it keeps.              *)
(* - A fetcher compares that with what it was told before, once the node     *)
(*   sent something in between (Fetch's premise): with nothing provided and  *)
(*   no less before it, it switches to the next node, and round to the first *)
(*   again. What was said before it switched is not compared.                *)
(*                                                                           *)
(* So a fetcher whose ask finds no place goes round the nodes while others   *)
(* are provided for. It checks that this costs time alone: every fetcher has *)
(* its value in the end, and one whose ask is kept is never moved.           *)
(*                                                                           *)
(* An ask and its answer are one act: datagrams lost and late are Fetch's.   *)
(* The fetchers are so many, and each wants one value: that the asks of      *)
(* others come to an end is AskPlaces' premise. No ask is left behind at a   *)
(* node: a fetcher switches only from one that did not keep its ask          *)
(* (KeptAskNeverSwitched), and has its value by its ask alone.               *)
(*****************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, FetchGuarantee

CONSTANTS
    N,             \* the nodes asked, 0 .. N - 1; every fetcher begins at node 0
    HolderNodes,   \* those of them that hold the values
    FetcherCount,  \* the fetchers, 0 .. FetcherCount - 1, each with a value of its own
    PieceCount,    \* a value's pieces; an ask is for one of them, the next the fetcher lacks
    PlacesPerNode  \* the asks a node keeps

ASSUME {N, FetcherCount, PieceCount, PlacesPerNode} \subseteq Nat \ {0} /\ HolderNodes \subseteq 0 .. N - 1

VARIABLES
    kept_asks,            \* [x]: the asks x keeps, <<fetcher, piece>>, in the order they came
    asked_node,           \* [a]: the node a asks (None: none any more, in a broken variant)
    compared_ahead,       \* [a]: how much was before a's value in the answer the next one is compared with (None: no
                          \* answer)
    sent_since_compared,  \* [a]: the node a asks sent something since that answer
    provided_since_compared,  \* [a]: ... a piece of a's
    received_pieces,      \* [a]: the pieces a has, from the first on
    needless_switch       \* a ghost: a fetcher once switched from a node that kept its ask

vars ==
    <<kept_asks, asked_node, compared_ahead, sent_since_compared, provided_since_compared, received_pieces,
      needless_switch>>

None == -1
Nodes == 0 .. N - 1
Fetchers == 0 .. FetcherCount - 1

HasValue(a) == received_pieces[a] = PieceCount
\* where a's ask is among those x keeps (0: nowhere)
PlaceOf(x, a) == IF \E i \in DOMAIN kept_asks[x] : kept_asks[x][i][1] = a
                 THEN CHOOSE i \in DOMAIN kept_asks[x] : kept_asks[x][i][1] = a ELSE 0
Without(q, i) == SubSeq(q, 1, i - 1) \o SubSeq(q, i + 1, Len(q))

\* rule: an ask said again, for what the fetcher lacks now, stays at its place
AskSaidAgain(q, i, ask) == [q EXCEPT ![i] = ask]
\* rule: what x says is before a's value: what is before a's ask; all x keeps, where that has no place
AheadOf(x, a) == IF PlaceOf(x, a) > 0 THEN PlaceOf(x, a) - 1 ELSE Len(kept_asks[x])
\* rule: the round goes on past the last
NextNode(x) == (x + 1) % N

Init ==
    /\ kept_asks = [x \in Nodes |-> <<>>]
    /\ asked_node = [a \in Fetchers |-> 0]
    /\ compared_ahead = [a \in Fetchers |-> None]
    /\ sent_since_compared = [a \in Fetchers |-> FALSE] /\ provided_since_compared = [a \in Fetchers |-> FALSE]
    /\ received_pieces = [a \in Fetchers |-> 0]
    /\ needless_switch = FALSE

\* a goes by an answer: it stays, and compares the next with this one; or it asks the next node, and compares nothing
StaysWithNode(a, n) ==
    /\ compared_ahead' = [compared_ahead EXCEPT ![a] = n]
    /\ sent_since_compared' = [sent_since_compared EXCEPT ![a] = FALSE]
    /\ provided_since_compared' = [provided_since_compared EXCEPT ![a] = FALSE]
    /\ UNCHANGED <<asked_node, needless_switch>>
SwitchesToNextNode(a, is_kept) ==
    /\ asked_node' = [asked_node EXCEPT ![a] = NextNode(@)]
    /\ compared_ahead' = [compared_ahead EXCEPT ![a] = None]
    /\ sent_since_compared' = [sent_since_compared EXCEPT ![a] = FALSE]
    /\ provided_since_compared' = [provided_since_compared EXCEPT ![a] = FALSE]
    /\ needless_switch' = (needless_switch \/ is_kept)

\* a asks, as often as it likes. A node that lacks the value is passed. One that holds it keeps the ask, if it has a
\* place, and says how much is before the value
Ask(a) ==
    /\ ~HasValue(a) /\ asked_node[a] # None
    /\ LET x == asked_node[a]
           ask == <<a, received_pieces[a] + 1>>
           place == PlaceOf(x, a)
           ahead == AheadOf(x, a)
           is_kept == place > 0 \/ Len(kept_asks[x]) < PlacesPerNode
       IN IF x \notin HolderNodes
          THEN SwitchesToNextNode(a, FALSE) /\ UNCHANGED kept_asks
          ELSE /\ kept_asks' = [kept_asks EXCEPT ![x] = IF place > 0 THEN AskSaidAgain(@, place, ask)
                                                        ELSE IF is_kept THEN Append(@, ask) ELSE @]
               /\ IF compared_ahead[a] = None \/ provided_since_compared[a]
                     \/ (sent_since_compared[a] /\ ahead < compared_ahead[a]) THEN StaysWithNode(a, ahead)
                  ELSE IF sent_since_compared[a] THEN SwitchesToNextNode(a, is_kept)
                  ELSE UNCHANGED <<asked_node, compared_ahead, sent_since_compared, provided_since_compared,
                                   needless_switch>>
    /\ UNCHANGED received_pieces

\* x provides for the first of the asks it keeps
ProvideFirst(x) ==
    /\ kept_asks[x] # <<>>
    /\ LET a == Head(kept_asks[x])[1]
           p == Head(kept_asks[x])[2]
           heeds(b) == asked_node[b] = x /\ compared_ahead[b] # None /\ ~HasValue(b)
       IN /\ received_pieces' = IF p = received_pieces[a] + 1 THEN [received_pieces EXCEPT ![a] = p]
                                ELSE received_pieces
          /\ sent_since_compared' = [b \in Fetchers |-> sent_since_compared[b] \/ heeds(b)]
          /\ provided_since_compared' = [provided_since_compared EXCEPT ![a] = @ \/ heeds(a)]
    /\ kept_asks' = [kept_asks EXCEPT ![x] = Tail(@)]
    /\ UNCHANGED <<asked_node, compared_ahead, needless_switch>>

Next ==
    \/ \E a \in Fetchers : Ask(a)
    \/ \E x \in Nodes : ProvideFirst(x)

Fairness == (\A a \in Fetchers : WF_vars(Ask(a))) /\ (\A x \in Nodes : WF_vars(ProvideFirst(x)))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ \A x \in Nodes : /\ Len(kept_asks[x]) <= PlacesPerNode /\ (x \notin HolderNodes => kept_asks[x] = <<>>)
                        /\ \A i \in DOMAIN kept_asks[x] : kept_asks[x][i] \in Fetchers \X (1 .. PieceCount)
                        /\ \A i, j \in DOMAIN kept_asks[x] : kept_asks[x][i][1] = kept_asks[x][j][1] => i = j
    /\ asked_node \in [Fetchers -> Nodes \cup {None}] /\ compared_ahead \in [Fetchers -> None .. PlacesPerNode]
    /\ sent_since_compared \in [Fetchers -> BOOLEAN] /\ provided_since_compared \in [Fetchers -> BOOLEAN]
    /\ received_pieces \in [Fetchers -> 0 .. PieceCount] /\ needless_switch \in BOOLEAN

\* every fetcher has its value in the end, however many ask
Fetched == \A a \in Fetchers : FetchedWhenHeld(HolderNodes # {}, HasValue(a))

\* a fetcher whose ask the node keeps is never switched from it
KeptAskNeverSwitched == ~needless_switch

=============================================================================
