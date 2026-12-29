------------------------------ MODULE AskPlaces -------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - asks of what lies in the storage, waiting to be read, have places of    *)
(*   their own, so many and no more; an ask that finds none is answered      *)
(*   all the same                                                            *)
(* - who lacks a value goes on asking; it may leave off only as long as      *)
(*   the node says that it keeps the ask                                     *)
(* In worlds of: one fetcher, one node, one value of one piece; one or two   *)
(* places of each kind and up to three asks of others; up to two datagrams   *)
(* lost, one restart.                                                        *)
(* Checked: two worlds to the end, the largest of 17,745 distinct states;    *)
(* three broken rules and one broken premise, each caught. All of it takes   *)
(* less than a minute on eight CPUs, four at a time (../../expected.tsv).    *)
(*                                                                           *)
(* Where a node keeps the asks it cannot provide for at once. It keeps a     *)
(* bounded number, whoever asks and however many they are. Fetch and         *)
(* StorageReads take it that the fetcher's ask is kept; this module checks   *)
(* what comes of the bound, for one node, one fetcher and one value.         *)
(*                                                                           *)
(*   - Asks of two kinds are kept, each in places of its own. An ask for     *)
(*     what is in the node's storage waits for the read: the core, without   *)
(*     which nothing in a storage is provided. An ask for what is not        *)
(*     produced yet waits for it to be produced: an optimization, which      *)
(*     spares a one-way delay.                                               *)
(* - An ask that finds no place of its kind is answered all the same and not *)
(*   kept. The fetcher asks again.                                           *)
(* - The fetcher says its ask again, over and over, but for one case: the    *)
(*   node says that it keeps it. That the node heard the ask is not that.    *)
(* - "It keeps it" is said of now. The node says in its datagrams, as its    *)
(*   state is, whether it keeps the fetcher's ask, and the fetcher goes by   *)
(*   the latest word: once the node provided the value, or restarted, it     *)
(*   keeps the ask no more and says so, and a fetcher that lacks the value   *)
(*   still asks again.                                                       *)
(*                                                                           *)
(* This stands on one premise: whoever has an ask for what is in a storage   *)
(* kept is done some day (a shard's weights, a log). The asks for what is    *)
(* not produced yet have no end: each step brings the next.                  *)
(*****************************************************************************)
EXTENDS Integers, FetchGuarantee

CONSTANTS
    StoredPlaces,  \* the places for asks of what is in the node's storage
    UnproducedPlaces,  \* the places for asks of what is not produced yet
    MaxOtherAsks,  \* others' asks for what is in the storage, in all
    MaxLosses,     \* at most MaxLosses datagrams are lost
    MaxRestarts    \* the node restarts at most so often: its memory is lost, its storage is not

ASSUME {StoredPlaces, UnproducedPlaces} \subseteq Nat \ {0} /\ {MaxOtherAsks, MaxLosses, MaxRestarts} \subseteq Nat

VARIABLES
    is_produced,        \* the value is produced, and in the node's storage
    other_stored_asks,  \* others' asks kept for what is in the storage
    other_unproduced_asks,  \* others' asks kept for what is not produced yet
    kept_place,         \* where the fetcher's ask is kept: "none", "stored", "unproduced"
    has_heard_ask,      \* the node heard the fetcher's ask (since it started): read by a broken variant alone
    ask_in_flight,      \* an ask is on its way
    word_in_flight,     \* the node's latest datagram, on its way: "none": nothing is; "kept", "not": it keeps the ask,
                        \* or not
    value_in_flight,    \* the value is on its way
    believes_ask_kept,  \* the fetcher's: the node keeps its ask, by the latest word of it
    has_value,          \* the fetcher has the value
    other_asks, losses, restarts

others == <<other_stored_asks, other_unproduced_asks>>
node == <<is_produced, others, kept_place, has_heard_ask>>
in_flight == <<ask_in_flight, word_in_flight, value_in_flight>>
fetcher == <<believes_ask_kept, has_value>>
counts == <<other_asks, losses, restarts>>
vars == <<node, in_flight, fetcher, counts>>

FetcherAsksIn(p) == IF kept_place = p THEN 1 ELSE 0
\* rule: the two kinds have places of their own
StoredPlaceFree == other_stored_asks + FetcherAsksIn("stored") < StoredPlaces
UnproducedPlaceFree == other_unproduced_asks + FetcherAsksIn("unproduced") < UnproducedPlaces
\* rule: what the node says of the fetcher's ask: whether it keeps it now
SaysItKeepsAsk == kept_place # "none"
\* rule: the fetcher goes by the latest word
BelievesKept(w) == w = "kept"
\* the premise: the asks for what is in a storage come to an end
OthersMayAsk == other_asks < MaxOtherAsks

Init ==
    /\ is_produced \in BOOLEAN
    /\ other_stored_asks = 0 /\ other_unproduced_asks \in 0 .. UnproducedPlaces
    /\ kept_place = "none" /\ has_heard_ask = FALSE /\ ask_in_flight = FALSE /\ word_in_flight = "none"
    /\ value_in_flight = FALSE /\ believes_ask_kept = FALSE /\ has_value = FALSE
    /\ other_asks = 0 /\ losses = 0 /\ restarts = 0

\* the fetcher asks, again and again, unless the node keeps its ask
Ask ==
    /\ ~believes_ask_kept /\ ~ask_in_flight
    /\ ask_in_flight' = TRUE
    /\ UNCHANGED <<node, word_in_flight, value_in_flight, fetcher, counts>>

\* the ask comes to the node, which keeps it if a place of its kind is free
AskArrives ==
    /\ ask_in_flight
    /\ ask_in_flight' = FALSE
    /\ has_heard_ask' = TRUE
    /\ kept_place' = IF kept_place # "none" THEN kept_place
                     ELSE IF is_produced THEN (IF StoredPlaceFree THEN "stored" ELSE "none")
                     ELSE (IF UnproducedPlaceFree THEN "unproduced" ELSE "none")
    /\ UNCHANGED <<is_produced, others, word_in_flight, value_in_flight, fetcher, counts>>

AskLost ==
    /\ ask_in_flight /\ losses < MaxLosses
    /\ ask_in_flight' = FALSE
    /\ losses' = losses + 1
    /\ UNCHANGED <<node, word_in_flight, value_in_flight, fetcher, other_asks, restarts>>

\* the node's datagrams, an answer to an ask or any other: each says whether the ask is kept as the datagram is made,
\* and the later stands
SendWord ==
    /\ word_in_flight' = IF SaysItKeepsAsk THEN "kept" ELSE "not"
    /\ word_in_flight' # word_in_flight
    /\ UNCHANGED <<node, ask_in_flight, value_in_flight, fetcher, counts>>

WordArrives ==
    /\ word_in_flight # "none"
    /\ believes_ask_kept' = BelievesKept(word_in_flight)
    /\ word_in_flight' = "none"
    /\ UNCHANGED <<node, ask_in_flight, value_in_flight, has_value, counts>>

WordLost ==
    /\ word_in_flight # "none" /\ losses < MaxLosses
    /\ word_in_flight' = "none"
    /\ losses' = losses + 1
    /\ UNCHANGED <<node, ask_in_flight, value_in_flight, fetcher, other_asks, restarts>>

\* the value is produced: an ask kept for it is provided for, and so is one kept for what is in the storage, once it is
\* read
ProduceValue ==
    /\ ~is_produced
    /\ is_produced' = TRUE
    /\ UNCHANGED <<others, kept_place, has_heard_ask, in_flight, fetcher, counts>>

ProvideValue ==
    /\ is_produced /\ kept_place # "none"
    /\ value_in_flight' = TRUE
    /\ kept_place' = "none"
    /\ UNCHANGED <<is_produced, others, has_heard_ask, ask_in_flight, word_in_flight, fetcher, counts>>

ValueArrives ==
    /\ value_in_flight
    /\ value_in_flight' = FALSE
    /\ has_value' = TRUE
    /\ UNCHANGED <<node, ask_in_flight, word_in_flight, believes_ask_kept, counts>>

ValueLost ==
    /\ value_in_flight /\ losses < MaxLosses
    /\ value_in_flight' = FALSE
    /\ losses' = losses + 1
    /\ UNCHANGED <<node, ask_in_flight, word_in_flight, fetcher, other_asks, restarts>>

\* others: an ask for what is in the storage is kept, and provided for
OtherAsksForStored ==
    /\ StoredPlaceFree /\ OthersMayAsk
    /\ other_stored_asks' = other_stored_asks + 1
    /\ other_asks' = IF other_asks < MaxOtherAsks THEN other_asks + 1 ELSE other_asks
    /\ UNCHANGED <<is_produced, other_unproduced_asks, kept_place, has_heard_ask, in_flight, fetcher, losses, restarts>>

OtherStoredProvided ==
    /\ other_stored_asks > 0
    /\ other_stored_asks' = other_stored_asks - 1
    /\ UNCHANGED <<is_produced, other_unproduced_asks, kept_place, has_heard_ask, in_flight, fetcher, counts>>

\* ... and one for what is not produced yet, for ever: what it waits for is produced, and the next comes
OtherAsksForUnproduced ==
    /\ UnproducedPlaceFree
    /\ other_unproduced_asks' = other_unproduced_asks + 1
    /\ UNCHANGED <<is_produced, other_stored_asks, kept_place, has_heard_ask, in_flight, fetcher, counts>>

OtherUnproducedProduced ==
    /\ other_unproduced_asks > 0
    /\ other_unproduced_asks' = other_unproduced_asks - 1
    /\ UNCHANGED <<is_produced, other_stored_asks, kept_place, has_heard_ask, in_flight, fetcher, counts>>

\* the node restarts: the asks it kept are lost, with what it had on its way
Restart ==
    /\ restarts < MaxRestarts
    /\ other_stored_asks' = 0 /\ other_unproduced_asks' = 0 /\ kept_place' = "none" /\ has_heard_ask' = FALSE
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<is_produced, in_flight, fetcher, other_asks, losses>>

Next ==
    /\ ~has_value
    /\ \/ Ask \/ AskArrives \/ AskLost \/ SendWord \/ WordArrives \/ WordLost
       \/ ProduceValue \/ ProvideValue \/ ValueArrives \/ ValueLost
       \/ OtherAsksForStored \/ OtherStoredProvided \/ OtherAsksForUnproduced \/ OtherUnproducedProduced \/ Restart

\* (nothing says the value is ever produced; what others wait for is)
Fairness ==
    /\ WF_vars(Ask) /\ WF_vars(AskArrives) /\ WF_vars(SendWord) /\ WF_vars(WordArrives)
    /\ WF_vars(ProvideValue) /\ WF_vars(ValueArrives) /\ WF_vars(OtherStoredProvided)
    /\ WF_vars(OtherUnproducedProduced)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_produced \in BOOLEAN /\ has_heard_ask \in BOOLEAN /\ ask_in_flight \in BOOLEAN /\ value_in_flight \in BOOLEAN
    /\ believes_ask_kept \in BOOLEAN
    /\ has_value \in BOOLEAN /\ word_in_flight \in {"none", "kept", "not"}
    /\ kept_place \in {"none", "stored", "unproduced"}
    /\ {other_stored_asks, other_unproduced_asks} \subseteq 0 .. StoredPlaces + UnproducedPlaces
    /\ other_asks \in 0 .. MaxOtherAsks /\ losses \in 0 .. MaxLosses /\ restarts \in 0 .. MaxRestarts

\* the node keeps no more asks than it has places, of all who ask
KeptAsksBounded ==
    other_stored_asks + other_unproduced_asks + (IF kept_place = "none" THEN 0 ELSE 1)
        <= StoredPlaces + UnproducedPlaces

\* a value the node holds, or comes to produce, is taken, whoever else asks
Fetched == FetchedWhenHeld(is_produced, has_value)

=============================================================================
