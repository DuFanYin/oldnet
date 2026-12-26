------------------------------- MODULE Places -------------------------------
(***************************************************************************)
(* Where a node keeps the asks it cannot give for at once. It keeps a      *)
(* bounded number, whoever asks and however many they are. Taking and      *)
(* Reading take it that the asker's ask is kept; this module checks what   *)
(* comes of the bound, for one node, one asker and one value.              *)
(*                                                                         *)
(*   - Asks of two kinds are kept, each in places of its own. An ask for   *)
(*     what is in the node's storage waits for the read: the core, without *)
(*     which nothing in a storage is given. An ask for what is not made    *)
(*     yet waits for it to be made: an optimization, which spares a trip.  *)
(*   - An ask that finds no place of its kind is answered all the same and *)
(*     not kept. The asker asks again.                                     *)
(*   - The asker says its ask again, over and over, but for one case: the  *)
(*     node says that it keeps it. That the node heard the ask is not      *)
(*     that.                                                               *)
(*   - "It keeps it" is said of now. The node says in its datagrams, as    *)
(*     its state is, whether it keeps the asker's ask, and the asker goes  *)
(*     by the latest word: once the node gave the value, or started again, *)
(*     it keeps the ask no more and says so, and an asker that lacks the   *)
(*     value still asks again.                                             *)
(*                                                                         *)
(* This stands on one premise: whoever has an ask for what is in a storage *)
(* kept is done some day (a shard's weights, a log). The asks for what is  *)
(* not made yet have no end: each step brings the next.                    *)
(***************************************************************************)
EXTENDS Integers, Take

CONSTANTS
    STORED,   \* the places for asks of what is in the node's storage
    AWAITED,  \* the places for asks of what is not made yet
    OTHERS,   \* the asks others have kept in the first, in all
    LOSSES,   \* at most LOSSES datagrams are lost
    RESTARTS  \* the node starts again at most so often: its memory is lost, its storage is not

VARIABLES
    made,     \* the value is made, and in the node's storage
    stored,   \* others' asks in the first places
    awaited,  \* others' asks in the second places
    place,    \* where the asker's ask is kept: "none", "stored", "awaited"
    heard,    \* the node heard the asker's ask (since it started): read by a broken variant alone
    ask,      \* an ask is on its way
    word,     \* the node's latest datagram, on its way: "none": nothing is; "kept", "not": it keeps the ask, or not
    gift,     \* the value is on its way
    kept,     \* the asker's: the node keeps its ask, by the latest word of it
    has,      \* the asker has the value
    others, losses, restarts

vars == <<made, stored, awaited, place, heard, ask, word, gift, kept, has, others, losses, restarts>>

Mine(p) == IF place = p THEN 1 ELSE 0
\* rule: the two kinds have places of their own
StoredFree == stored + Mine("stored") < STORED
AwaitedFree == awaited + Mine("awaited") < AWAITED
\* rule: what the node says of the asker's ask: whether it keeps it now
SaysKept == place # "none"
\* rule: the asker goes by the latest word
Believes(w) == w = "kept"
\* the premise: the asks for what is in a storage come to an end
OthersLeft == others < OTHERS

Init ==
    /\ made \in BOOLEAN
    /\ stored = 0 /\ awaited \in 0 .. AWAITED
    /\ place = "none" /\ heard = FALSE /\ ask = FALSE /\ word = "none" /\ gift = FALSE /\ kept = FALSE /\ has = FALSE
    /\ others = 0 /\ losses = 0 /\ restarts = 0

\* the asker asks, again and again, unless the node keeps its ask
Ask ==
    /\ ~kept /\ ~ask
    /\ ask' = TRUE
    /\ UNCHANGED <<made, stored, awaited, place, heard, word, gift, kept, has, others, losses, restarts>>

\* the ask comes to the node, which keeps it if a place of its kind is free
AskArrives ==
    /\ ask
    /\ ask' = FALSE
    /\ heard' = TRUE
    /\ place' = IF place # "none" THEN place
                ELSE IF made THEN (IF StoredFree THEN "stored" ELSE "none")
                ELSE (IF AwaitedFree THEN "awaited" ELSE "none")
    /\ UNCHANGED <<made, stored, awaited, word, gift, kept, has, others, losses, restarts>>

AskLost ==
    /\ ask /\ losses < LOSSES
    /\ ask' = FALSE
    /\ losses' = losses + 1
    /\ UNCHANGED <<made, stored, awaited, place, heard, word, gift, kept, has, others, restarts>>

\* the node's datagrams, an answer to an ask or any other: each says whether the ask is kept as the datagram is made,
\* and the later stands
Say ==
    /\ word' = IF SaysKept THEN "kept" ELSE "not"
    /\ word' # word
    /\ UNCHANGED <<made, stored, awaited, place, heard, ask, gift, kept, has, others, losses, restarts>>

WordArrives ==
    /\ word # "none"
    /\ kept' = Believes(word)
    /\ word' = "none"
    /\ UNCHANGED <<made, stored, awaited, place, heard, ask, gift, has, others, losses, restarts>>

WordLost ==
    /\ word # "none" /\ losses < LOSSES
    /\ word' = "none"
    /\ losses' = losses + 1
    /\ UNCHANGED <<made, stored, awaited, place, heard, ask, gift, kept, has, others, restarts>>

\* the value is made: an ask kept for it is given for, and so is one kept for what is in the storage, once it is read
Make ==
    /\ ~made
    /\ made' = TRUE
    /\ UNCHANGED <<stored, awaited, place, heard, ask, word, gift, kept, has, others, losses, restarts>>

Give ==
    /\ made /\ place # "none"
    /\ gift' = TRUE
    /\ place' = "none"
    /\ UNCHANGED <<made, stored, awaited, heard, ask, word, kept, has, others, losses, restarts>>

GiftArrives ==
    /\ gift
    /\ gift' = FALSE
    /\ has' = TRUE
    /\ UNCHANGED <<made, stored, awaited, place, heard, ask, word, kept, others, losses, restarts>>

GiftLost ==
    /\ gift /\ losses < LOSSES
    /\ gift' = FALSE
    /\ losses' = losses + 1
    /\ UNCHANGED <<made, stored, awaited, place, heard, ask, word, kept, has, others, restarts>>

\* others: an ask for what is in the storage is kept, and given for
OtherStored ==
    /\ StoredFree /\ OthersLeft
    /\ stored' = stored + 1
    /\ others' = IF others < OTHERS THEN others + 1 ELSE others
    /\ UNCHANGED <<made, awaited, place, heard, ask, word, gift, kept, has, losses, restarts>>

OtherGiven ==
    /\ stored > 0
    /\ stored' = stored - 1
    /\ UNCHANGED <<made, awaited, place, heard, ask, word, gift, kept, has, others, losses, restarts>>

\* ... and one for what is not made yet, for ever: what it waits for is made, and the next comes
OtherAwaits ==
    /\ AwaitedFree
    /\ awaited' = awaited + 1
    /\ UNCHANGED <<made, stored, place, heard, ask, word, gift, kept, has, others, losses, restarts>>

OtherMade ==
    /\ awaited > 0
    /\ awaited' = awaited - 1
    /\ UNCHANGED <<made, stored, place, heard, ask, word, gift, kept, has, others, losses, restarts>>

\* the node starts again: the asks it kept are lost, with what it had on its way
Restart ==
    /\ restarts < RESTARTS
    /\ stored' = 0 /\ awaited' = 0 /\ place' = "none" /\ heard' = FALSE
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<made, ask, word, gift, kept, has, others, losses>>

Next ==
    /\ ~has
    /\ \/ Ask \/ AskArrives \/ AskLost \/ Say \/ WordArrives \/ WordLost
       \/ Make \/ Give \/ GiftArrives \/ GiftLost
       \/ OtherStored \/ OtherGiven \/ OtherAwaits \/ OtherMade \/ Restart

\* (nothing says the value is ever made; what others wait for is)
Fairness ==
    /\ WF_vars(Ask) /\ WF_vars(AskArrives) /\ WF_vars(Say) /\ WF_vars(WordArrives)
    /\ WF_vars(Give) /\ WF_vars(GiftArrives) /\ WF_vars(OtherGiven) /\ WF_vars(OtherMade)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ made \in BOOLEAN /\ heard \in BOOLEAN /\ ask \in BOOLEAN /\ gift \in BOOLEAN /\ kept \in BOOLEAN
    /\ has \in BOOLEAN /\ word \in {"none", "kept", "not"} /\ place \in {"none", "stored", "awaited"}
    /\ others \in 0 .. OTHERS /\ losses \in 0 .. LOSSES /\ restarts \in 0 .. RESTARTS

\* the node keeps no more asks than it has places, of all who ask
Bounded == stored + awaited + (IF place = "none" THEN 0 ELSE 1) <= STORED + AWAITED

\* a value the node holds, or comes to make, is taken, whoever else asks
Taken == TakenOf(made, has)

=============================================================================
