----------------------------- MODULE StorageReads -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - what lies in a storage is provided once it is read: meanwhile the node  *)
(*   answers that it is reading it                                           *)
(* - what was read for another is kept past its last piece, long enough      *)
(*   for a lost piece to be asked for again, and goes to everyone whose      *)
(*   ask is kept                                                             *)
(* - what a node says that holds the value and what it says that is reading  *)
(*   it are two answers, told apart by the fetcher that decides whether to   *)
(*   stay                                                                    *)
(* In worlds of: one fetcher, a value of up to three pieces, one or two      *)
(* nodes that hold it; up to two datagrams lost, one read that fails, one    *)
(* node that withholds the value.                                            *)
(* Checked: eight worlds to the end, the largest of 12,612,696 distinct      *)
(* states; eight broken rules, each caught. All of it takes about 26         *)
(* minutes on eight CPUs, four at a time (../../expected.tsv).               *)
(*                                                                           *)
(* How a node provides a value that is in its storage, and how the fetcher   *)
(* goes by what it says meanwhile. Fetch checks whom the fetcher asks and    *)
(* when it switches, with the value in the providers' memory; this module    *)
(* checks what a read adds: it takes time, more than any number of asks and  *)
(* answers.                                                                  *)
(*                                                                           *)
(* - The value goes in pieces, each a datagram by itself, with no words, and *)
(*   a datagram may be lost: the words and not the piece after them, or the  *)
(*   piece and not the words. The fetcher asks again as often as it likes,   *)
(*   for the pieces it lacks alone, and a lost piece is sent again right     *)
(*   after the next words.                                                   *)
(*   - A node reads for others within a bound (here: one thing at a time).   *)
(*     With no room it reads nothing, and says how much is before the        *)
(*     value. The ask is kept meanwhile, and what is read goes to whoever    *)
(*     has an ask kept, whether it asked again since or not.                 *)
(*   - A node answers one of four: it does not hold the value; it holds it,  *)
(*     and so much is before it; it holds it, and what goes out next is      *)
(*     still being read; it is sending it.                                   *)
(* - An answer that says "being read" is not compared, nor is another        *)
(*   compared with it: a read comes to an end by itself, and until then the  *)
(*   uplink has nothing of it to send. Of the other answers, two that say    *)
(*   the value is held, between which the node provided no piece and said no *)
(*   less before the value, move the node to the end of the round. The       *)
(*   fetcher compares them when it is to ask again, not as it hears the      *)
(*   second: what the first was followed by may be lost, and is sent again   *)
(*   after the second, and has come by then. So one datagram lost moves no   *)
(*   node that provides; two may. A piece the node provided counts though    *)
(*   another's came first, and what a node said before the fetcher went      *)
(*   elsewhere is not compared.                                              *)
(* - What was read is kept, once its last piece is sent, until the fetcher's *)
(*   next ask would have come: a lost piece is asked for by then and is      *)
(*   provided from memory.                                                   *)
(*                                                                           *)
(* A read that fails makes the node say it does not hold the value. A node   *)
(* may withhold the value: it reads it and says it is sending it, and        *)
(* nothing gets through; to the fetcher that is one with a node that never   *)
(* sends. How long is nowhere here: that two answers compared are far enough *)
(* apart for the uplink to have sent something is Fetch's premise, taken as  *)
(* it is there.                                                              *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Numbers, Search, FetchGuarantee

CONSTANTS
    PieceCount,      \* the value's pieces
    WindowPieces,    \* the pieces a node sends on one ask, at most: the first of those the fetcher lacks
    MaxOthersAhead,  \* at most so many things others asked for wait for a node's room before the value
    MaxLosses,       \* at most MaxLosses datagrams are lost
    MaxWithholds,    \* at most MaxWithholds nodes come to withhold the value
    MaxFailedReads   \* at most MaxFailedReads reads fail
\* (and Search's: CandidateCount, the nodes that hold the value in their storages from the start, the fetcher not among
\* them; MaxSkips, of no use here: every node answers)

ASSUME /\ {PieceCount, WindowPieces} \subseteq Nat \ {0}
       /\ {MaxOthersAhead, MaxLosses, MaxWithholds, MaxFailedReads} \subseteq Nat

Nodes == 0 .. CandidateCount - 1
None == -1
Pieces == 1 .. PieceCount

VARIABLES
    holds,                   \* [x]: the value is in x's storage
    withholds,               \* [x]: nothing x sends of the value gets through, for good
    others_ahead,            \* [x]: the things others asked for that x reads before the value
    read_room,               \* [x]: what x's room for reading for others has in it: "empty"; "other-reading",
                             \* "other-ready": another's thing, being read or read and going out; "reading", "ready":
                             \* the value
    is_ask_kept,             \* [x]: x keeps the fetcher's ask until the value is read
    queued_pieces,           \* [x]: the pieces queued on x's uplink for the fetcher
    asks,                    \* the nodes an ask is on its way to
    answers,                 \* [x]: x's answer on its way (of two, the later stands)
    asked_since_last_piece,  \* [x]: the fetcher asked x since x last sent the last of the pieces it was asked for
    last_asked,              \* the node the value was asked of last
    last_heard,              \* [x]: what the fetcher heard x say last: "none", "holds", "not-held"
    compared_ahead,          \* [x]: how much was before the value in the answer x's next one is compared with (None: no
                             \* answer)
    newer_ahead,             \* [x]: ... and in the one after it, heard and not compared yet (None: there is none)
    provided_since_compared,  \* [x]: 0: x provided no piece since the answer compared with (compared_ahead); 1: it did;
                             \* 2: since the newer one too
    losses_at_compared,      \* a ghost, [x]: how many datagrams were lost by the time x gave the answer compared with
                             \* (where two may be)
    losses_at_newer,         \* a ghost, [x]: ... and the newer one
    is_stalled,              \* [x]: x provided nothing between two answers compared: the fetcher moved it to the end of
                             \* the round
    received_pieces,         \* the pieces the fetcher has
    needless_switch,         \* a ghost: the fetcher once moved to the end of the round a node that would provide it the
                             \* value
    losses, withheld, failed_reads

world == <<holds, withholds>>
provider == <<others_ahead, read_room, is_ask_kept, queued_pieces>>
notes ==
    <<last_heard, compared_ahead, newer_ahead, provided_since_compared, losses_at_compared, losses_at_newer,
      is_stalled>>
asking == <<asks, answers, asked_since_last_piece, last_asked>>
outcome == <<received_pieces, needless_switch>>
counts == <<losses, withheld, failed_reads>>
vars == <<world, provider, asking, notes, outcome, counts>>

HasValue == received_pieces = Pieces
MissingPieces == Pieces \ received_pieces
\* what a node sends on an ask
Window == {p \in MissingPieces : Cardinality({q \in MissingPieces : q < p}) < WindowPieces}
NoAnswer == [says |-> "none", ahead |-> 0, is_reading |-> FALSE, uplink_busy |-> FALSE, losses_so_far |-> 0]
CanProvide(x) == holds[x] /\ ~withholds[x]

\* what is before the value at x: what waits, and another's thing in the room
AheadOfValue(x) == others_ahead[x] + (IF read_room[x] \in {"other-reading", "other-ready"} THEN 1 ELSE 0)
\* rule: x says "being read" while what goes out next is not read yet, the value or what is before it
SaysReading(x) == read_room[x] \in {"empty", "other-reading", "reading"}
\* rule: two answers are compared when the fetcher is to ask again, not as it hears the second
ComparesAtNextAsk == TRUE
\* the premise that goes with it (as Fetch's of its two answers): the next ask is late enough for what x sends right
\* after its words to have come, or it is lost
NextAskIsLateEnough(x) == queued_pieces[x] = {}
\* the fetcher, about to ask, is to compare what it heard of x last
ComparisonDue(x) == newer_ahead[x] # None /\ NextAskIsLateEnough(x)
\* the datagrams lost so far, for the ghost (where at most one is, none needs telling apart)
LossesSoFar == IF MaxLosses < 2 THEN 0 ELSE losses
\* with nothing provided since the answer it is compared with, and no less than n before the value, x is moved to the
\* end of the round
NoProgress(x, n) == provided_since_compared[x] = 0 /\ n >= compared_ahead[x]
\* a move is needless when x would provide the value, and no two datagrams were lost since the answer compared with:
\* with two, x may look like a node that withholds it
IsNeedlessSwitch(x, n) == NoProgress(x, n) /\ CanProvide(x) /\ LossesSoFar - losses_at_compared[x] < 2
\* rule: what a node provided is any piece of the value, one that came of another node first too
CountsAsProvided(p) == TRUE
\* rule: what is read is sent to the fetcher if its ask is kept, whether it asked again since or not
SendsWhatItRead(x) == TRUE
\* the fetcher's providers, as Fetch has them: a node that said it holds the value and is not stalled. It stays with the
\* one asked last while that is one
ProvidersUnless(switched_from) == {x \in Nodes : last_heard[x] = "holds" /\ ~switched_from[x]}
StaysWith(x) ==
    LET providers == ProvidersUnless(is_stalled) IN x \in providers /\ (last_asked \in providers => x = last_asked)
\* rule: what is read is kept, all its pieces sent, until the fetcher's next ask would have come: the fetcher asks a
\* node it stays with again in that time (that ask may be lost)
NoLongerNeeded(x) == x \notin asks /\ answers[x].says = "none" /\ (asked_since_last_piece[x] \/ ~StaysWith(x))
\* rule: two answers compared are of one stay: coming to another node than the one asked last, the fetcher compares
\* nothing with what that node said before (it may have dropped the value since, and have others before it)
StartsNewStay(x) == last_asked # x

Init ==
    /\ holds = [x \in Nodes |-> TRUE]
    /\ withholds = [x \in Nodes |-> FALSE]
    /\ others_ahead \in [Nodes -> 0 .. MaxOthersAhead]
    /\ read_room = [x \in Nodes |-> "empty"]
    /\ is_ask_kept = [x \in Nodes |-> FALSE]
    /\ queued_pieces = [x \in Nodes |-> {}]
    /\ asks = {}
    /\ answers = [x \in Nodes |-> NoAnswer]
    /\ asked_since_last_piece = [x \in Nodes |-> FALSE]
    /\ last_asked = None
    /\ last_heard = [x \in Nodes |-> "none"]
    /\ compared_ahead = [x \in Nodes |-> None] /\ newer_ahead = [x \in Nodes |-> None]
    /\ provided_since_compared = [x \in Nodes |-> 0]
    /\ losses_at_compared = [x \in Nodes |-> 0] /\ losses_at_newer = [x \in Nodes |-> 0]
    /\ is_stalled = [x \in Nodes |-> FALSE]
    /\ received_pieces = {}
    /\ needless_switch = FALSE
    /\ losses = 0 /\ withheld = 0 /\ failed_reads = 0

\* the fetcher asks x, as Fetch has it: one it stays with; with none, the next in turn. It is now that it compares what
\* it heard last with the answer before, and switches: the next is asked at once, whatever comes late of the one it
\* leaves. (An answer compared is the one the next is compared with, and what came since it counts for that)
Ask(x) ==
    LET switched_from == [y \in Nodes |-> IF ComparisonDue(y) THEN NoProgress(y, newer_ahead[y]) ELSE is_stalled[y]]
        providers == ProvidersUnless(switched_from)
    IN /\ IF providers # {}
          THEN x \in providers /\ (last_asked \in providers => x = last_asked)
          ELSE IsNextInRound(Nodes, last_asked, x, [y \in Nodes |-> FALSE], [y \in Nodes |-> 0])
       /\ is_stalled' = switched_from
       /\ needless_switch' =
            (needless_switch \/ \E y \in Nodes : ComparisonDue(y) /\ IsNeedlessSwitch(y, newer_ahead[y]))
       /\ compared_ahead' = [y \in Nodes |-> IF y = x /\ StartsNewStay(x) THEN None
                                             ELSE IF ComparisonDue(y) THEN newer_ahead[y] ELSE compared_ahead[y]]
       /\ losses_at_compared' = [y \in Nodes |-> IF y = x /\ StartsNewStay(x) THEN 0
                                                 ELSE IF ComparisonDue(y) THEN losses_at_newer[y]
                                                      ELSE losses_at_compared[y]]
       /\ newer_ahead' = [y \in Nodes |-> IF ComparisonDue(y) \/ (y = x /\ StartsNewStay(x)) THEN None
                                          ELSE newer_ahead[y]]
       /\ losses_at_newer' = [y \in Nodes |-> IF ComparisonDue(y) \/ (y = x /\ StartsNewStay(x)) THEN 0
                                              ELSE losses_at_newer[y]]
       /\ provided_since_compared' = [y \in Nodes |-> IF y = x /\ StartsNewStay(x) THEN 0
                                                  ELSE IF ComparisonDue(y)
                                                  THEN IF provided_since_compared[y] = 2 THEN 1 ELSE 0
                                                  ELSE provided_since_compared[y]]
    /\ last_asked' = x
    /\ asks' = asks \cup {x}
    /\ asked_since_last_piece' = [asked_since_last_piece EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, provider, answers, last_heard, received_pieces, counts>>

\* the ask comes to x, for the pieces the fetcher lacks. What was read is in x's memory: x answers, and sends the pieces
\* right after. Else the ask is kept till the value is read
AskArrives(x) ==
    /\ x \in asks
    /\ asks' = asks \ {x}
    /\ IF ~holds[x]
       THEN /\ answers' = [answers EXCEPT ![x] = [NoAnswer EXCEPT !.says = "not-held"]]
            /\ UNCHANGED <<is_ask_kept, queued_pieces, asked_since_last_piece>>
       ELSE IF read_room[x] = "ready"
       THEN LET given == IF withholds[x] THEN {} ELSE Window
            IN /\ answers' = [answers EXCEPT ![x] = [says |-> "holds", ahead |-> 0, is_reading |-> SaysReading(x),
                                                     uplink_busy |-> queued_pieces[x] # {},
                                                     losses_so_far |-> LossesSoFar]]
               /\ queued_pieces' = [queued_pieces EXCEPT ![x] = given]
               /\ asked_since_last_piece' = [asked_since_last_piece EXCEPT ![x] =
                                                IF given = {} THEN FALSE ELSE asked_since_last_piece[x]]
               /\ UNCHANGED is_ask_kept
       ELSE /\ answers' = [answers EXCEPT ![x] =
                              [says |-> "holds", ahead |-> AheadOfValue(x), is_reading |-> SaysReading(x),
                               uplink_busy |-> read_room[x] = "other-ready", losses_so_far |-> LossesSoFar]]
            /\ is_ask_kept' = [is_ask_kept EXCEPT ![x] = TRUE]
            /\ UNCHANGED <<queued_pieces, asked_since_last_piece>>
    /\ UNCHANGED <<world, others_ahead, read_room, last_asked, notes, outcome, counts>>

AskLost(x) ==
    /\ x \in asks /\ losses < MaxLosses
    /\ asks' = asks \ {x}
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, provider, answers, asked_since_last_piece, last_asked, notes, outcome, withheld,
                   failed_reads>>

\* x's answer comes to the fetcher. (too_soon: when x gave this answer the uplink still had something of what was before
\* the value to send, or pieces it was asked for before, and since the answer it would be compared with it sent none:
\* Fetch's premise says that the fetcher does not compare the two yet. uplink_busy tells it, which is no word of the
\* answer's)
AnswerArrives(x) ==
    LET answer == answers[x]
        too_soon == compared_ahead[x] # None /\ provided_since_compared[x] = 0 /\ answer.uplink_busy
        /\ answer.ahead = compared_ahead[x]
    IN /\ answer.says # "none"
       /\ last_heard' = [last_heard EXCEPT ![x] = answer.says]
       /\ IF answer.says = "not-held"
          THEN /\ is_stalled' = [is_stalled EXCEPT ![x] = FALSE]
               /\ compared_ahead' = [compared_ahead EXCEPT ![x] = None]
               /\ losses_at_compared' = [losses_at_compared EXCEPT ![x] = 0]
               /\ newer_ahead' = [newer_ahead EXCEPT ![x] = None]
               /\ losses_at_newer' = [losses_at_newer EXCEPT ![x] = 0]
               /\ provided_since_compared' = [provided_since_compared EXCEPT ![x] = 0]
               /\ UNCHANGED needless_switch
          ELSE IF answer.is_reading \/ too_soon
          THEN UNCHANGED <<is_stalled, compared_ahead, newer_ahead, provided_since_compared, losses_at_compared,
                           losses_at_newer, needless_switch>>
          ELSE IF compared_ahead[x] = None
          THEN /\ is_stalled' = [is_stalled EXCEPT ![x] = FALSE]
               /\ compared_ahead' = [compared_ahead EXCEPT ![x] = answer.ahead]
               /\ losses_at_compared' = [losses_at_compared EXCEPT ![x] = answer.losses_so_far]
               /\ UNCHANGED <<newer_ahead, provided_since_compared, losses_at_newer, needless_switch>>
          ELSE IF ComparesAtNextAsk
          THEN /\ newer_ahead' = [newer_ahead EXCEPT ![x] = answer.ahead]
               /\ losses_at_newer' = [losses_at_newer EXCEPT ![x] = answer.losses_so_far]
               /\ provided_since_compared' = [provided_since_compared EXCEPT ![x] = IF @ = 2 THEN 1 ELSE @]
               /\ UNCHANGED <<is_stalled, compared_ahead, losses_at_compared, needless_switch>>
          ELSE /\ is_stalled' = [is_stalled EXCEPT ![x] = NoProgress(x, answer.ahead)]
               /\ compared_ahead' = [compared_ahead EXCEPT ![x] = answer.ahead]
               /\ losses_at_compared' = [losses_at_compared EXCEPT ![x] = answer.losses_so_far]
               /\ provided_since_compared' = [provided_since_compared EXCEPT ![x] = 0]
               /\ needless_switch' = (needless_switch \/ IsNeedlessSwitch(x, answer.ahead))
               /\ UNCHANGED <<newer_ahead, losses_at_newer>>
       /\ answers' = [answers EXCEPT ![x] = NoAnswer]
       /\ UNCHANGED <<world, provider, asks, asked_since_last_piece, last_asked, received_pieces, counts>>

AnswerLost(x) ==
    /\ answers[x].says # "none" /\ losses < MaxLosses
    /\ answers' = [answers EXCEPT ![x] = NoAnswer]
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, provider, asks, asked_since_last_piece, last_asked, notes, outcome, withheld, failed_reads>>

\* x's storage, a thing at a time: what is before the value first, then the value if the fetcher's ask is kept
BeginRead(x) ==
    /\ read_room[x] = "empty" /\ (others_ahead[x] > 0 \/ is_ask_kept[x])
    /\ read_room' = [read_room EXCEPT ![x] = IF others_ahead[x] > 0 THEN "other-reading" ELSE "reading"]
    /\ others_ahead' = [others_ahead EXCEPT ![x] = IF @ > 0 THEN @ - 1 ELSE 0]
    /\ UNCHANGED <<world, is_ask_kept, queued_pieces, asking, notes, outcome, counts>>

\* the read ends, after any time
EndRead(x) ==
    \/ /\ read_room[x] = "other-reading"
       /\ read_room' = [read_room EXCEPT ![x] = "other-ready"]
       /\ UNCHANGED <<world, others_ahead, is_ask_kept, queued_pieces, asking, notes, outcome, counts>>
    \/ /\ read_room[x] = "reading"
       /\ is_ask_kept' = [is_ask_kept EXCEPT ![x] = FALSE]
       /\ read_room' = [read_room EXCEPT ![x] = IF SendsWhatItRead(x) THEN "ready" ELSE "empty"]
       /\ queued_pieces' = [queued_pieces EXCEPT ![x] = IF SendsWhatItRead(x) /\ ~withholds[x] THEN Window ELSE {}]
       /\ asked_since_last_piece' = [asked_since_last_piece EXCEPT ![x] = FALSE]
       /\ UNCHANGED <<world, others_ahead, asks, answers, last_asked, notes, outcome, counts>>

\* ... or fails: the value is not in x's storage any more
ReadFails(x) ==
    /\ read_room[x] = "reading" /\ failed_reads < MaxFailedReads
    /\ holds' = [holds EXCEPT ![x] = FALSE]
    /\ read_room' = [read_room EXCEPT ![x] = "empty"]
    /\ is_ask_kept' = [is_ask_kept EXCEPT ![x] = FALSE]
    /\ failed_reads' = failed_reads + 1
    /\ UNCHANGED <<withholds, others_ahead, queued_pieces, asking, notes, outcome, losses, withheld>>

\* another's thing has gone out: the room is empty again
OtherSent(x) ==
    /\ read_room[x] = "other-ready"
    /\ read_room' = [read_room EXCEPT ![x] = "empty"]
    /\ UNCHANGED <<world, others_ahead, is_ask_kept, queued_pieces, asking, notes, outcome, counts>>

\* a piece goes out, and comes to the fetcher or is lost
SendPiece(x) ==
    /\ queued_pieces[x] # {}
    /\ LET p == MinOf(queued_pieces[x])
       IN /\ queued_pieces' = [queued_pieces EXCEPT ![x] = @ \ {p}]
          /\ asked_since_last_piece' = [asked_since_last_piece EXCEPT ![x] =
                                           IF queued_pieces[x] = {p} THEN FALSE ELSE asked_since_last_piece[x]]
          /\ \/ /\ received_pieces' = received_pieces \cup {p}
                /\ provided_since_compared' = [provided_since_compared EXCEPT ![x] =
                                              IF compared_ahead[x] = None \/ ~CountsAsProvided(p) THEN @
                                               ELSE IF newer_ahead[x] = None THEN 1 ELSE 2]
                /\ UNCHANGED losses
             \/ /\ losses < MaxLosses
                /\ losses' = losses + 1
                /\ UNCHANGED <<received_pieces, provided_since_compared>>
    /\ UNCHANGED <<world, others_ahead, read_room, is_ask_kept, asks, answers, last_asked, last_heard, compared_ahead,
                   newer_ahead, losses_at_compared, losses_at_newer, is_stalled, needless_switch, withheld,
                   failed_reads>>

\* what was read of the value is dropped
DropRead(x) ==
    /\ read_room[x] = "ready" /\ queued_pieces[x] = {} /\ NoLongerNeeded(x)
    /\ read_room' = [read_room EXCEPT ![x] = "empty"]
    /\ UNCHANGED <<world, others_ahead, is_ask_kept, queued_pieces, asking, notes, outcome, counts>>

\* another asks x for something in its storage: before the value, unless the fetcher's ask is kept already. (For ever:
\* others go on asking)
OtherAsks(x) ==
    /\ ~is_ask_kept[x] /\ others_ahead[x] < MaxOthersAhead
    /\ others_ahead' = [others_ahead EXCEPT ![x] = @ + 1]
    /\ UNCHANGED <<world, read_room, is_ask_kept, queued_pieces, asking, notes, outcome, counts>>

\* x comes to withhold the value for good
Withhold(x) ==
    /\ withheld < MaxWithholds /\ holds[x] /\ ~withholds[x]
    /\ withholds' = [withholds EXCEPT ![x] = TRUE]
    /\ queued_pieces' = [queued_pieces EXCEPT ![x] = {}]
    /\ withheld' = withheld + 1
    /\ UNCHANGED <<holds, others_ahead, read_room, is_ask_kept, asking, notes, outcome, losses, failed_reads>>

\* what x does by itself, one thing after another
ProviderActs(x) == BeginRead(x) \/ EndRead(x) \/ OtherSent(x) \/ SendPiece(x) \/ DropRead(x)

\* (until the fetcher has the value: what happens after is nothing of this module's)
Next ==
    /\ ~HasValue
    /\ \E x \in Nodes :
          \/ Ask(x) \/ AskArrives(x) \/ AskLost(x) \/ AnswerArrives(x) \/ AnswerLost(x)
          \/ ProviderActs(x) \/ ReadFails(x) \/ OtherAsks(x) \/ Withhold(x)

Fairness ==
    /\ WF_vars(\E x \in Nodes : Ask(x))
    /\ \A x \in Nodes : WF_vars(AskArrives(x)) /\ WF_vars(AnswerArrives(x)) /\ WF_vars(ProviderActs(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ holds \in [Nodes -> BOOLEAN] /\ withholds \in [Nodes -> BOOLEAN]
    /\ others_ahead \in [Nodes -> 0 .. MaxOthersAhead] /\ is_ask_kept \in [Nodes -> BOOLEAN]
    /\ read_room \in [Nodes -> {"empty", "other-reading", "other-ready", "reading", "ready"}]
    /\ queued_pieces \in [Nodes -> SUBSET Pieces] /\ \A x \in Nodes : queued_pieces[x] # {} => read_room[x] = "ready"
    /\ asks \subseteq Nodes /\ asked_since_last_piece \in [Nodes -> BOOLEAN] /\ last_asked \in Nodes \cup {None}
    /\ answers \in [Nodes -> [says : {"none", "holds", "not-held"}, ahead : 0 .. MaxOthersAhead + 1,
                               is_reading : BOOLEAN, uplink_busy : BOOLEAN, losses_so_far : 0 .. MaxLosses]]
    /\ last_heard \in [Nodes -> {"none", "holds", "not-held"}]
    /\ compared_ahead \in [Nodes -> None .. MaxOthersAhead + 1]
    /\ newer_ahead \in [Nodes -> None .. MaxOthersAhead + 1]
    /\ \A x \in Nodes : newer_ahead[x] # None => compared_ahead[x] # None
    /\ provided_since_compared \in [Nodes -> 0 .. 2]
    /\ \A x \in Nodes : provided_since_compared[x] = 2 => newer_ahead[x] # None
    /\ losses_at_compared \in [Nodes -> 0 .. MaxLosses] /\ losses_at_newer \in [Nodes -> 0 .. MaxLosses]
    /\ is_stalled \in [Nodes -> BOOLEAN]
    /\ received_pieces \subseteq Pieces /\ needless_switch \in BOOLEAN
    /\ losses \in 0 .. MaxLosses /\ withheld \in 0 .. MaxWithholds /\ failed_reads \in 0 .. MaxFailedReads

\* a value a node goes on holding in its storage, and provides, is taken, however long the reads
Fetched == FetchedWhenHeld(\E x \in Nodes : CanProvide(x), HasValue)

\* the fetcher moves no node that would provide it the value to the end of the round, but where two datagrams were lost
\* since the first of the two answers it compares
NoNeedlessSwitch == ~needless_switch

=============================================================================
