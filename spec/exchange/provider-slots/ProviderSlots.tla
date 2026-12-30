---------------------------- MODULE ProviderSlots -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - a node asked for something in the background has one of the fetcher's   *)
(*   slots until the ask expires, which time alone tells: so long after the  *)
(*   node was last asked. So a slot always comes free, and one that is free  *)
(*   has nothing on its way                                                  *)
(* In worlds of: one fetcher, a value of two or three pieces, two or three   *)
(* nodes that hold it, one or two slots; up to two datagrams lost, one       *)
(* restart, two moves with no reason; time in ticks, a datagram on its way   *)
(* for one or two.                                                           *)
(* Checked: nine worlds to the end, the largest of 1,746,067 distinct        *)
(* states, and a tenth, with every fault, for its first 8,500,669; 15 broken *)
(* rules and two broken premises, each caught (../../expected.tsv).          *)
(*                                                                           *)
(* How many nodes have pieces on their way to one fetcher at once. A value   *)
(* fetched in the background comes from a node window by window; the fetcher *)
(* asks at most SlotCount nodes at a time, a slot each. A node it switched   *)
(* from (it asks another, or has the value) may still be sending what it was *)
(* asked for: it keeps its slot until the ask expires. This module checks    *)
(* when that may be: too early, and more than SlotCount nodes send at once;  *)
(* never, and the slots leak and the value is not taken.                     *)
(*                                                                           *)
(* An ask expires SlotExpiry after the fetcher last asked the node:          *)
(* StallTimeout (as long as a node keeps an ask that is not repeated) and    *)
(* two one-way delays. Nothing else ends it: not what the node says, nor     *)
(* that every piece asked of it has come from it. The other side of the      *)
(* rule: a node that has not been asked again for StallTimeout sends nothing *)
(* more of what it has queued.                                               *)
(*                                                                           *)
(* Time is in ticks, all clocks together, as in NodeLiveness. A datagram     *)
(* takes at most MaxTransit ticks: no tick goes by while one is due.         *)
(* OneWayDelayTicks is the one-way delay the rules reckon with; the premise  *)
(* is MaxTransit <= OneWayDelayTicks.                                        *)
(*                                                                           *)
(* The fetcher. It lacks one value of PieceCount pieces and asks for the     *)
(* first WindowPieces it lacks: WindowPieces is the window. It asks one node *)
(* at a time, again and again, and switches from it when nothing came of it  *)
(* for StallTimeout (SwitchFromSilentNode), or at any time at all, at most   *)
(* MaxSwitches times (SwitchForNoReason, which stands for the rules that     *)
(* compare two answers: Fetch, ManyFetchers). It then asks the next in turn; *)
(* one with no slot only if a slot is free. Until one is the round stops     *)
(* before that node, and those that have a slot are asked past it, each once.*)
(*                                                                           *)
(* A node. The pieces asked for queue in the order they were asked for; one  *)
(* asked for again keeps its place, and one it sent less than a round trip   *)
(* ago is not queued again. One leaves a tick, unless the node sends         *)
(* something of others' first, at most MaxOthersFirst times. A node of       *)
(* MuteNodes holds the value and nothing it is asked comes to it. A node may *)
(* be killed, and restarts no sooner than MinDownTicks ticks later: what it  *)
(* had queued and what it knew it sent are gone, its storage is not. A node  *)
(* may come to hold the value or lose it (ChangeHolding).                    *)
(*****************************************************************************)
EXTENDS Integers, Sequences, FiniteSets, Numbers, FetchGuarantee

CONSTANTS
    N,                  \* nodes 0 .. N - 1
    HolderNodes,        \* those that hold the value at first
    MuteNodes,          \* those that hold it and to which no ask comes
    PieceCount,         \* the pieces of the value
    WindowPieces,       \* a window: as many pieces are asked for at once
    SlotCount,          \* slots
    MaxTransit,         \* a datagram takes at most MaxTransit ticks
    OneWayDelayTicks,   \* ... as the rules reckon with
    StallTimeout,       \* a node not asked again for so long drops what it queued; the fetcher switches from one that
                        \* provided nothing so long
    MaxOthersFirst,     \* a node sends others' things first at most so many times
    MaxSwitches,        \* at most so many times the fetcher switches from a node for no reason seen here
    MaxLosses,          \* datagrams lost
    MaxHoldingChanges,  \* times a node comes to hold the value or loses it
    MaxRestarts,        \* times a node is killed
    MinDownTicks,       \* ticks a node that was killed is down at the least
    MayReorder          \* TRUE: of two datagrams of one node the later may come first

ASSUME /\ {N, PieceCount, WindowPieces, SlotCount, MaxTransit, OneWayDelayTicks} \subseteq Nat \ {0}
       /\ StallTimeout \in Nat /\ StallTimeout >= 2
       /\ HolderNodes \subseteq 0 .. N - 1 /\ MuteNodes \subseteq HolderNodes
       /\ {MaxOthersFirst, MaxSwitches, MaxLosses, MaxHoldingChanges, MaxRestarts, MinDownTicks} \subseteq Nat
       /\ MayReorder \in BOOLEAN

VARIABLES
    \* the nodes
    holds,                 \* [x]: x holds the value
    down_ticks,            \* [x]: 0, or 1 + the ticks since x was killed
    others_first_left,     \* [x]: how many more times x sends others' things first
    queued_pieces,         \* [x]: the pieces queued for the fetcher, the next first
    ticks_since_ask_came,  \* [x]: ticks since the fetcher's last ask came, while something is queued
    ticks_since_sent,      \* [x][p]: ticks since x sent piece p, as x remembers it
    \* on their way
    ask_in_flight,         \* [x]: the pieces the ask on its way to x is for ({}: none is)
    ask_transit,           \* [x]: ticks it has been on its way
    answer_in_flight,      \* [x]: ticks x's answer that it does not hold the value has been on its way
    pieces_in_flight,      \* [x][p]: ticks piece p of x has been on its way
    \* the fetcher
    received_pieces,       \* the pieces that came
    asked_node,            \* the node it asks now
    last_asked,            \* the one it asked last in turn: the round goes on from it
    asked_past_stop,       \* those it asked while the round stopped before one with no slot
    ticks_since_asked,     \* [x]: ticks since it last asked x; None: x has no slot
    silent_ticks,          \* [x]: ticks with nothing from x
    owed_pieces,           \* [x]: the pieces asked of x that have not come from x since
    unheard_restart,       \* [x]: x restarted and the fetcher has not heard so (RestartFreesSlot alone)
    \* records
    owed_at_switch,        \* [x]: of a node switched from, how many pieces it was asked for and had not provided then
    provided_more_than_owed,  \* a node switched from provided more than that
    switches, losses, holding_changes, restarts

node_state == <<holds, down_ticks, others_first_left, queued_pieces, ticks_since_ask_came, ticks_since_sent>>
in_flight == <<ask_in_flight, ask_transit, answer_in_flight, pieces_in_flight>>
round_place == <<last_asked, asked_past_stop>>
fetcher == <<received_pieces, asked_node, round_place, ticks_since_asked, silent_ticks, owed_pieces>>
records == <<owed_at_switch, provided_more_than_owed>>
counts == <<switches, losses, holding_changes, restarts>>
vars == <<node_state, in_flight, fetcher, unheard_restart, records, counts>>

None == -1
Nodes == 0 .. N - 1
Pieces == 1 .. PieceCount
Range(s) == {s[i] : i \in 1 .. Len(s)}
NoAges == [p \in Pieces |-> None]

SlotExpiry == StallTimeout + 2 * OneWayDelayTicks
SentMemory == 2 * OneWayDelayTicks

\* the pieces the fetcher asks for now: the first WindowPieces it lacks
PiecesInWindow ==
    {p \in Pieces \ received_pieces : Cardinality({r \in Pieces \ received_pieces : r < p}) < WindowPieces}
HasSlot(x) == ticks_since_asked[x] # None
\* a node with a slot that is not asked now: the fetcher switched from it, or has the value
HasSlotUnasked(x) == HasSlot(x) /\ asked_node # x
PiecesInFlight(x) == {p \in Pieces : pieces_in_flight[x][p] # None}
PiecesOnWay(x) == Range(queued_pieces[x]) \cup PiecesInFlight(x)

-----------------------------------------------------------------------------
(* The rules. The broken variants put others in their place                  *)

\* the slots are all taken: no node without one is asked
SlotsFull == Cardinality({x \in Nodes : HasSlot(x)}) >= SlotCount
\* x was last asked so long ago that nothing of it can be on its way
AskExpired(x) == ticks_since_asked[x] >= SlotExpiry
\* that piece p came from x frees x's slot: no, not even if with it every piece asked of x came from x (a node that
\* was killed and was back within a round trip does not know what it sent, and sends it again on the last ask)
PieceFreesSlot(x, p) == FALSE
\* with no slot free, the round stops before a node that has none
IsNextInRound(x) == x = (last_asked + 1) % N
StopsInRound == \E y \in Nodes : IsNextInRound(y) /\ ~HasSlot(y) /\ SlotsFull
\* ... and while it does, one that has a slot is asked past it once
MayBeAskedPastStop(x) == HasSlot(x) /\ x \notin asked_past_stop
\* x's answer that it does not hold the value frees its slot: no (a piece it sent before may come after it)
AnswerFreesSlot == FALSE
\* that x restarted frees its slot: no (the last ask may come to it after it did)
RestartFreesSlot == FALSE
\* a node drops what it queued, k ticks after it was last asked
DropsQueueAfter(k) == k >= StallTimeout
\* a node does not queue a piece again that it sent less than a round trip ago
SentLately(x, p) == ticks_since_sent[x][p] # None
\* whose silence is counted, and what it is as the fetcher switches
SilentTicksAreCounted(x) == asked_node = x
SilentTicksAfterSwitch(k) == 0
MaxSilentTicks == StallTimeout

-----------------------------------------------------------------------------
Init ==
    /\ holds = [x \in Nodes |-> x \in HolderNodes]
    /\ down_ticks = [x \in Nodes |-> 0]
    /\ others_first_left = [x \in Nodes |-> MaxOthersFirst]
    /\ queued_pieces = [x \in Nodes |-> <<>>] /\ ticks_since_ask_came = [x \in Nodes |-> None]
    /\ ticks_since_sent = [x \in Nodes |-> NoAges]
    /\ ask_in_flight = [x \in Nodes |-> {}] /\ ask_transit = [x \in Nodes |-> 0]
    /\ answer_in_flight = [x \in Nodes |-> None] /\ pieces_in_flight = [x \in Nodes |-> NoAges]
    /\ received_pieces = {} /\ asked_node = None /\ last_asked = N - 1 /\ asked_past_stop = {}
    /\ ticks_since_asked = [x \in Nodes |-> None] /\ silent_ticks = [x \in Nodes |-> 0]
    /\ owed_pieces = [x \in Nodes |-> {}]
    /\ unheard_restart = [x \in Nodes |-> FALSE]
    /\ owed_at_switch = [x \in Nodes |-> 0] /\ provided_more_than_owed = FALSE
    /\ switches = 0 /\ losses = 0 /\ holding_changes = 0 /\ restarts = 0

-----------------------------------------------------------------------------
(* The fetcher                                                               *)

\* x is asked for what is wanted now: again, a tick after the last time at the soonest; or the next in turn, with a slot
\* of its own already or a free one. Not before the ask before it and its answer are off the way (the fetcher asks again
\* no sooner than after a round trip)
Ask(x) ==
    /\ received_pieces # Pieces /\ ask_in_flight[x] = {} /\ answer_in_flight[x] = None
    /\ \/ asked_node = x /\ ticks_since_asked[x] >= 1
            /\ UNCHANGED round_place
       \/ asked_node = None /\ IsNextInRound(x) /\ (HasSlot(x) \/ ~SlotsFull)
            /\ last_asked' = x /\ asked_past_stop' = {}
       \/ asked_node = None /\ StopsInRound /\ MayBeAskedPastStop(x)
            /\ asked_past_stop' = asked_past_stop \cup {x} /\ UNCHANGED last_asked
    /\ asked_node' = x
    /\ ticks_since_asked' = [ticks_since_asked EXCEPT ![x] = 0]
    /\ silent_ticks' = [silent_ticks EXCEPT ![x] = IF asked_node = x THEN @ ELSE 0]
    /\ owed_pieces' = [owed_pieces EXCEPT ![x] = @ \cup PiecesInWindow]
    /\ owed_at_switch' = [owed_at_switch EXCEPT ![x] = 0]
    /\ IF x \in MuteNodes THEN UNCHANGED <<ask_in_flight, ask_transit>>
       ELSE ask_in_flight' = [ask_in_flight EXCEPT ![x] = PiecesInWindow]
            /\ ask_transit' = [ask_transit EXCEPT ![x] = 0]
    /\ UNCHANGED <<node_state, answer_in_flight, pieces_in_flight, received_pieces, unheard_restart,
                   provided_more_than_owed, counts>>

\* the fetcher switches from x
SwitchFrom(x) ==
    /\ asked_node' = None
    /\ silent_ticks' = [silent_ticks EXCEPT ![x] = SilentTicksAfterSwitch(@)]
    /\ owed_at_switch' = [owed_at_switch EXCEPT ![x] = Cardinality(owed_pieces[x])]
    /\ UNCHANGED <<node_state, in_flight, received_pieces, round_place, ticks_since_asked, owed_pieces,
                   unheard_restart, provided_more_than_owed, losses, holding_changes, restarts>>
SwitchFromSilentNode(x) == asked_node = x /\ silent_ticks[x] >= StallTimeout /\ SwitchFrom(x) /\ UNCHANGED switches
SwitchForNoReason(x) == asked_node = x /\ switches < MaxSwitches /\ SwitchFrom(x) /\ switches' = switches + 1

\* the ask of x expires: its slot is free
ExpireSlot(x) ==
    /\ HasSlotUnasked(x) /\ AskExpired(x)
    /\ ticks_since_asked' = [ticks_since_asked EXCEPT ![x] = None] /\ silent_ticks' = [silent_ticks EXCEPT ![x] = 0]
    /\ owed_pieces' = [owed_pieces EXCEPT ![x] = {}]
    /\ UNCHANGED <<node_state, in_flight, received_pieces, asked_node, round_place, unheard_restart, records, counts>>

-----------------------------------------------------------------------------
(* What is on its way comes, or is lost                                      *)

RECURSIVE InOrder(_)
InOrder(X) == IF X = {} THEN <<>> ELSE LET p == CHOOSE p \in X : \A r \in X : p <= r IN <<p>> \o InOrder(X \ {p})

AskArrives(x) ==
    /\ ask_in_flight[x] # {}
    /\ ask_in_flight' = [ask_in_flight EXCEPT ![x] = {}] /\ ask_transit' = [ask_transit EXCEPT ![x] = 0]
    /\ IF down_ticks[x] > 0 THEN UNCHANGED <<answer_in_flight, queued_pieces, ticks_since_ask_came>>
       ELSE IF ~holds[x] THEN answer_in_flight' = [answer_in_flight EXCEPT ![x] = 0]
                              /\ UNCHANGED <<queued_pieces, ticks_since_ask_came>>
       ELSE LET line == queued_pieces[x] \o InOrder({p \in ask_in_flight[x]
                                                        \ Range(queued_pieces[x]) : ~SentLately(x, p)}) IN
            /\ queued_pieces' = [queued_pieces EXCEPT ![x] = line]
            /\ ticks_since_ask_came' = [ticks_since_ask_came EXCEPT ![x] = IF line = <<>> THEN None ELSE 0]
            /\ UNCHANGED answer_in_flight
    /\ UNCHANGED <<holds, down_ticks, others_first_left, ticks_since_sent, pieces_in_flight, fetcher, unheard_restart,
                   records, counts>>

\* what x sent before comes before (a piece leaves as a tick ends, so one of the same age was sent before the answer)
AnswerArrives(x) ==
    /\ answer_in_flight[x] # None
    /\ MayReorder \/ \A p \in PiecesInFlight(x) : pieces_in_flight[x][p] < answer_in_flight[x]
    /\ answer_in_flight' = [answer_in_flight EXCEPT ![x] = None]
    /\ asked_node' = IF asked_node = x THEN None ELSE asked_node
    /\ owed_at_switch' = [owed_at_switch EXCEPT ![x] = IF asked_node = x THEN Cardinality(owed_pieces[x]) ELSE @]
    /\ IF AnswerFreesSlot
       THEN /\ ticks_since_asked' = [ticks_since_asked EXCEPT ![x] = None]
            /\ silent_ticks' = [silent_ticks EXCEPT ![x] = 0]
            /\ owed_pieces' = [owed_pieces EXCEPT ![x] = {}]
       ELSE /\ silent_ticks' = [silent_ticks EXCEPT ![x] = IF asked_node = x THEN SilentTicksAfterSwitch(@) ELSE @]
            /\ UNCHANGED <<ticks_since_asked, owed_pieces>>
    /\ UNCHANGED <<node_state, ask_in_flight, ask_transit, pieces_in_flight, received_pieces, round_place,
                   unheard_restart, provided_more_than_owed, counts>>

PieceArrives(x, p) ==
    /\ pieces_in_flight[x][p] # None
    /\ MayReorder \/ (answer_in_flight[x] <= pieces_in_flight[x][p]
                      /\ \A r \in PiecesInFlight(x) : pieces_in_flight[x][r] <= pieces_in_flight[x][p])
    /\ pieces_in_flight' = [pieces_in_flight EXCEPT ![x][p] = None]
    /\ received_pieces' = received_pieces \cup {p}
    /\ LET done == received_pieces' = Pieces
           frees == HasSlot(x) /\ (asked_node # x \/ done) /\ PieceFreesSlot(x, p)
           left == [y \in Nodes |-> IF y = x THEN owed_pieces[y] \ {p} ELSE owed_pieces[y]]
       IN /\ asked_node' = IF done THEN None ELSE asked_node
          /\ ticks_since_asked' = [ticks_since_asked EXCEPT ![x] = IF frees THEN None ELSE @]
          /\ owed_pieces' = [left EXCEPT ![x] = IF frees THEN {} ELSE @]
          /\ silent_ticks' = [silent_ticks EXCEPT ![x] = 0]
          /\ provided_more_than_owed' = (provided_more_than_owed \/ (asked_node # x /\ owed_at_switch[x] = 0))
          /\ owed_at_switch' = [y \in Nodes |-> IF y = asked_node THEN IF done THEN Cardinality(left[y]) ELSE 0
                                                ELSE IF y = x /\ owed_at_switch[y] > 0 THEN owed_at_switch[y] - 1
                                                     ELSE owed_at_switch[y]]
    /\ UNCHANGED <<node_state, ask_in_flight, ask_transit, answer_in_flight, round_place, unheard_restart, counts>>

LoseDatagram == losses < MaxLosses /\ losses' = losses + 1
                /\ UNCHANGED <<node_state, fetcher, unheard_restart, records, switches, holding_changes, restarts>>
AskLost(x) == ask_in_flight[x] # {} /\ LoseDatagram /\ ask_in_flight' = [ask_in_flight EXCEPT ![x] = {}]
              /\ ask_transit' = [ask_transit EXCEPT ![x] = 0]
              /\ UNCHANGED <<answer_in_flight, pieces_in_flight>>
AnswerLost(x) == answer_in_flight[x] # None /\ LoseDatagram
                 /\ answer_in_flight' = [answer_in_flight EXCEPT ![x] = None]
                 /\ UNCHANGED <<ask_in_flight, ask_transit, pieces_in_flight>>
PieceLost(x, p) == pieces_in_flight[x][p] # None /\ LoseDatagram
                   /\ pieces_in_flight' = [pieces_in_flight EXCEPT ![x][p] = None]
                   /\ UNCHANGED <<ask_in_flight, ask_transit, answer_in_flight>>

-----------------------------------------------------------------------------
(* The nodes and the world                                                   *)

\* x comes to hold the value, or its storage is wiped
ChangeHolding(x) ==
    /\ holding_changes < MaxHoldingChanges /\ holding_changes' = holding_changes + 1 /\ x \notin MuteNodes
    /\ holds' = [holds EXCEPT ![x] = ~@]
    /\ queued_pieces' = [queued_pieces EXCEPT ![x] = <<>>]
    /\ ticks_since_ask_came' = [ticks_since_ask_came EXCEPT ![x] = None]
    /\ UNCHANGED <<down_ticks, others_first_left, ticks_since_sent, in_flight, fetcher, unheard_restart, records,
                   switches, losses, restarts>>

Kill(x) ==
    /\ restarts < MaxRestarts /\ restarts' = restarts + 1 /\ x \notin MuteNodes /\ down_ticks[x] = 0
    /\ down_ticks' = [down_ticks EXCEPT ![x] = 1]
    /\ queued_pieces' = [queued_pieces EXCEPT ![x] = <<>>]
    /\ ticks_since_ask_came' = [ticks_since_ask_came EXCEPT ![x] = None]
    /\ ticks_since_sent' = [ticks_since_sent EXCEPT ![x] = NoAges]
    /\ UNCHANGED <<holds, others_first_left, in_flight, fetcher, unheard_restart, records, switches, losses,
                   holding_changes>>
Restart(x) ==
    /\ down_ticks[x] > MinDownTicks
    /\ down_ticks' = [down_ticks EXCEPT ![x] = 0] /\ unheard_restart' = [unheard_restart EXCEPT ![x] = RestartFreesSlot]
    /\ UNCHANGED <<holds, others_first_left, queued_pieces, ticks_since_ask_came, ticks_since_sent, in_flight, fetcher,
                   records, counts>>
\* a word of x tells the fetcher that x restarted
HearOfRestart(x) ==
    /\ unheard_restart[x] /\ unheard_restart' = [unheard_restart EXCEPT ![x] = FALSE]
    /\ IF HasSlotUnasked(x)
       THEN /\ ticks_since_asked' = [ticks_since_asked EXCEPT ![x] = None]
            /\ silent_ticks' = [silent_ticks EXCEPT ![x] = 0]
            /\ owed_pieces' = [owed_pieces EXCEPT ![x] = {}]
       ELSE UNCHANGED <<ticks_since_asked, silent_ticks, owed_pieces>>
    /\ UNCHANGED <<node_state, in_flight, received_pieces, asked_node, round_place, records, counts>>

Aged(a) == IF a = None THEN None ELSE a + 1

\* a tick goes by, once all that is due has come. The nodes of `others` send in it something they were asked for by
\* others
ClockTicks ==
    /\ \A x \in Nodes : /\ ask_in_flight[x] # {} => ask_transit[x] < MaxTransit
                        /\ answer_in_flight[x] < MaxTransit
                        /\ \A p \in Pieces : pieces_in_flight[x][p] < MaxTransit
    /\ LET line == [x \in Nodes |-> IF ticks_since_ask_came[x] = None \/ DropsQueueAfter(ticks_since_ask_came[x] + 1)
                                    THEN <<>> ELSE queued_pieces[x]] IN
       \E others \in SUBSET {x \in Nodes : line[x] # <<>> /\ others_first_left[x] > 0} :
       LET provides == [x \in Nodes |-> IF line[x] = <<>> \/ x \in others THEN None ELSE Head(line[x])]
           rest == [x \in Nodes |-> IF provides[x] = None THEN line[x] ELSE Tail(line[x])]
       IN
       /\ others_first_left' = [x \in Nodes |-> IF x \in others THEN others_first_left[x] - 1 ELSE others_first_left[x]]
       /\ queued_pieces' = rest
       /\ ticks_since_ask_came' = [x \in Nodes |-> IF rest[x] = <<>> THEN None ELSE ticks_since_ask_came[x] + 1]
       /\ ticks_since_sent' = [x \in Nodes |-> [p \in Pieces |->
                                  IF p = provides[x] THEN 0 ELSE IF ticks_since_sent[x][p] >= SentMemory THEN None
                                                              ELSE Aged(ticks_since_sent[x][p])]]
       /\ pieces_in_flight' = [x \in Nodes |->
                                  [p \in Pieces |-> IF p = provides[x] THEN 0 ELSE Aged(pieces_in_flight[x][p])]]
    /\ down_ticks' = [x \in Nodes |-> IF down_ticks[x] = 0 THEN 0 ELSE Min(MinDownTicks + 1, down_ticks[x] + 1)]
    /\ ask_transit' = [x \in Nodes |-> IF ask_in_flight[x] = {} THEN 0 ELSE ask_transit[x] + 1]
    /\ answer_in_flight' = [x \in Nodes |-> Aged(answer_in_flight[x])]
    /\ ticks_since_asked' = [x \in Nodes |-> IF HasSlot(x) THEN Min(SlotExpiry, ticks_since_asked[x] + 1) ELSE None]
    /\ silent_ticks' = [x \in Nodes |-> IF SilentTicksAreCounted(x) THEN Min(MaxSilentTicks, silent_ticks[x] + 1)
                                       ELSE silent_ticks[x]]
    /\ UNCHANGED <<holds, ask_in_flight, received_pieces, asked_node, round_place, owed_pieces, unheard_restart,
                   records, counts>>

-----------------------------------------------------------------------------
AnyArrives == \E x \in Nodes : AskArrives(x) \/ AnswerArrives(x) \/ \E p \in Pieces : PieceArrives(x, p)

Next ==
    \/ ClockTicks \/ AnyArrives
    \/ \E x \in Nodes :
         \/ Ask(x) \/ SwitchFromSilentNode(x) \/ SwitchForNoReason(x) \/ ExpireSlot(x)
         \/ AskLost(x) \/ AnswerLost(x) \/ \E p \in Pieces : PieceLost(x, p)
         \/ ChangeHolding(x) \/ Kill(x) \/ Restart(x) \/ HearOfRestart(x)

\* finitely many datagrams come between two ticks, so one fairness for all of them does; so for asks, and for switches
\* the one node asked
Fairness ==
    /\ WF_vars(ClockTicks) /\ WF_vars(AnyArrives)
    /\ WF_vars(\E x \in Nodes : Ask(x)) /\ WF_vars(\E x \in Nodes : SwitchFromSilentNode(x))
    /\ WF_vars(\E x \in Nodes : Restart(x))
    /\ \A x \in Nodes : WF_vars(ExpireSlot(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

Ages(max_age) == None .. max_age

TypeOK ==
    /\ holds \in [Nodes -> BOOLEAN] /\ down_ticks \in [Nodes -> 0 .. MinDownTicks + 1]
    /\ others_first_left \in [Nodes -> 0 .. MaxOthersFirst]
    /\ \A x \in Nodes : /\ Range(queued_pieces[x]) \subseteq Pieces
                        /\ Len(queued_pieces[x]) = Cardinality(Range(queued_pieces[x]))
                        /\ (queued_pieces[x] = <<>>) = (ticks_since_ask_came[x] = None)
    /\ ticks_since_ask_came \in [Nodes -> Ages(StallTimeout)]
    /\ ticks_since_sent \in [Nodes -> [Pieces -> Ages(SentMemory)]]
    /\ ask_in_flight \in [Nodes -> SUBSET Pieces] /\ ask_transit \in [Nodes -> 0 .. MaxTransit]
    /\ answer_in_flight \in [Nodes -> Ages(MaxTransit)]
    /\ pieces_in_flight \in [Nodes -> [Pieces -> Ages(MaxTransit)]]
    /\ received_pieces \subseteq Pieces /\ asked_node \in Nodes \cup {None}
    /\ last_asked \in Nodes /\ asked_past_stop \subseteq Nodes
    /\ ticks_since_asked \in [Nodes -> Ages(SlotExpiry)] /\ silent_ticks \in [Nodes -> 0 .. MaxSilentTicks]
    /\ owed_pieces \in [Nodes -> SUBSET Pieces]
    /\ asked_node # None => HasSlot(asked_node)
    /\ unheard_restart \in [Nodes -> BOOLEAN]
    /\ owed_at_switch \in [Nodes -> 0 .. PieceCount] /\ provided_more_than_owed \in BOOLEAN
    /\ switches \in 0 .. MaxSwitches /\ losses \in 0 .. MaxLosses
    /\ holding_changes \in 0 .. MaxHoldingChanges /\ restarts \in 0 .. MaxRestarts

\* a value that a node goes on holding, running and within reach, is taken
Fetched ==
    FetchedWhenHeld(\E x \in Nodes : holds[x] /\ x \notin MuteNodes /\ down_ticks[x] = 0, received_pieces = Pieces)
\* no slot is held for good by a node that is not asked
SlotsFreed == \A x \in Nodes : HasSlotUnasked(x) ~> ~HasSlotUnasked(x)
\* at most SlotCount nodes have pieces on their way: queued for the fetcher, or sent
ProvidersOnWayBounded == Cardinality({x \in Nodes : PiecesOnWay(x) # {}}) <= SlotCount
\* ... for each of them has a slot
OnWayHasSlot == \A x \in Nodes : PiecesOnWay(x) # {} => HasSlot(x)
\* a node provides no more after the fetcher switched from it than it had been asked for and had not provided: switching
\* costs that
NoMoreThanOwedAfterSwitch == ~provided_more_than_owed
\* of what a node has on its way, at most a window is missing still: the rest came of another meanwhile
MissingOnWayBounded == \A x \in Nodes : Cardinality(PiecesOnWay(x) \ received_pieces) <= WindowPieces
=============================================================================
