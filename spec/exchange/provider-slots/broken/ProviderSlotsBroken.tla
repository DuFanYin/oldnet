------------------------- MODULE ProviderSlotsBroken --------------------------
(*****************************************************************************)
(* The broken variants of ProviderSlots: a configuration of this directory   *)
(* swaps one in ("Op <- Other"), or breaks a premise by its constants. Each  *)
(* must fail the property its configuration names.                           *)
(*****************************************************************************)
EXTENDS ProviderSlots

\* an ask never expires
NeverExpires(x) == FALSE
\* an ask expires once nothing came of the node for StallTimeout. SilentTicksCountedAfterSwitch: its silence is counted
\* on after the fetcher switched, from the switch; with SilentTicksKeptOnSwitch, from before it, which is from its first
\* ask without an answer
ExpiresWhenSilent(x) == silent_ticks[x] >= StallTimeout
SilentTicksCountedAfterSwitch(x) == HasSlot(x)
SilentTicksKeptOnSwitch(k) == k
\* an ask expires once nothing came of the node for as long as SlotExpiry
ExpiresWhenLongSilent(x) == silent_ticks[x] >= SlotExpiry
LongSilentLimit == SlotExpiry
\* a tick sooner than StallTimeout and two one-way delays; StallTimeout and one one-way delay
ExpiresATickEarly(x) == ticks_since_asked[x] >= SlotExpiry - 1
ExpiresAfterOneDelay(x) == ticks_since_asked[x] >= StallTimeout + OneWayDelayTicks

\* a node without a slot is asked though none is free
SlotsNeverFull == FALSE
\* a node sends what it queued however long ago it was asked
NeverDropsQueue(k) == FALSE
\* a piece still on its way is queued again
ForgetsWhatItSent(x, p) == FALSE

\* an ask expires too once every piece asked of x came from x. It stands on a premise that the time does not: a node
\* that was killed is down for longer than a round trip
LastOwedPieceFreesSlot(x, p) == owed_pieces[x] = {p}
\* ... once the last piece of the window came from x, whatever is missing before it
LastWindowPieceFreesSlot(x, p) == p \in owed_pieces[x] /\ \A r \in owed_pieces[x] : r <= p
\* while no slot is free the round passes over the nodes that have none
MayBeAsked(x) == HasSlot(x) \/ ~SlotsFull
PlacesAhead(x) == ((x - last_asked - 1 + N) % N) + 1
RoundPassesOverSlotless(x) == MayBeAsked(x) /\ \A y \in Nodes : MayBeAsked(y) => PlacesAhead(x) <= PlacesAhead(y)
\* while the round stops before a node that has no slot, one that has is asked past it again and again
AskedPastStopAgain(x) == HasSlot(x)
\* x's answer that it does not hold the value frees its slot; that x restarted does
AnswerFreesSlotAtOnce == TRUE
RestartFreesSlotAtOnce == TRUE
=============================================================================
