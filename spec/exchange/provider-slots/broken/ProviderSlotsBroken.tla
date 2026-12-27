------------------------- MODULE ProviderSlotsBroken --------------------------
(*****************************************************************************)
(* The broken variants of ProviderSlots: a configuration of this directory   *)
(* swaps one in ("Op <- Other"), or breaks a premise by its constants. Each  *)
(* must fail the property its configuration names.                           *)
(*****************************************************************************)
EXTENDS ProviderSlots

\* an ask never expires
NeverExpires(x) == FALSE
\* an ask expires once nothing came of the node for StallTimeout. QuietCountedAfterLeaving: its quiet is counted on
\* after the fetcher left, from the leaving; with QuietKeptOnLeaving, from before it, which is from its first ask
\* without an answer
ExpiresByQuiet(x) == quiet_ticks[x] >= StallTimeout
QuietCountedAfterLeaving(x) == HasSlot(x)
QuietKeptOnLeaving(k) == k
\* an ask expires once nothing came of the node for as long as SlotExpiry
ExpiresByLongQuiet(x) == quiet_ticks[x] >= SlotExpiry
LongQuietLimit == SlotExpiry
\* a tick sooner than StallTimeout and two trips; StallTimeout and one trip
ExpiresATickEarly(x) == ticks_since_asked[x] >= SlotExpiry - 1
ExpiresAfterOneTrip(x) == ticks_since_asked[x] >= StallTimeout + TripTicks

\* a node without a slot is asked though none is free
SlotsNeverFull == FALSE
\* a node sends what it queued however long ago it was asked
NeverDropsQueue(k) == FALSE
\* a piece still on its way is queued again
ForgetsWhatItSent(x, p) == FALSE

\* an ask expires too once every piece asked of x came from x. It stands on a premise that the time does not: a node
\* that stopped is down for longer than a round trip
LastOwedPieceFreesSlot(x, p) == owed_pieces[x] = {p}
\* ... once the last piece of the window came from x, whatever is missing before it
LastWindowPieceFreesSlot(x, p) == p \in owed_pieces[x] /\ \A r \in owed_pieces[x] : r <= p
\* while no slot is free the turn passes over the nodes that have none
MayBeAsked(x) == HasSlot(x) \/ ~SlotsFull
PlacesAhead(x) == ((x - last_asked - 1 + N) % N) + 1
TurnPassesOverSlotless(x) == MayBeAsked(x) /\ \A y \in Nodes : MayBeAsked(y) => PlacesAhead(x) <= PlacesAhead(y)
\* x's answer that it does not hold the value frees its slot; that x started again does
DenialFreesSlotAtOnce == TRUE
RestartFreesSlotAtOnce == TRUE
=============================================================================
