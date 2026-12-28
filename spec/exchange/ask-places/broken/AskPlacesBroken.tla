--------------------------- MODULE AskPlacesBroken ----------------------------
(*****************************************************************************)
(* The broken variants of AskPlaces: a configuration of this directory swaps *)
(* one in ("Op <- Other"). Each must fail the property its configuration     *)
(* names.                                                                    *)
(*****************************************************************************)
EXTENDS AskPlaces

\* one lot of places for the asks of both kinds
AnyPlaceFree ==
    other_stored_asks + other_unproduced_asks + (IF kept_place = "none" THEN 0 ELSE 1) < StoredPlaces + UnproducedPlaces
\* the node says that it heard the ask, whether it keeps it or not, and the fetcher takes that for kept
SaysItHeardAsk == has_heard_ask
\* the fetcher goes by the first word that its ask is kept, for good
BelievesKeptForGood(w) == believes_ask_kept \/ w = "kept"
\* (the premise, not a rule) the asks others have for what is in the storage have no end
OthersAskForEver == TRUE
=============================================================================
