---------------------------- MODULE KeptAsksBroken ----------------------------
(*****************************************************************************)
(* The broken variants of KeptAsks: a configuration of this directory swaps  *)
(* one in ("Op <- Other"). Each must fail the property its configuration     *)
(* names.                                                                    *)
(*****************************************************************************)
EXTENDS KeptAsks

\* a node is refuted by whatever the fetcher last heard of it, however old: what the counterpart said before the fetcher
\* began to lack the value (it was not loaded yet) takes the fetcher off the plan
RefutedByOldWord(x) == is_unresponsive[x] \/ last_heard[x] = "neither"

\* a node adds what a list names to what it kept, and takes nothing away: what the fetcher awaits no more stays
KeptAddsUp(x, m) == kept_ask[x] \/ m.is_ask_left

\* the search only with no source: while the value is awaited of a node, no other is asked, however long it takes
SearchesOnlyWithoutSource == Source = None
=============================================================================
