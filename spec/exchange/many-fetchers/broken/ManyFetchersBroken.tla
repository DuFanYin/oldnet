-------------------------- MODULE ManyFetchersBroken --------------------------
(*****************************************************************************)
(* The broken variants of ManyFetchers: a configuration of this directory    *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS ManyFetchers

\* an ask said again goes behind those that came meanwhile
AskSaidAgainGoesBehind(q, i, ask) == Append(Without(q, i), ask)
\* a node says how many asks it keeps, not how many are before the fetcher's
AheadIsAllKept(x, a) == Len(kept_asks[x])
\* the round ends at the last node: a fetcher that went through all of them asks none any more
NextNodeOnlyOnce(x) == IF x = N - 1 THEN None ELSE x + 1
=============================================================================
