---------------------------- MODULE CrowdBroken -----------------------------
(***************************************************************************)
(* Crowd's broken variants: a configuration of this directory swaps one in *)
(* ("Op <- Other"). Each must fail the property its configuration names.   *)
(***************************************************************************)
EXTENDS Crowd

\* an ask said again goes behind those that came meanwhile
AgainBehind(q, i, ask) == Append(Without(q, i), ask)
\* a node says how many asks it keeps, not how many are before the asker's
BeforeAll(x, a) == Len(line[x])
\* the turn ends at the last node: an asker that went through all of them asks none any more
AfterOnce(x) == IF x = N - 1 THEN NONE ELSE x + 1
=============================================================================
