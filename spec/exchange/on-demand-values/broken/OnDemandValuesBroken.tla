------------------------- MODULE OnDemandValuesBroken -------------------------
(*****************************************************************************)
(* The broken variants of OnDemandValues: a configuration of this directory  *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS OnDemandValues

\* a producer that begins to produce the value says that it does not hold it, and keeps nothing of the ask
SaysNotHeld(p) == "not-held"
KeepsNoAsk == FALSE
\* a producer whose weights are not loaded says that it is producing the value
SaysProducingUnable(p) == "producing"
\* one that cannot produce the value says so, and begins all the same: it asks for the input, and produces the value
\* once it can
BeginsUnable(p) == TRUE
\* what is produced is dropped once it is sent
DroppedOnceSent == FALSE
\* the input is looked for by name, in turn, and not asked of who asked for the value
LooksInRound(p) == FALSE
\* the input is asked of who asked first for the value, whoever asks after
FirstAsker(p, f) == IF last_asker[p] = None THEN f ELSE last_asker[p]
\* a producer says that it sends the value while it is still producing it
SaysSending(p) == IF can_produce[p] THEN "sending" ELSE "not-held"
\* the premise on the input: the input never comes to who asks
NeverComputes(f) == FALSE
\* the premise on the producing: one producer never comes to the end of it
OneNeverEnds(p) == p # 0

\* Not a variant: that a fetcher and a producer do wait for each other. f was told that p is producing the value and
\* stays there, and p lacks the input and has asked f for it. That it never comes to that must fail
WaitForEachOther(f, p) == /\ StaysWith(f, p) /\ last_heard[f][p] = "has" /\ last_asked[f] = p
                          /\ job[p] = "asked" /\ input_last_asked[p] = f
                          /\ (<<p, f>> \in input_asks \/ input_answers[f][p] # "none")
NeverWaitForEachOther == \A f \in Fetchers, p \in Producers : ~WaitForEachOther(f, p)
=============================================================================
