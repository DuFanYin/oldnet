-------------------------------- MODULE Search --------------------------------
(*****************************************************************************)
(* The search in turn: how a value that no node is known to hold is asked of *)
(* its candidates, one after another. Fetch, StorageReads, OnDemandValues,   *)
(* FetchSeveral and KeptAsks take it from here.                              *)
(*                                                                           *)
(* A round is a value's: it goes on from the node that value was asked of    *)
(* last. A candidate that does not answer is passed over, but for fewer than *)
(* MaxSkips of that value's rounds running: then it is asked all the same,   *)
(* so that one taken as not answering by mistake is found again. How many    *)
(* rounds passed a candidate over is the value's too, and only the round     *)
(* writes it: counted up as the round goes by the candidate, begun again     *)
(* when the value is asked of it. Whether a node answers is the node's, and  *)
(* an answer changes that and nothing of the count (FetchSeveral shows what  *)
(* goes wrong otherwise with several values).                                *)
(*****************************************************************************)
EXTENDS Integers

CONSTANTS
    CandidateCount,  \* the nodes: 0 .. CandidateCount - 1
    MaxSkips         \* a candidate that does not answer is passed over at most MaxSkips of a value's rounds running
ASSUME {CandidateCount, MaxSkips} \subseteq Nat \ {0}

\* how many places after the node asked last x is, in the nodes' order (that node itself: a whole round; with none asked
\* yet, -1: the first node is one place on)
PlacesAhead(last_asked, x) == ((x - last_asked - 1 + CandidateCount) % CandidateCount) + 1
\* the candidates that the round goes by before it comes to x
PassedInRound(candidates, last_asked, x) ==
    {c \in candidates : c # x /\ PlacesAhead(last_asked, c) < PlacesAhead(last_asked, x)}
\* x is the next to ask: each candidate before it does not answer, and has been passed over fewer than MaxSkips rounds
IsNextInRound(candidates, last_asked, x, is_unresponsive, skipped_rounds) ==
    \A c \in PassedInRound(candidates, last_asked, x) : is_unresponsive[c] /\ skipped_rounds[c] < MaxSkips
\* the counts once x is asked
SkipsAfterAsking(candidates, last_asked, x, skipped_rounds) ==
    [c \in DOMAIN skipped_rounds |-> IF c \in PassedInRound(candidates, last_asked, x) THEN skipped_rounds[c] + 1
                                    ELSE IF c = x THEN 0 ELSE skipped_rounds[c]]
=============================================================================
