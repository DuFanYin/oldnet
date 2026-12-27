-------------------------- MODULE PeerRecordsBroken ---------------------------
(*****************************************************************************)
(* The broken variants of PeerRecords: a configuration of this directory     *)
(* swaps one in ("Op <- Other"). Each must fail the property its             *)
(* configuration names.                                                      *)
(*****************************************************************************)
EXTENDS PeerRecords

\* what came last stands, whatever it is later or earlier than
LastReceivedRecordWins(new, old) == new

\* any datagram of the peer's ends the asking, whatever stamp it echoes: what the peer said before it stopped answers an
\* ask sent since
AnyDatagramAnswers(d) == latest_ask

\* the round leaves out a peer that answered the last ask
RoundSkipsAnswered ==
    \/ now - latest_ask >= RoundTicks /\ (earliest_unanswered # 0 \/ latest_ask = 0)
    \/ earliest_unanswered # 0 /\ ~IsFailed /\ now - latest_ask >= RetryWait

\* the round leaves out a peer taken as failed
RoundSkipsFailed ==
    ~IsFailed /\ (now - latest_ask >= RoundTicks \/ (earliest_unanswered # 0 /\ now - latest_ask >= RetryWait))

\* the longest wait before an ask is said again is the timeout itself: with two datagrams lost in a row, the ask said
\* again comes after the timeout
LongestWaitIsTimeout == FailureTimeout

\* the clock goes on past the time an ask is due to be said again: nothing makes the observer say it then
ClockNeverHeld == FALSE

\* the peer says it has done more than it has
SaysMoreThanDone == steps_done + 1

\* the peer echoes a stamp later than any it heard
EchoesUnheardStamp(s) == IF s < LastTick THEN s + 1 ELSE s
=============================================================================
