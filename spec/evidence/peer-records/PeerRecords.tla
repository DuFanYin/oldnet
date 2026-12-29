----------------------------- MODULE PeerRecords ------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - evidence is written by hearing alone, and what was said later stands,   *)
(*   not what came later                                                     *)
(* - there is one timeout: asked and not answered for so long, a node is     *)
(*   taken as failed                                                         *)
(* - to take a node as failed by mistake costs time alone: it is heard       *)
(*   again, for the asking goes round to it too                              *)
(* In worlds of: one node and one other; a clock of up to fourteen ticks;    *)
(* one each of a lost datagram, a late one, a cut one way, a kill, a         *)
(* restart.                                                                  *)
(* Checked: five worlds to the end, the largest of 41,912,987 distinct       *)
(* states; eight broken rules, each caught. All of it takes about 8          *)
(* minutes on eight CPUs, four at a time (../../expected.tsv).               *)
(*                                                                           *)
(* How datagrams become what a node may believe of another: the layer every  *)
(* other model stands on. One node (the observer) and one other (the peer);  *)
(* what the observer comes to hold of the peer, and when it takes the peer   *)
(* as failed.                                                                *)
(*                                                                           *)
(* A datagram carries its sender's stamp, which only grows (the peer's: its  *)
(* incarnation first, then its count), and the latest stamp of the           *)
(* receiver's that the sender heard: the echo. The peer says of itself what  *)
(* it has done so far, which only grows within an incarnation and begins     *)
(* again in the next.                                                        *)
(*                                                                           *)
(* What the observer holds of the peer is written by hearing alone, and      *)
(* stands with the echo of the very datagram that carried it: the peer said  *)
(* it no earlier than the observer sent that stamp, so how old it is is told *)
(* by the observer's own clock. Of what it hears, the later stands (by       *)
(* incarnation, then echo, then the peer's stamp), whatever order the        *)
(* datagrams come in.                                                        *)
(*                                                                           *)
(* The observer asks; with no answer it asks again, each time twice as long  *)
(* after as the time before, up to a longest wait (MaxRetryWait). An ask     *)
(* is answered by a datagram that echoes it or a later stamp. The run of     *)
(* asks without an answer ends when the latest of them is answered, not      *)
(* before. Asked and not answered for the timeout, the peer is taken as      *)
(* failed: that is of the path between the two, and of the observer's own    *)
(* asks.                                                                     *)
(*                                                                           *)
(* That the peer is taken as failed comes of asking, and so does the end of  *)
(* it: so the observer goes round, and asks the peer at least once every     *)
(* RoundTicks, whatever came of the ask before: answered, or not and the     *)
(* peer taken as failed.                                                     *)
(*                                                                           *)
(* Time is the observer's clock. A datagram is on its way MaxTransit ticks   *)
(* at most, or it is late, which is counted as a fault; one may be lost,     *)
(* which is not: the asks said again are there for that.                     *)
(*                                                                           *)
(* Whose each piece of state is:                                             *)
(* - the world's: is_running, incarnation, steps_done, and the two paths,    *)
(*   to_peer_open and to_observer_open                                       *)
(* - the peer's: latest_stamp_heard (of the observer's stamps),              *)
(*   datagram_count                                                          *)
(* - the observer's clock: now, sent_this_tick                               *)
(* - the observer's record of the peer: peer_record                          *)
(* - the observer's asking of the peer: earliest_unanswered, latest_ask,     *)
(*   retries                                                                 *)
(* peer_at_stamp, had_fault and the counts are history, for the properties.  *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Numbers

CONSTANTS
    LastTick,          \* the observer's clock runs to LastTick
    MaxTransit,        \* a datagram is on its way MaxTransit ticks at most, unless it is late
    FailureTimeout,    \* the timeout: asked and not answered this long, the peer is taken as failed
    FirstRetryWait,    \* an ask not answered is said again FirstRetryWait ticks after, then twice as long after each
                       \* time (MaxRetryWait at most)
    RoundTicks,        \* the round: the peer is asked no later than RoundTicks ticks after it was asked last (LastTick:
                       \* there is no round)
    MaxSteps,          \* the peer does at most MaxSteps things an incarnation
    MaxLosses,         \* at most MaxLosses datagrams are lost
    MaxLateDatagrams,  \* at most MaxLateDatagrams datagrams are late
    MaxCuts,           \* at most MaxCuts times a path is cut, one way
    PeerMayBeKilled,   \* whether the peer may be killed
    MaxRestarts        \* at most MaxRestarts times the peer restarts, in its next incarnation

Incarnations == 1 .. MaxRestarts + 1
NoRecord == [incarnation |-> 0, echo |-> 0, datagram_count |-> 0, steps_done |-> 0]

VARIABLES
    is_running, incarnation, steps_done, to_peer_open, to_observer_open,
    latest_stamp_heard, datagram_count,
    now, sent_this_tick,
    peer_record,
    earliest_unanswered, latest_ask, retries,
    to_peer,        \* on their way to the peer: the observer's stamp, and the tick it is due by
    to_observer,    \* on their way to the observer: the peer's stamp (incarnation, datagram_count), the echo, what the
                    \* peer has done, and the tick it is due by
    peer_at_stamp,  \* [t]: the peer's incarnation and what it had done when the observer sent stamp t
    had_fault,      \* since the earliest ask not answered: the peer was down, a path was cut, or a datagram was late
    losses, late_datagrams, cuts, restarts

world == <<is_running, incarnation, steps_done, to_peer_open, to_observer_open>>
peer == <<latest_stamp_heard, datagram_count>>
clock == <<now, sent_this_tick>>
observer_record == peer_record
asking == <<earliest_unanswered, latest_ask, retries>>
in_flight == <<to_peer, to_observer>>
counts == <<losses, late_datagrams, cuts, restarts>>
vars == <<world, peer, clock, observer_record, asking, in_flight, peer_at_stamp, had_fault, counts>>

\* 2 to the k, as far as it matters (a timeout at most)
Doubled(k) == IF k = 0 THEN 1 ELSE IF k = 1 THEN 2 ELSE IF k = 2 THEN 4 ELSE 8
\* The longest an ask not answered waits to be said again: so that with MaxLosses datagrams lost in a row there is still
\* an ask that is answered within the timeout of the earliest one (an answer takes 2 MaxTransit). Not the timeout
\* itself: an interval that long, and with one datagram lost the peer is taken as failed
MaxRetryWait == (FailureTimeout - 2 * MaxTransit) \div (MaxLosses + 1)
\* how long after the latest ask the next one is due: twice as long each time, MaxRetryWait at most
RetryWait == Min(FirstRetryWait * Doubled(retries), MaxRetryWait)
ASSUME /\ {LastTick, MaxTransit, FailureTimeout, FirstRetryWait, RoundTicks} \subseteq Nat \ {0}
       /\ {MaxSteps, MaxLosses, MaxLateDatagrams, MaxCuts, MaxRestarts} \subseteq Nat /\ PeerMayBeKilled \in BOOLEAN
       /\ FirstRetryWait <= MaxRetryWait /\ MaxTransit <= RoundTicks

\* what the observer holds of the peer is no older than FailureTimeout: fresh
IsFresh == peer_record # NoRecord /\ now - peer_record.echo <= FailureTimeout
\* asked, and not answered for the timeout: failed
IsFailed == earliest_unanswered # 0 /\ now - earliest_unanswered > FailureTimeout
\* an ask is due: by the round, whatever came of the one before; or not answered, and the peer not taken as failed, by
\* the wait before it is said again
AskIsDue == now - latest_ask >= RoundTicks \/ (earliest_unanswered # 0 /\ ~IsFailed /\ now - latest_ask >= RetryWait)

\* a later record: by incarnation, then by the echo it came with, then by the peer's own stamp
IsLater(a, b) ==
    \/ a.incarnation > b.incarnation
    \/ a.incarnation = b.incarnation /\ a.echo > b.echo
    \/ a.incarnation = b.incarnation /\ a.echo = b.echo /\ a.datagram_count > b.datagram_count

\* rule: of two records the later stands, whichever came last
StandingRecord(new, old) == IF IsLater(new, old) THEN new ELSE old
\* rule: a datagram answers the asks sent no later than the stamp it echoes
AnswersUpTo(d) == d.echo
\* rule: what is due is done at its time: the observer's clock does not go on past it
HoldsClock == AskIsDue
\* rule: the peer says what it has done, and echoes the latest stamp it heard
SaysStepsDone == steps_done
EchoedStamp(s) == s

Init ==
    /\ is_running = TRUE /\ incarnation = 1 /\ steps_done = 0 /\ to_peer_open = TRUE /\ to_observer_open = TRUE
    /\ latest_stamp_heard = 0 /\ datagram_count = 0
    /\ now = 1 /\ sent_this_tick = FALSE
    /\ peer_record = NoRecord
    /\ earliest_unanswered = 0 /\ latest_ask = 0 /\ retries = 0
    /\ to_peer = {} /\ to_observer = {}
    /\ peer_at_stamp = [t \in 1 .. LastTick |-> [incarnation |-> 0, steps_done |-> 0]]
    /\ had_fault = FALSE
    /\ losses = 0 /\ late_datagrams = 0 /\ cuts = 0 /\ restarts = 0

-----------------------------------------------------------------------------
(* The observer                                                              *)

\* The observer asks the peer, with this tick's stamp: a new ask, or the one not answered said again once its wait is
\* over. It may ask at any such time (it wants something of the peer); it has to when an ask is due (ClockTicks).
\* (An ask over a cut path, or to a peer that is down, goes nowhere)
Ask ==
    /\ ~sent_this_tick
    /\ earliest_unanswered = 0 \/ now - latest_ask >= RetryWait \/ AskIsDue
    /\ to_peer' = IF to_peer_open /\ is_running THEN to_peer \cup {[stamp |-> now, due_by |-> now + MaxTransit]}
                  ELSE to_peer
    /\ peer_at_stamp' = [peer_at_stamp EXCEPT ![now] = [incarnation |-> incarnation, steps_done |-> steps_done]]
    /\ earliest_unanswered' = IF earliest_unanswered = 0 THEN now ELSE earliest_unanswered
    /\ retries' = IF earliest_unanswered = 0 THEN 0 ELSE retries + 1
    /\ latest_ask' = now
    /\ had_fault' = IF earliest_unanswered = 0 THEN ~(to_peer_open /\ is_running)
                    ELSE (had_fault \/ ~(to_peer_open /\ is_running))
    /\ sent_this_tick' = TRUE
    /\ UNCHANGED <<world, peer, now, observer_record, to_observer, counts>>

\* A datagram of the peer's comes. What it says stands if it is later than what stood. It answers the asks it
\* echoes: the run of asks ends if the latest of them is among those; else the earliest not answered is the latest
\* (those between are not told apart), and the run goes on as it was
ObserverHears(d) ==
    /\ d \in to_observer
    /\ to_observer' = to_observer \ {d}
    /\ LET record == [incarnation |-> d.incarnation, echo |-> d.echo, datagram_count |-> d.datagram_count,
                         steps_done |-> d.steps_done]
       IN peer_record' = StandingRecord(record, peer_record)
    /\ IF earliest_unanswered # 0 /\ AnswersUpTo(d) >= earliest_unanswered
       THEN IF AnswersUpTo(d) >= latest_ask
            THEN earliest_unanswered' = 0 /\ retries' = 0 /\ had_fault' = FALSE
            ELSE earliest_unanswered' = latest_ask /\ UNCHANGED <<retries, had_fault>>
       ELSE UNCHANGED <<earliest_unanswered, retries, had_fault>>
    /\ UNCHANGED <<world, peer, clock, latest_ask, to_peer, peer_at_stamp, counts>>

\* The observer's clock goes on: but not past a datagram's time on its way (it has come, or is late, or is lost), and
\* not past the time an ask is due: what is due is done at its time, whatever else comes in or does not (without that,
\* with one datagram lost the peer would be taken as failed)
ClockTicks ==
    /\ now < LastTick
    /\ \A m \in to_peer : m.due_by > now
    /\ \A d \in to_observer : d.due_by > now
    /\ ~HoldsClock
    /\ now' = now + 1
    /\ sent_this_tick' = FALSE
    /\ UNCHANGED <<world, peer, observer_record, asking, in_flight, peer_at_stamp, had_fault, counts>>

-----------------------------------------------------------------------------
(* The peer                                                                  *)

\* a datagram of the observer's comes to the peer, which answers: its stamp, the latest of the observer's it heard,
\* what it has done
PeerHears(m) ==
    /\ m \in to_peer
    /\ to_peer' = to_peer \ {m}
    /\ LET latest == IF m.stamp > latest_stamp_heard THEN m.stamp ELSE latest_stamp_heard
       IN /\ latest_stamp_heard' = latest
          /\ datagram_count' = datagram_count + 1
          /\ to_observer' = IF to_observer_open THEN to_observer
                                                     \cup {[incarnation |-> incarnation,
                                                            datagram_count |-> datagram_count + 1,
                                                            echo |-> EchoedStamp(latest), steps_done |-> SaysStepsDone,
                                                             due_by |-> now + MaxTransit]}
                            ELSE to_observer
          /\ had_fault' = (had_fault \/ ~to_observer_open)
    /\ UNCHANGED <<world, clock, observer_record, asking, peer_at_stamp, counts>>

\* the peer does something more
PeerActs ==
    /\ is_running /\ steps_done < MaxSteps
    /\ steps_done' = steps_done + 1
    /\ UNCHANGED <<is_running, incarnation, to_peer_open, to_observer_open, peer, clock, observer_record, asking,
                   in_flight, peer_at_stamp, had_fault, counts>>

-----------------------------------------------------------------------------
(* The world                                                                 *)

\* the peer is killed: what is on its way to it is lost with it; what it said before is still on its way
Kill ==
    /\ PeerMayBeKilled /\ is_running
    /\ is_running' = FALSE /\ to_peer' = {} /\ had_fault' = TRUE
    /\ UNCHANGED <<incarnation, steps_done, to_peer_open, to_observer_open, peer, clock, observer_record, asking,
                   to_observer, peer_at_stamp, counts>>

\* the peer restarts, having been down a while or not: its next incarnation, nothing done, nothing heard. What was on
\* its way to it is lost with the incarnation before
Restart ==
    /\ restarts < MaxRestarts
    /\ is_running' = TRUE /\ incarnation' = incarnation + 1 /\ steps_done' = 0 /\ latest_stamp_heard' = 0
    /\ datagram_count' = 0
    /\ to_peer' = {}
    /\ restarts' = restarts + 1
    /\ had_fault' = TRUE
    /\ UNCHANGED <<to_peer_open, to_observer_open, clock, observer_record, asking, to_observer, peer_at_stamp, losses,
                   late_datagrams, cuts>>

\* a path is cut, one way, and what is on it is lost; or it is whole again
CutPathToPeer ==
    /\ cuts < MaxCuts /\ to_peer_open
    /\ to_peer_open' = FALSE /\ to_peer' = {} /\ cuts' = cuts + 1 /\ had_fault' = TRUE
    /\ UNCHANGED <<is_running, incarnation, steps_done, to_observer_open, peer, clock, observer_record, asking,
                   to_observer, peer_at_stamp, losses, late_datagrams, restarts>>
CutPathToObserver ==
    /\ cuts < MaxCuts /\ to_observer_open
    /\ to_observer_open' = FALSE /\ to_observer' = {} /\ cuts' = cuts + 1 /\ had_fault' = TRUE
    /\ UNCHANGED <<is_running, incarnation, steps_done, to_peer_open, peer, clock, observer_record, asking, to_peer,
                   peer_at_stamp, losses, late_datagrams, restarts>>
Heal ==
    /\ ~to_peer_open \/ ~to_observer_open
    /\ to_peer_open' = TRUE /\ to_observer_open' = TRUE
    /\ UNCHANGED <<is_running, incarnation, steps_done, peer, clock, observer_record, asking, in_flight, peer_at_stamp,
                   had_fault, counts>>

\* a datagram is lost (the asks said again are there for that: no fault is counted)
DatagramLost ==
    /\ losses < MaxLosses
    /\ \/ \E m \in to_peer : to_peer' = to_peer \ {m} /\ UNCHANGED to_observer
       \/ \E d \in to_observer : to_observer' = to_observer \ {d} /\ UNCHANGED to_peer
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, peer, clock, observer_record, asking, peer_at_stamp, had_fault, late_datagrams, cuts,
                   restarts>>

\* a datagram is late: on its way longer than MaxTransit
DatagramLate ==
    /\ late_datagrams < MaxLateDatagrams
    /\ \/ \E m \in to_peer : m.due_by <= now /\ to_peer' = (to_peer \ {m}) \cup {[m EXCEPT !.due_by = now + 1]}
                             /\ UNCHANGED to_observer
       \/ \E d \in to_observer : d.due_by <= now
                                 /\ to_observer' = (to_observer \ {d}) \cup {[d EXCEPT !.due_by = now + 1]}
                                 /\ UNCHANGED to_peer
    /\ late_datagrams' = late_datagrams + 1
    /\ had_fault' = TRUE
    /\ UNCHANGED <<world, peer, clock, observer_record, asking, peer_at_stamp, losses, cuts, restarts>>

Next ==
    \/ Ask \/ ClockTicks \/ PeerActs \/ Kill \/ Restart \/ CutPathToPeer \/ CutPathToObserver \/ Heal \/ DatagramLost
    \/ DatagramLate
    \/ \E d \in to_observer : ObserverHears(d)
    \/ \E m \in to_peer : PeerHears(m)

Spec == Init /\ [][Next]_vars

\* The clock goes on, an ask that is due is sent, and a datagram that is neither lost nor cut off comes. Of the world
\* nothing is asked: a peer that was killed need not restart, nor a path that is cut be whole again
Fairness ==
    /\ WF_vars(ClockTicks) /\ WF_vars(Ask /\ AskIsDue)
    /\ WF_vars(\E d \in to_observer : ObserverHears(d)) /\ WF_vars(\E m \in to_peer : PeerHears(m))
FairSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

\* (what the peer says it did is a number, no more: that it is true is RecordIsTrue)
TypeOK ==
    /\ {is_running, to_peer_open, to_observer_open} \subseteq BOOLEAN
    /\ incarnation \in Incarnations /\ steps_done \in 0 .. MaxSteps
    /\ latest_stamp_heard \in 0 .. now /\ datagram_count \in Nat
    /\ now \in 1 .. LastTick /\ sent_this_tick \in BOOLEAN
    /\ peer_record \in [incarnation : Incarnations, echo : 0 .. LastTick, datagram_count : Nat, steps_done : Nat]
                       \cup {NoRecord}
    /\ earliest_unanswered \in 0 .. latest_ask /\ latest_ask \in 0 .. now /\ retries \in Nat
    /\ to_peer \subseteq [stamp : 1 .. now, due_by : Nat]
    /\ to_observer \subseteq [incarnation : Incarnations, datagram_count : Nat, echo : 0 .. LastTick, steps_done : Nat,
                             due_by : Nat]
    /\ peer_at_stamp \in [1 .. LastTick -> [incarnation : Incarnations \cup {0}, steps_done : 0 .. MaxSteps]]
    /\ had_fault \in BOOLEAN
    /\ losses \in 0 .. MaxLosses /\ late_datagrams \in 0 .. MaxLateDatagrams /\ cuts \in 0 .. MaxCuts
    /\ restarts \in 0 .. MaxRestarts

\* Truth, in three parts.
\* What the observer holds of the peer, the peer said: in that incarnation it had done as much, and has done no less
\* since
RecordIsTrue == peer_record # NoRecord
                => (peer_record.incarnation <= incarnation
                    /\ (peer_record.incarnation = incarnation => peer_record.steps_done <= steps_done))
\* ... no earlier than the observer sent the stamp it echoes: the peer had done no less than it had then
RecordNoOlderThanEcho == (peer_record # NoRecord /\ peer_record.echo # 0
                          /\ peer_at_stamp[peer_record.echo].incarnation = peer_record.incarnation)
                             => peer_record.steps_done >= peer_at_stamp[peer_record.echo].steps_done
\* ... and a later record stands, never an earlier one again
LaterRecordStands == [][peer_record' = peer_record \/ IsLater(peer_record', peer_record)]_vars

\* IsFailed, by its own asking alone, in three parts.
\* The peer is taken as failed only when something befell it or the path since the observer asked: it was down or in
\* another incarnation, a path was cut, a datagram was late. Datagrams lost, as many as MaxLosses, are no cause of it:
\* the ask is said again in time
NoMisjudgement == IsFailed => had_fault

\* The other two are of what comes in the end. The clock ends at LastTick, so each is said of a time with enough of the
\* clock left, and so says how long it takes at most (no datagram being late).
\* A peer that was killed is taken as failed, unless it restarts: the last ask it can have answered was sent before it
\* was killed, the next one RoundTicks after that at the latest, and that one is not answered for the timeout
FailedWithin == RoundTicks + FailureTimeout + 1
KilledIsFailed == (~is_running /\ now + FailedWithin <= LastTick) ~> (IsFailed \/ is_running)
\* A peer taken as failed that is running and within reach is heard again, unless it goes out of reach first: it is
\* asked every RoundTicks still, and one of MaxLosses + 1 asks and its answer come through
HeardWithin == (MaxLosses + 1) * RoundTicks + 2 * MaxTransit
WithinReach == is_running /\ to_peer_open /\ to_observer_open
HeardAgain == (IsFailed /\ WithinReach /\ now + HeardWithin <= LastTick) ~> ((IsFresh /\ ~IsFailed) \/ ~WithinReach)
=============================================================================
