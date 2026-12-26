------------------------------ MODULE Evidence ------------------------------
(***************************************************************************)
(* How datagrams become what a node may believe of another: the layer      *)
(* every other model stands on. One node (the observer) and one other (the *)
(* peer); what the observer comes to hold of the peer, and when it takes   *)
(* the peer as absent.                                                     *)
(*                                                                         *)
(* A datagram carries its sender's stamp, which only grows (the peer's:    *)
(* its life first, then its count), and the latest stamp of the receiver's *)
(* that the sender heard: the echo. The peer says of itself what it has    *)
(* done so far, which only grows within a life and begins again in the     *)
(* next.                                                                   *)
(*                                                                         *)
(* What the observer holds of the peer is written by hearing alone, and    *)
(* stands with the echo of the very datagram that carried it: the peer     *)
(* said it no earlier than the observer sent that stamp, so how old it is  *)
(* is told by the observer's own clock. Of what it hears, the later stands *)
(* (by life, then echo, then the peer's stamp), whatever order the         *)
(* datagrams come in.                                                      *)
(*                                                                         *)
(* The observer asks; with no answer it asks again, each time twice as     *)
(* long after as the time before, up to a longest wait (Longest). An ask   *)
(* is answered by a datagram that echoes it or a later stamp. The run of   *)
(* asks without an answer ends when the latest of them is answered, not    *)
(* before. Asked and not answered for the timeout, the peer is taken as    *)
(* absent: that is of the path between the two, and of the observer's own  *)
(* asks.                                                                   *)
(*                                                                         *)
(* An absence comes of asking, and so does its end: so the observer goes   *)
(* round, and asks the peer at least once every POLL, whatever came of the *)
(* ask before: answered, or not and the peer taken as absent.              *)
(*                                                                         *)
(* Time is the observer's clock. A datagram is on its way D ticks at most, *)
(* or it is late, which is counted as a fault; one may be lost, which is   *)
(* not: the asks said again are there for that.                            *)
(*                                                                         *)
(* Whose each piece of state is:                                           *)
(*   the world's: up, life, done, there (the path to the peer), back       *)
(*   the peer's: seen (the observer's latest stamp it heard), count        *)
(*   the observer's clock: now, sent (it sent a datagram this tick)        *)
(*   the observer's record of the peer: said                               *)
(*   the observer's asking of the peer: asked, latest, tries               *)
(* snap, hard and the counts are history, for the properties.              *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    T,        \* the observer's clock runs to T
    D,        \* a datagram is on its way D ticks at most, unless it is late
    F,        \* the timeout: asked and not answered this long, the peer is taken as absent
    R,        \* an ask not answered is said again R ticks after, then twice as long after each time (Longest at most)
    POLL,     \* the round: the peer is asked no later than POLL ticks after it was asked last (T: there is no round)
    STEPS,    \* the peer does at most STEPS things a life
    LOSSES,   \* at most LOSSES datagrams are lost
    LATES,    \* at most LATES datagrams are late
    CUTS,     \* at most CUTS times a path is cut, one way
    STOPS,    \* whether the peer may stop
    RESTARTS  \* at most RESTARTS times the peer starts again, in its next life

NONE == [life |-> 0, echo |-> 0, count |-> 0, done |-> 0]

VARIABLES
    up, life, done, there, back,
    seen, count,
    now, sent,
    said,
    asked, latest, tries,
    toPeer,     \* on their way to the peer: [stamp, by]
    toMe,       \* on their way to the observer: [life, count, echo, done, by]
    snap,       \* snap[t]: the peer's life and what it had done when the observer sent stamp t
    hard,       \* since the earliest ask not answered: the peer was down, a path was cut, or a datagram was late
    losses, lates, cuts, restarts

world == <<up, life, done, there, back>>
peer == <<seen, count>>
clock == <<now, sent>>
record == said
asking == <<asked, latest, tries>>
flight == <<toPeer, toMe>>
counts == <<losses, lates, cuts, restarts>>
vars == <<world, peer, clock, record, asking, flight, snap, hard, counts>>

\* 2 to the k, as far as it matters (a timeout at most)
Twice(k) == IF k = 0 THEN 1 ELSE IF k = 1 THEN 2 ELSE IF k = 2 THEN 4 ELSE 8
Min(a, b) == IF a < b THEN a ELSE b
\* The longest an ask not answered waits to be said again: so that with LOSSES datagrams lost in a row there is still
\* an ask that is answered within the timeout of the earliest one (an answer takes 2 D). Not the timeout itself: an
\* interval that long, and one datagram lost makes the peer absent
Longest == (F - 2 * D) \div (LOSSES + 1)
\* how long after the latest ask the next one is due: twice as long each time, Longest at most
Interval == Min(R * Twice(tries), Longest)
ASSUME R <= Longest /\ D <= POLL

\* what the observer holds of the peer is no older than F: fresh
Fresh == said # NONE /\ now - said.echo <= F
\* asked, and not answered for the timeout: absent
Absent == asked # 0 /\ now - asked > F
\* an ask is due: by the round, whatever came of the one before; or not answered, and the peer not taken as absent, by
\* the wait before it is said again
Due == now - latest >= POLL \/ (asked # 0 /\ ~Absent /\ now - latest >= Interval)

\* a later statement: by life, then by the echo it came with, then by the peer's own stamp
Later(a, b) ==
    \/ a.life > b.life
    \/ a.life = b.life /\ a.echo > b.echo
    \/ a.life = b.life /\ a.echo = b.echo /\ a.count > b.count

Init ==
    /\ up = TRUE /\ life = 1 /\ done = 0 /\ there = TRUE /\ back = TRUE
    /\ seen = 0 /\ count = 0
    /\ now = 1 /\ sent = FALSE
    /\ said = NONE
    /\ asked = 0 /\ latest = 0 /\ tries = 0
    /\ toPeer = {} /\ toMe = {}
    /\ snap = [t \in 1 .. T |-> [life |-> 0, done |-> 0]]
    /\ hard = FALSE
    /\ losses = 0 /\ lates = 0 /\ cuts = 0 /\ restarts = 0

-----------------------------------------------------------------------------
(* The observer                                                            *)

\* The observer asks the peer, with this tick's stamp: a new ask, or the one not answered said again once its wait is
\* over. It may ask at any such time (it wants something of the peer); it has to when an ask is due (Tick).
\* (An ask over a cut path, or to a peer that is down, goes nowhere)
Ask ==
    /\ ~sent
    /\ asked = 0 \/ now - latest >= Interval \/ Due
    /\ toPeer' = IF there /\ up THEN toPeer \cup {[stamp |-> now, by |-> now + D]} ELSE toPeer
    /\ snap' = [snap EXCEPT ![now] = [life |-> life, done |-> done]]
    /\ asked' = IF asked = 0 THEN now ELSE asked
    /\ tries' = IF asked = 0 THEN 0 ELSE tries + 1
    /\ latest' = now
    /\ hard' = IF asked = 0 THEN ~(there /\ up) ELSE (hard \/ ~(there /\ up))
    /\ sent' = TRUE
    /\ UNCHANGED <<world, peer, now, record, toMe, counts>>

\* A datagram of the peer's comes. What it says stands if it is later than what stood. It answers the asks it
\* echoes: the run of asks ends if the latest of them is among those; else the earliest not answered is the latest
\* (those between are not told apart), and the run goes on as it was
Hears(d) ==
    /\ d \in toMe
    /\ toMe' = toMe \ {d}
    /\ LET this == [life |-> d.life, echo |-> d.echo, count |-> d.count, done |-> d.done]
       IN said' = IF Later(this, said) THEN this ELSE said
    /\ IF asked # 0 /\ d.echo >= asked
       THEN IF d.echo >= latest
            THEN asked' = 0 /\ tries' = 0 /\ hard' = FALSE
            ELSE asked' = latest /\ UNCHANGED <<tries, hard>>
       ELSE UNCHANGED <<asked, tries, hard>>
    /\ UNCHANGED <<world, peer, clock, latest, toPeer, snap, counts>>

\* The observer's clock goes on: but not past a datagram's time on its way (it has come, or is late, or is lost), and
\* not past the time an ask is due: what is due is done at its time, whatever else comes in or does not (without that,
\* one datagram lost would make the peer absent)
Tick ==
    /\ now < T
    /\ \A m \in toPeer : m.by > now
    /\ \A d \in toMe : d.by > now
    /\ ~Due
    /\ now' = now + 1
    /\ sent' = FALSE
    /\ UNCHANGED <<world, peer, record, asking, flight, snap, hard, counts>>

-----------------------------------------------------------------------------
(* The peer                                                                *)

\* a datagram of the observer's comes to the peer, which answers: its stamp, the latest of the observer's it heard,
\* what it has done
PeerHears(m) ==
    /\ m \in toPeer
    /\ toPeer' = toPeer \ {m}
    /\ LET s == IF m.stamp > seen THEN m.stamp ELSE seen
       IN /\ seen' = s
          /\ count' = count + 1
          /\ toMe' = IF back THEN toMe \cup {[life |-> life, count |-> count + 1, echo |-> s, done |-> done, by |-> now + D]}
                     ELSE toMe
          /\ hard' = (hard \/ ~back)
    /\ UNCHANGED <<world, clock, record, asking, snap, counts>>

\* the peer does something more
Does ==
    /\ up /\ done < STEPS
    /\ done' = done + 1
    /\ UNCHANGED <<up, life, there, back, peer, clock, record, asking, flight, snap, hard, counts>>

-----------------------------------------------------------------------------
(* The world                                                               *)

\* the peer stops: what is on its way to it is lost with it; what it said before is still on its way
Stop ==
    /\ STOPS /\ up
    /\ up' = FALSE /\ toPeer' = {} /\ hard' = TRUE
    /\ UNCHANGED <<life, done, there, back, peer, clock, record, asking, toMe, snap, counts>>

\* the peer starts again, having stopped a while or not: its next life, nothing done, nothing heard. What was on its way
\* to it is lost with the life before
Restart ==
    /\ restarts < RESTARTS
    /\ up' = TRUE /\ life' = life + 1 /\ done' = 0 /\ seen' = 0 /\ count' = 0
    /\ toPeer' = {}
    /\ restarts' = restarts + 1
    /\ hard' = TRUE
    /\ UNCHANGED <<there, back, clock, record, asking, toMe, snap, losses, lates, cuts>>

\* a path is cut, one way, and what is on it is lost; or it is whole again
CutThere ==
    /\ cuts < CUTS /\ there
    /\ there' = FALSE /\ toPeer' = {} /\ cuts' = cuts + 1 /\ hard' = TRUE
    /\ UNCHANGED <<up, life, done, back, peer, clock, record, asking, toMe, snap, losses, lates, restarts>>
CutBack ==
    /\ cuts < CUTS /\ back
    /\ back' = FALSE /\ toMe' = {} /\ cuts' = cuts + 1 /\ hard' = TRUE
    /\ UNCHANGED <<up, life, done, there, peer, clock, record, asking, toPeer, snap, losses, lates, restarts>>
Heal ==
    /\ ~there \/ ~back
    /\ there' = TRUE /\ back' = TRUE
    /\ UNCHANGED <<up, life, done, peer, clock, record, asking, flight, snap, hard, counts>>

\* a datagram is lost (the asks said again are there for that: no fault is counted)
Lost ==
    /\ losses < LOSSES
    /\ \/ \E m \in toPeer : toPeer' = toPeer \ {m} /\ UNCHANGED toMe
       \/ \E d \in toMe : toMe' = toMe \ {d} /\ UNCHANGED toPeer
    /\ losses' = losses + 1
    /\ UNCHANGED <<world, peer, clock, record, asking, snap, hard, lates, cuts, restarts>>

\* a datagram is late: on its way longer than D
Late ==
    /\ lates < LATES
    /\ \/ \E m \in toPeer : m.by <= now /\ toPeer' = (toPeer \ {m}) \cup {[m EXCEPT !.by = now + 1]} /\ UNCHANGED toMe
       \/ \E d \in toMe : d.by <= now /\ toMe' = (toMe \ {d}) \cup {[d EXCEPT !.by = now + 1]} /\ UNCHANGED toPeer
    /\ lates' = lates + 1
    /\ hard' = TRUE
    /\ UNCHANGED <<world, peer, clock, record, asking, snap, losses, cuts, restarts>>

Next ==
    \/ Ask \/ Tick \/ Does \/ Stop \/ Restart \/ CutThere \/ CutBack \/ Heal \/ Lost \/ Late
    \/ \E d \in toMe : Hears(d)
    \/ \E m \in toPeer : PeerHears(m)

Spec == Init /\ [][Next]_vars

\* The clock goes on, an ask that is due is sent, and a datagram that is neither lost nor cut off comes. Of the world
\* nothing is asked: a peer that stopped need not start again, nor a path that is cut be whole again
Fairness ==
    /\ WF_vars(Tick) /\ WF_vars(Ask /\ Due)
    /\ WF_vars(\E d \in toMe : Hears(d)) /\ WF_vars(\E m \in toPeer : PeerHears(m))
FairSpec == Spec /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

\* Truth, in three parts.
\* What the observer holds of the peer, the peer said: in that life it had done as much, and has done no less since
SaidTrue == said # NONE => (said.life <= life /\ (said.life = life => said.done <= done))
\* ... no earlier than the observer sent the stamp it echoes: the peer had done no less than it had then
NotEarlier == (said # NONE /\ said.echo # 0 /\ snap[said.echo].life = said.life) => said.done >= snap[said.echo].done
\* ... and a later statement stands, never an earlier one again
LaterStands == [][said' = said \/ Later(said', said)]_vars

\* Absent, by its own asking alone, in three parts.
\* The peer is taken as absent only when something befell it or the path since the observer asked: it was down or in
\* another life, a path was cut, a datagram was late. Datagrams lost, as many as LOSSES, do not make it absent: the ask
\* is said again in time
NoFalseAbsence == Absent => hard

\* The other two are of what comes in the end. The clock ends at T, so each is said of a time with enough of the clock
\* left, and so says how long it takes at most (no datagram being late).
\* A peer that stopped is taken as absent, unless it starts again: the last ask it can have answered was sent before it
\* stopped, the next one POLL after that at the latest, and that one is not answered for the timeout
JudgedWithin == POLL + F + 1
StoppedIsAbsent == (~up /\ now + JudgedWithin <= T) ~> (Absent \/ up)
\* A peer taken as absent that is up and within reach is heard again, unless it goes out of reach first: it is asked
\* every POLL still, and one of LOSSES + 1 asks and its answer come through
HeardWithin == (LOSSES + 1) * POLL + 2 * D
WithinReach == up /\ there /\ back
HeardAgain == (Absent /\ WithinReach /\ now + HeardWithin <= T) ~> ((Fresh /\ ~Absent) \/ ~WithinReach)
=============================================================================
