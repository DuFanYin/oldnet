--------------------------- MODULE EvidenceBroken ---------------------------
(***************************************************************************)
(* Evidence's broken variants: a configuration of this directory swaps one *)
(* in ("Op <- Other"). Each must fail the property its configuration names. *)
(***************************************************************************)
EXTENDS Evidence

\* what came last stands, whatever it is later or earlier than
HearsByArrival(d) ==
    /\ d \in toMe
    /\ toMe' = toMe \ {d}
    /\ said' = [life |-> d.life, echo |-> d.echo, count |-> d.count, done |-> d.done]
    /\ echo' = IF d.echo > echo THEN d.echo ELSE echo
    /\ IF asked # 0 /\ d.echo >= asked
       THEN IF d.echo >= latest
            THEN asked' = 0 /\ tries' = 0 /\ asks' = 0 /\ hard' = FALSE
            ELSE asked' = latest /\ UNCHANGED <<tries, asks, hard>>
       ELSE UNCHANGED <<asked, tries, asks, hard>>
    /\ UNCHANGED <<world, peer, clock, latest, toPeer, snap, counts>>

\* the longest wait before an ask is said again is the timeout itself: with two datagrams lost in a row, the ask said
\* again comes after the timeout
LongestIsTimeout == F

\* the clock goes on past the time an ask is due to be said again: nothing makes the observer say it then
TickNotHeld ==
    /\ now < T
    /\ \A m \in toPeer : m.by > now
    /\ \A d \in toMe : d.by > now
    /\ now' = now + 1
    /\ sent' = FALSE
    /\ UNCHANGED <<world, peer, record, asking, flight, snap, hard, asks, counts>>

\* the peer says it has done more than it has
PeerSaysMore(m) ==
    /\ m \in toPeer
    /\ toPeer' = toPeer \ {m}
    /\ LET s == IF m.stamp > seen THEN m.stamp ELSE seen
       IN /\ seen' = s
          /\ count' = count + 1
          /\ toMe' = IF back THEN toMe \cup {[life |-> life, count |-> count + 1, echo |-> s, done |-> done + 1, by |-> now + D]}
                     ELSE toMe
          /\ hard' = (hard \/ ~back)
    /\ UNCHANGED <<world, clock, record, asking, snap, asks, counts>>

\* the peer echoes a stamp later than any it heard
PeerEchoesAhead(m) ==
    /\ m \in toPeer
    /\ toPeer' = toPeer \ {m}
    /\ LET s == IF m.stamp > seen THEN m.stamp ELSE seen
       IN /\ seen' = s
          /\ count' = count + 1
          /\ toMe' = IF back THEN toMe \cup {[life |-> life, count |-> count + 1, echo |-> IF s < T THEN s + 1 ELSE s, done |-> done, by |-> now + D]}
                     ELSE toMe
          /\ hard' = (hard \/ ~back)
    /\ UNCHANGED <<world, clock, record, asking, snap, asks, counts>>
=============================================================================
