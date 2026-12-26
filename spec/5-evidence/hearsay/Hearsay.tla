------------------------------- MODULE Hearsay -------------------------------
(***************************************************************************)
(* How long ago a node was last known to be alive, passed on by others:    *)
(* how every node comes to take a stopped one as absent without asking it, *)
(* and an up one never.                                                    *)
(*                                                                         *)
(* Each node keeps, of every other, how long ago it was last known to be   *)
(* alive. Two nodes that meet exchange what they keep, and each takes the  *)
(* less of the two. Once it comes to F, the node is taken as absent. There *)
(* is one node looked at here, node 0 (the subject); the others keep its   *)
(* age. What a node says of itself is 0.                                   *)
(*                                                                         *)
(* An age passed on may be too old, never too young: a stopped node whose  *)
(* age is made younger by each meeting would be up for ever. So:           *)
(*                                                                         *)
(*   - What is heard is dated by the hearer's own clock: a datagram counts *)
(*     only with the echo of a stamp of the hearer's. An age of `a` in a   *)
(*     datagram that echoes the hearer's stamp s was so after s, and is    *)
(*     kept as (now - s) + a. However long the datagram was on its way,    *)
(*     that is not too young, and nobody need know how long it was. So a   *)
(*     meeting is three datagrams: an ask; an answer, that echoes the ask  *)
(*     and carries what the asked one keeps; a reply, that echoes the      *)
(*     answer and carries what the asker keeps.                            *)
(*   - An age goes into a datagram in whole units, rounded up.             *)
(*   - A node that started again and heard nothing yet says that it does   *)
(*     not know, and that is not compared.                                 *)
(*                                                                         *)
(* Ages grow old together at a node that hears nobody, and then it is the  *)
(* one cut off, not the others that are gone. So a node takes another as   *)
(* absent only while it hears somebody, and not before it did so for F:    *)
(* counted from the first word that echoes a stamp of its own since it     *)
(* started, or since more than SILENCE ticks went by without one. Whose    *)
(* word it is does not matter: the requester's counts, who may be the only *)
(* one left to hear, and speaks least often: SILENCE is no less than the   *)
(* time between two of its words. That is asked only when a node judges:   *)
(* it changes no age, and no other node is told of it.                     *)
(*                                                                         *)
(* Time is in ticks, all clocks together (a clock's drift within F is      *)
(* nothing). That an up node is never taken as absent stands on a premise  *)
(* of the network's (TIMELY): every node meets the next in a fixed order   *)
(* each tick, and a datagram takes at most D ticks, but for a bounded      *)
(* number lost; so a word goes round to all in less than F. (The subject   *)
(* begins no meeting then: what it says comes to the others the later.)    *)
(* With it nobody may hear anybody for a while, at most PARTS times, for   *)
(* however long.                                                           *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,        \* the nodes: 0 is the subject, 1 .. N - 1 keep its age
    F,        \* the timeout, in ticks
    UNIT,     \* the ticks in a unit of the ages a datagram carries
    SILENCE,  \* a node that heard no word for more than SILENCE ticks hears nobody
    TIMELY,   \* the network's premise holds (else a datagram takes any time, and any number are lost)
    D,        \* with it, a datagram takes at most D ticks
    LOSSES,   \* ... and at most LOSSES are lost
    PARTS,    \* ... and at most PARTS times nobody hears anybody, the requester neither, until they are joined again
    TALKED,   \* ... and the requester has a word with each of these nodes ...
    TALK,     \* ... at least every TALK ticks
    W,        \* ... so that a node that can hear somebody does within W ticks
    NOPATH,   \* the pairs of nodes no datagram passes between: a * N + b for the pair a < b
    MSGS,     \* without it, at most MSGS meetings go on at once (so that the world is small)
    STOPS,    \* the subject stops at most STOPS times (and may start again)
    RESTARTS  \* the others start again at most RESTARTS times in all

ASSUME TIMELY \/ (PARTS = 0 /\ TALKED = {})

VARIABLES
    up,       \* the subject runs
    dead,     \* ticks since it last ran (0: it runs)
    age,      \* age[m]: how long ago m knows it was alive; UNKNOWN: m heard nothing since it started
    since,    \* since[m]: ticks since m began to hear others, never more than SILENCE ticks between two words; UNKNOWN:
              \* it hears nobody
    quiet,    \* quiet[m]: ticks since the last word it heard (0 while it hears nobody)
    spoke,    \* spoke[m]: ticks since the requester had a word with m (TALKED)
    net,      \* net[a][b]: the datagram on its way in the meeting a began with b: [k, t, u, c, way]. k: "none", "ask",
              \* "answer", "reply". t: ticks since the stamp it echoes, the hearer's (an ask echoes none: since its
              \* own). u: ticks since its own stamp. c: the subject's age as it says it. way: ticks on its way (TIMELY)
    turn,     \* turn[a]: whom a meets next (TIMELY)
    met,      \* met[a]: a began its meeting this tick (TIMELY)
    parted,   \* nobody hears anybody (TIMELY)
    able,     \* able[m] (a record, where the subject may stop): ticks since m could last hear nobody, as it did not run
              \* or all were parted
    stops, restarts, losses, parts

vars == <<up, dead, age, since, quiet, spoke, net, turn, met, parted, able, stops, restarts, losses, parts>>
hearing == <<age, since, quiet>>
faults == <<stops, restarts, losses, parts>>

Nodes == 0 .. N - 1
Judges == 1 .. N - 1
UNKNOWN == -1
NOTHING == [k |-> "none", t |-> 0, u |-> 0, c |-> 0, way |-> 0]
Least(a, b) == IF a < b THEN a ELSE b
After(a, b) == IF (b + 1) % N = a THEN (b + 2) % N ELSE (b + 1) % N
Runs(x) == x # 0 \/ up
Path(a, b) == ~parted /\ (IF a < b THEN a * N + b ELSE b * N + a) \notin NOPATH
Meetings == Cardinality({p \in Nodes \X Nodes : net[p[1]][p[2]].k # "none"})
Older(n) == Least(F, n + 1)

-----------------------------------------------------------------------------
(* The rules                                                               *)

\* rule: an age goes into a datagram in whole units, rounded up
Carried(a) == Least(F, ((a + UNIT - 1) \div UNIT) * UNIT)
\* rule: a node that does not know says so
CarriedUnknown == UNKNOWN
\* rule: what a datagram says was so no earlier than the hearer's stamp it echoes: `t` ticks ago
Dated(t) == t
Says(x) == IF x = 0 THEN 0 ELSE IF age[x] = UNKNOWN THEN CarriedUnknown ELSE Carried(age[x])
\* m heard age c in a datagram that echoes its stamp of t ticks ago
Kept(m, t, c) == IF c = UNKNOWN THEN age[m]
                 ELSE LET a == Least(F, Dated(t) + c) IN IF age[m] = UNKNOWN THEN a ELSE Least(age[m], a)

\* rule: a node that started hears nobody yet
AtStart == UNKNOWN
\* rule: nor does one that heard no word for more than SILENCE ticks, who began to hear others x ticks ago
AfterQuiet(x) == UNKNOWN
\* rule: the requester's word is one
RequesterHeard == TRUE
\* rule: m takes the subject as absent only while it hears somebody, and has for F: when it knows of no word of the
\* subject's by then, or of none within F
Absent(m) == since[m] # UNKNOWN /\ since[m] >= F /\ (age[m] = UNKNOWN \/ age[m] >= F)

\* x hears a datagram that echoes its stamp of t ticks ago and says age c
Hears(x, t, c) ==
    IF x = 0 THEN UNCHANGED hearing
    ELSE /\ age' = [age EXCEPT ![x] = Kept(x, t, c)]
         /\ since' = [since EXCEPT ![x] = IF @ = UNKNOWN THEN 0 ELSE @]
         /\ quiet' = [quiet EXCEPT ![x] = 0]

-----------------------------------------------------------------------------
Init ==
    /\ up = TRUE /\ dead = 0
    /\ age = [m \in Judges |-> UNKNOWN] /\ since = [m \in Judges |-> AtStart] /\ quiet = [m \in Judges |-> 0]
    /\ spoke = [m \in Judges |-> 0]
    /\ net = [a \in Nodes |-> [b \in Nodes |-> NOTHING]]
    /\ turn = [a \in Nodes |-> After(a, a)] /\ met = [a \in Nodes |-> FALSE]
    /\ parted = FALSE /\ able = [m \in Judges |-> 0]
    /\ stops = 0 /\ restarts = 0 /\ losses = 0 /\ parts = 0

\* a begins a meeting with b (one with a node that does not run, or that no path leads to, comes to nothing)
Meet(a, b) ==
    /\ a # b /\ Runs(a)
    /\ IF TIMELY THEN a # 0 /\ ~met[a] /\ b = turn[a] /\ net[a][b].k \in {"none", "reply"}
                 ELSE net[a][b].k = "none" /\ Meetings < MSGS
    /\ net' = [net EXCEPT ![a][b] = IF Runs(b) /\ Path(a, b) THEN [NOTHING EXCEPT !.k = "ask"] ELSE NOTHING]
    /\ IF TIMELY THEN met' = [met EXCEPT ![a] = TRUE] /\ turn' = [turn EXCEPT ![a] = After(a, b)]
                 ELSE UNCHANGED <<met, turn>>
    /\ UNCHANGED <<up, dead, hearing, spoke, parted, able, faults>>

\* a datagram of the meeting a began with b comes: the ask to b, which answers; the answer to a, which replies; the
\* reply to b
Arrives(a, b) ==
    LET d == net[a][b] IN
    /\ d.k # "none"
    /\ \/ /\ d.k = "ask" /\ Runs(b)
          /\ net' = [net EXCEPT ![a][b] = [k |-> "answer", t |-> d.t, u |-> 0, c |-> Says(b), way |-> 0]]
          /\ UNCHANGED hearing
       \/ /\ d.k = "answer" /\ Runs(a)
          /\ Hears(a, d.t, d.c)
          /\ net' = [net EXCEPT ![a][b] = [k |-> "reply", t |-> d.u, u |-> 0, c |-> Says(a)', way |-> 0]]
       \/ /\ d.k = "reply" /\ Runs(b)
          /\ Hears(b, d.t, d.c)
          /\ net' = [net EXCEPT ![a][b] = NOTHING]
    /\ UNCHANGED <<up, dead, spoke, turn, met, parted, able, faults>>

Lost(a, b) ==
    /\ net[a][b].k # "none" /\ (TIMELY => losses < LOSSES)
    /\ net' = [net EXCEPT ![a][b] = NOTHING]
    /\ losses' = IF TIMELY THEN losses + 1 ELSE losses
    /\ UNCHANGED <<up, dead, hearing, spoke, turn, met, parted, able, stops, restarts, parts>>

\* a tick goes by. (With the premise, not before every node began its meeting and what is due has come.) The requester
\* has had a word with the nodes of `words` in it: any it talks to, and each it had none with for TALK ticks
Tick == \E words \in SUBSET (IF parted THEN {} ELSE TALKED) :
    LET told(m) == m \in words /\ RequesterHeard
        heard(m) == IF since[m] = UNKNOWN THEN IF told(m) THEN 0 ELSE UNKNOWN
                    ELSE IF told(m) \/ quiet[m] < SILENCE THEN Older(since[m]) ELSE AfterQuiet(Older(since[m]))
    IN
    /\ \A m \in TALKED : ~parted /\ spoke[m] + 1 >= TALK => m \in words
    /\ spoke' = [m \in Judges |-> IF m \notin TALKED \/ parted \/ m \in words THEN 0 ELSE spoke[m] + 1]
    /\ TIMELY => /\ \A a \in Judges : met[a]
                 /\ \A a, b \in Nodes : net[a][b].k # "none" => net[a][b].way < D
    /\ dead' = IF up THEN 0 ELSE Older(dead)
    /\ age' = [m \in Judges |-> IF age[m] = UNKNOWN THEN UNKNOWN ELSE Older(age[m])]
    /\ since' = [m \in Judges |-> heard(m)]
    /\ quiet' = [m \in Judges |-> IF told(m) \/ heard(m) = UNKNOWN THEN 0 ELSE Least(SILENCE, quiet[m] + 1)]
    /\ net' = [a \in Nodes |-> [b \in Nodes |->
                  LET d == net[a][b] IN
                  IF d.k = "none" THEN d
                  ELSE [d EXCEPT !.t = Older(@), !.u = IF d.k = "answer" THEN Older(@) ELSE 0,
                                 !.way = IF TIMELY THEN @ + 1 ELSE 0]]]
    /\ met' = [a \in Nodes |-> FALSE]
    /\ able' = IF STOPS = 0 THEN able ELSE [m \in Judges |-> IF parted THEN 0 ELSE Least(F + W, able[m] + 1)]
    /\ UNCHANGED <<up, turn, parted, faults>>

-----------------------------------------------------------------------------
\* the subject stops, and what it said is on its way still; or starts again
Stop ==
    /\ up /\ stops < STOPS
    /\ up' = FALSE /\ stops' = stops + 1
    /\ UNCHANGED <<dead, hearing, spoke, net, turn, met, parted, able, restarts, losses, parts>>
Start ==
    /\ ~up
    /\ up' = TRUE /\ dead' = 0
    /\ net' = [a \in Nodes |-> [b \in Nodes |-> IF a = 0 THEN NOTHING ELSE net[a][b]]]
    /\ UNCHANGED <<hearing, spoke, turn, met, parted, able, faults>>

\* another node starts again: it knows nothing, goes round the others from the first on, and a datagram that echoes a
\* stamp of its life before is nothing to it
Restart(m) ==
    /\ restarts < RESTARTS
    /\ age' = [age EXCEPT ![m] = UNKNOWN] /\ since' = [since EXCEPT ![m] = AtStart] /\ quiet' = [quiet EXCEPT ![m] = 0]
    /\ net' = [a \in Nodes |-> [b \in Nodes |-> IF a = m \/ (b = m /\ net[a][b].k = "reply") THEN NOTHING
                                                ELSE net[a][b]]]
    /\ turn' = [turn EXCEPT ![m] = After(m, m)]
    /\ able' = [able EXCEPT ![m] = 0]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<up, dead, spoke, met, parted, stops, losses, parts>>

\* nobody hears anybody, and what was on its way is lost; or they are joined again
Part ==
    /\ ~parted /\ parts < PARTS
    /\ parted' = TRUE /\ parts' = parts + 1
    /\ net' = [a \in Nodes |-> [b \in Nodes |-> NOTHING]]
    /\ able' = [m \in Judges |-> 0]
    /\ UNCHANGED <<up, dead, hearing, spoke, turn, met, stops, restarts, losses>>
Join ==
    /\ parted
    /\ parted' = FALSE
    /\ UNCHANGED <<up, dead, hearing, spoke, net, turn, met, able, faults>>

Next ==
    \/ \E a, b \in Nodes : Meet(a, b) \/ Arrives(a, b) \/ Lost(a, b)
    \/ Tick \/ Stop \/ Start \/ Part \/ Join \/ \E m \in Judges : Restart(m)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ up \in BOOLEAN /\ dead \in 0 .. F /\ (up => dead = 0)
    /\ age \in [Judges -> 0 .. F \cup {UNKNOWN}]
    /\ since \in [Judges -> 0 .. F \cup {UNKNOWN}] /\ quiet \in [Judges -> 0 .. SILENCE]
    /\ spoke \in [Judges -> 0 .. TALK]
    /\ parted \in BOOLEAN /\ able \in [Judges -> 0 .. F + W]
    /\ \A a, b \in Nodes : net[a][b] \in [k : {"none", "ask", "answer", "reply"}, t : 0 .. F, u : 0 .. F,
                                          c : 0 .. F \cup {UNKNOWN}, way : 0 .. D]

\* no node knows the subject to have been alive later than it was
NeverYounger == \A m \in Judges : age[m] # UNKNOWN => age[m] >= dead
\* a node that stopped is taken as absent by every node F after, at the most: by one that began to hear others since,
\* F after that. With the premise that is so of every node that could hear somebody for F and W: that a node hears nobody
\* is no way out
StoppedIsAbsent ==
    dead >= F => \A m \in Judges :
        (since[m] # UNKNOWN /\ since[m] >= F) \/ (TIMELY /\ able[m] >= F + W) => Absent(m)
\* a node that is up is taken as absent by none (with the premise)
UpIsNotAbsent == up /\ stops = 0 => \A m \in Judges : ~Absent(m)

=============================================================================
