----------------------------- MODULE NodeLiveness -----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - how long ago a node was last known to be alive may be told too old      *)
(*   and never too young: only what answers one's own word counts, ages      *)
(*   are rounded up, and "not known" is not a number                         *)
(* - there is one timeout, and a node judges only while it hears somebody    *)
(* In worlds of: one node looked at and up to two others that keep its       *)
(* age, or a requester; a timeout of up to nine ticks; up to two kills,      *)
(* one restart, one lost datagram, one time apart.                           *)
(* Checked: seven worlds to the end, the largest of 15,499,395 distinct      *)
(* states; six broken rules and four broken premises, each caught. All of    *)
(* it takes about 4 minutes on eight CPUs, four at a time                    *)
(* (../../expected.tsv).                                                     *)
(*                                                                           *)
(* How long ago a node was last known to be alive, passed on by others: how  *)
(* every node comes to take a killed one as failed without asking it, and    *)
(* an up one never.                                                          *)
(*                                                                           *)
(* Each node keeps, of every other, how long ago it was last known to be     *)
(* alive. Two nodes that gossip exchange what they keep, and each takes the  *)
(* less of the two. Once it comes to FailureTimeout, the node is taken as    *)
(* failed. There is one node looked at here, node 0 (the subject); the       *)
(* others keep its age. What a node says of itself is 0.                     *)
(*                                                                           *)
(* An age passed on may be too old, never too young: a killed node whose     *)
(* age is made younger by each gossip would count as running for ever. So:   *)
(*                                                                           *)
(*   - What is heard is dated by the hearer's own clock: a datagram counts   *)
(*     only with the echo of a stamp of the hearer's. An age of `a` in a     *)
(*     datagram that echoes the hearer's stamp s was so after s, and is      *)
(*     kept as (now - s) + a. However long the datagram was on its way,      *)
(*     that is not too young, and nobody need know how long it was. So a     *)
(*     gossip is three datagrams: an ask; an answer, that echoes the ask     *)
(*     and carries what the asked one keeps; a reply, that echoes the        *)
(*     answer and carries what the asker keeps.                              *)
(*   - An age goes into a datagram in whole units, rounded up.               *)
(*   - A node that restarted and heard nothing yet says that it does         *)
(*     not know, and that is not compared.                                   *)
(*                                                                           *)
(* Ages grow old together at a node that hears nobody, and then it is the    *)
(* one cut off, not the others that are gone. So a node takes another as     *)
(* failed only while it hears somebody, and not before it did so for         *)
(* FailureTimeout: counted from the first word that echoes a stamp of its    *)
(* own since it started, or since more than IsolatedAfter ticks went by      *)
(* without one. Whose word it is does not matter: the requester's counts,    *)
(* who may be the only one left to hear, and speaks least often:             *)
(* IsolatedAfter is no less than the time between two of its words. That is  *)
(* asked only when a node judges: it changes no age, and no other node is    *)
(* told of it.                                                               *)
(*                                                                           *)
(* Time is in ticks, all clocks together (a clock's drift within             *)
(* FailureTimeout is nothing). That a running node is never taken as failed  *)
(* stands on a premise of the network's (NetworkIsTimely): every node        *)
(* gossips with the next in a fixed order each tick, and a datagram takes at *)
(* most MaxTransit ticks, but for a bounded number lost; so a word goes      *)
(* round to all in less than FailureTimeout. (The subject begins no gossip   *)
(* then: what it says comes to the others the later.) With it nobody may     *)
(* hear anybody for a while, at most MaxCuts times, for however long.        *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Numbers

CONSTANTS
    N,                   \* the nodes: 0 is the subject, 1 .. N - 1 keep its age
    FailureTimeout,      \* the timeout, in ticks
    AgeUnit,             \* the ticks in a unit of the ages a datagram carries
    IsolatedAfter,       \* a node that heard no word for more than IsolatedAfter ticks hears nobody
    NetworkIsTimely,     \* the network's premise holds (else a datagram takes any time, and any number are lost)
    MaxTransit,          \* with it, a datagram takes at most MaxTransit ticks
    MaxLosses,           \* ... and at most MaxLosses are lost
    MaxCuts,             \* ... and at most MaxCuts times nobody hears anybody, the requester neither, until they
                         \* are joined again
    RequesterTalksTo,    \* ... and the requester has a word with each of these nodes ...
    RequesterTalkTicks,  \* ... at least every RequesterTalkTicks ticks
    HearsWithin,         \* ... so that a node that can hear somebody does within HearsWithin ticks
    BlockedPairs,        \* the pairs of nodes no datagram passes between: a * N + b for the pair a < b
    MaxGossips,          \* without it, at most MaxGossips gossips go on at once (so that the world is small)
    MaxKills,            \* the subject is killed at most MaxKills times (and may restart)
    MaxRestarts          \* the others restart at most MaxRestarts times in all

ASSUME /\ N \in Nat /\ N >= 2
       /\ {FailureTimeout, AgeUnit, IsolatedAfter, RequesterTalkTicks, MaxGossips} \subseteq Nat \ {0}
       /\ {MaxTransit, MaxLosses, MaxCuts, HearsWithin, MaxKills, MaxRestarts} \subseteq Nat
       /\ RequesterTalksTo \subseteq 1 .. N - 1 /\ BlockedPairs \subseteq {a * N + b : a, b \in 0 .. N - 1}
       /\ NetworkIsTimely \in BOOLEAN /\ (NetworkIsTimely \/ (MaxCuts = 0 /\ RequesterTalksTo = {}))

VARIABLES
    is_running,             \* the subject runs
    ticks_since_alive,      \* ticks since it last ran (0: it runs)
    last_alive_age,         \* [m]: how long ago m knows it was alive; Unknown: m heard nothing since it started
    connected_since,        \* [m]: ticks since m began to hear others, never more than IsolatedAfter ticks between two
                            \* words; Unknown: it hears nobody
    ticks_since_heard,      \* [m]: ticks since the last word it heard (0 while it hears nobody)
    ticks_since_requester,  \* [m]: ticks since the requester had a word with m (RequesterTalksTo)
    in_flight,              \* [a][b]: the datagram on its way in the gossip a began with b. kind: "none", "ask",
                            \* "answer", "reply". echo_age: ticks since the stamp it echoes, the hearer's (an ask echoes
                            \* none: since its own). own_age: ticks since its own stamp. subject_age: the subject's age
                            \* as it says it. transit: ticks on its way (NetworkIsTimely)
    next_partner,           \* [a]: whom a gossips with next (NetworkIsTimely)
    has_started_gossip,     \* [a]: a began its gossip this tick (NetworkIsTimely)
    is_cut,                 \* nobody hears anybody (NetworkIsTimely)
    ticks_able_to_hear,     \* a record, where the subject may be killed, [m]: ticks since m could last hear nobody, as
                            \* it did not run or all were parted
    kills, restarts, losses, cuts

subject == <<is_running, ticks_since_alive>>
hearing == <<last_alive_age, connected_since, ticks_since_heard>>
round == <<next_partner, has_started_gossip>>
counts == <<kills, restarts, losses, cuts>>
vars == <<subject, hearing, ticks_since_requester, in_flight, round, is_cut, ticks_able_to_hear, counts>>

Nodes == 0 .. N - 1
Observers == 1 .. N - 1
Unknown == -1
NoDatagram == [kind |-> "none", echo_age |-> 0, own_age |-> 0, subject_age |-> 0, transit |-> 0]
IsRunning(x) == x # 0 \/ is_running
CanReach(a, b) == ~is_cut /\ (IF a < b THEN a * N + b ELSE b * N + a) \notin BlockedPairs
GossipCount == Cardinality({p \in Nodes \X Nodes : in_flight[p[1]][p[2]].kind # "none"})
Aged(n) == Min(FailureTimeout, n + 1)

-----------------------------------------------------------------------------
(* The rules                                                                 *)

\* rule: an age goes into a datagram in whole units, rounded up
AgeInDatagram(a) == Min(FailureTimeout, ((a + AgeUnit - 1) \div AgeUnit) * AgeUnit)
\* rule: a node that does not know says so
UnknownInDatagram == Unknown
\* rule: what a datagram says was so no earlier than the hearer's stamp it echoes: `t` ticks ago
DatedBack(t) == t
SaidAge(x) ==
    IF x = 0 THEN 0 ELSE IF last_alive_age[x] = Unknown THEN UnknownInDatagram ELSE AgeInDatagram(last_alive_age[x])
\* the age m keeps once it heard age c in a datagram that echoes its stamp of t ticks ago
AgeAfterHearing(m, t, c) == IF c = Unknown THEN last_alive_age[m]
                            ELSE LET a == Min(FailureTimeout, DatedBack(t) + c)
                                 IN IF last_alive_age[m] = Unknown THEN a ELSE Min(last_alive_age[m], a)

\* rule: a node that started hears nobody yet
ConnectedAtStart == Unknown
\* rule: nor does one that heard no word for more than IsolatedAfter ticks, though it began to hear others x ticks ago
ConnectedAfterIsolation(x) == Unknown
\* rule: the requester's word is one
RequesterCounts == TRUE
\* rule: m takes the subject as failed only while it hears somebody, and has for FailureTimeout: when it knows of no
\* word of the subject's by then, or of none within FailureTimeout
IsFailed(m) == connected_since[m] # Unknown /\ connected_since[m] >= FailureTimeout
               /\ (last_alive_age[m] = Unknown \/ last_alive_age[m] >= FailureTimeout)

\* x hears a datagram that echoes its stamp of t ticks ago and says age c
HearDatagram(x, t, c) ==
    IF x = 0 THEN UNCHANGED hearing
    ELSE /\ last_alive_age' = [last_alive_age EXCEPT ![x] = AgeAfterHearing(x, t, c)]
         /\ connected_since' = [connected_since EXCEPT ![x] = IF @ = Unknown THEN 0 ELSE @]
         /\ ticks_since_heard' = [ticks_since_heard EXCEPT ![x] = 0]

-----------------------------------------------------------------------------
Init ==
    /\ is_running = TRUE /\ ticks_since_alive = 0
    /\ last_alive_age = [m \in Observers |-> Unknown] /\ connected_since = [m \in Observers |-> ConnectedAtStart]
    /\ ticks_since_heard = [m \in Observers |-> 0]
    /\ ticks_since_requester = [m \in Observers |-> 0]
    /\ in_flight = [a \in Nodes |-> [b \in Nodes |-> NoDatagram]]
    /\ next_partner = [a \in Nodes |-> NextInRingExcept(N, a, a)] /\ has_started_gossip = [a \in Nodes |-> FALSE]
    /\ is_cut = FALSE /\ ticks_able_to_hear = [m \in Observers |-> 0]
    /\ kills = 0 /\ restarts = 0 /\ losses = 0 /\ cuts = 0

\* a begins a gossip with b (one with a node that does not run, or that no path leads to, comes to nothing)
StartGossip(a, b) ==
    /\ a # b /\ IsRunning(a)
    /\ IF NetworkIsTimely THEN a # 0 /\ ~has_started_gossip[a]
                               /\ b = next_partner[a] /\ in_flight[a][b].kind \in {"none", "reply"}
                          ELSE in_flight[a][b].kind = "none" /\ GossipCount < MaxGossips
    /\ in_flight' = [in_flight EXCEPT ![a][b] = IF IsRunning(b) /\ CanReach(a, b)
                                                THEN [NoDatagram EXCEPT !.kind = "ask"] ELSE NoDatagram]
    /\ IF NetworkIsTimely THEN has_started_gossip' = [has_started_gossip EXCEPT ![a] = TRUE]
                               /\ next_partner' = [next_partner EXCEPT ![a] = NextInRingExcept(N, a, b)]
                          ELSE UNCHANGED round
    /\ UNCHANGED <<subject, hearing, ticks_since_requester, is_cut, ticks_able_to_hear, counts>>

\* a datagram of the gossip a began with b comes: the ask to b, which answers; the answer to a, which replies; the
\* reply to b
DatagramArrives(a, b) ==
    LET d == in_flight[a][b] IN
    /\ d.kind # "none"
    /\ \/ /\ d.kind = "ask" /\ IsRunning(b)
          /\ in_flight' = [in_flight EXCEPT ![a][b] = [kind |-> "answer", echo_age |-> d.echo_age, own_age |-> 0,
                                                       subject_age |-> SaidAge(b), transit |-> 0]]
          /\ UNCHANGED hearing
       \/ /\ d.kind = "answer" /\ IsRunning(a)
          /\ HearDatagram(a, d.echo_age, d.subject_age)
          /\ in_flight' = [in_flight EXCEPT ![a][b] = [kind |-> "reply", echo_age |-> d.own_age, own_age |-> 0,
                                                       subject_age |-> SaidAge(a)', transit |-> 0]]
       \/ /\ d.kind = "reply" /\ IsRunning(b)
          /\ HearDatagram(b, d.echo_age, d.subject_age)
          /\ in_flight' = [in_flight EXCEPT ![a][b] = NoDatagram]
    /\ UNCHANGED <<subject, ticks_since_requester, round, is_cut, ticks_able_to_hear, counts>>

DatagramLost(a, b) ==
    /\ in_flight[a][b].kind # "none" /\ (NetworkIsTimely => losses < MaxLosses)
    /\ in_flight' = [in_flight EXCEPT ![a][b] = NoDatagram]
    /\ losses' = IF NetworkIsTimely THEN losses + 1 ELSE losses
    /\ UNCHANGED <<subject, hearing, ticks_since_requester, round, is_cut, ticks_able_to_hear, kills, restarts,
                   cuts>>

\* a tick goes by. (With the premise, not before every node began its gossip and what is due has come.) The requester
\* has had a word with the nodes of `words` in it: any it talks to, and each it had none with for RequesterTalkTicks
\* ticks
ClockTicks == \E words \in SUBSET (IF is_cut THEN {} ELSE RequesterTalksTo) :
    LET told(m) == m \in words /\ RequesterCounts
        heard(m) == IF connected_since[m] = Unknown THEN IF told(m) THEN 0 ELSE Unknown
                    ELSE IF told(m) \/ ticks_since_heard[m] < IsolatedAfter THEN Aged(connected_since[m])
                         ELSE ConnectedAfterIsolation(Aged(connected_since[m]))
    IN
    /\ \A m \in RequesterTalksTo : ~is_cut /\ ticks_since_requester[m] + 1 >= RequesterTalkTicks => m \in words
    /\ ticks_since_requester' = [m \in Observers |-> IF m \notin RequesterTalksTo \/ is_cut \/ m \in words
                                                     THEN 0 ELSE ticks_since_requester[m] + 1]
    /\ NetworkIsTimely => /\ \A a \in Observers : has_started_gossip[a]
                          /\ \A a, b \in Nodes : in_flight[a][b].kind # "none" => in_flight[a][b].transit < MaxTransit
    /\ ticks_since_alive' = IF is_running THEN 0 ELSE Aged(ticks_since_alive)
    /\ last_alive_age' = [m \in Observers |-> IF last_alive_age[m] = Unknown THEN Unknown ELSE Aged(last_alive_age[m])]
    /\ connected_since' = [m \in Observers |-> heard(m)]
    /\ ticks_since_heard' = [m \in Observers |-> IF told(m) \/ heard(m) = Unknown THEN 0
                                           ELSE Min(IsolatedAfter, ticks_since_heard[m] + 1)]
    /\ in_flight' = [a \in Nodes |-> [b \in Nodes |->
                        LET d == in_flight[a][b] IN
                        IF d.kind = "none" THEN d
                        ELSE [d EXCEPT !.echo_age = Aged(@), !.own_age = IF d.kind = "answer" THEN Aged(@) ELSE 0,
                                       !.transit = IF NetworkIsTimely THEN @ + 1 ELSE 0]]]
    /\ has_started_gossip' = [a \in Nodes |-> FALSE]
    /\ ticks_able_to_hear' = IF MaxKills = 0 THEN ticks_able_to_hear
                             ELSE [m \in Observers |->
                                      IF is_cut THEN 0
                                      ELSE Min(FailureTimeout + HearsWithin, ticks_able_to_hear[m] + 1)]
    /\ UNCHANGED <<is_running, next_partner, is_cut, counts>>

-----------------------------------------------------------------------------
\* the subject is killed, and what it said is on its way still; or restarts
Kill ==
    /\ is_running /\ kills < MaxKills
    /\ is_running' = FALSE /\ kills' = kills + 1
    /\ UNCHANGED <<ticks_since_alive, hearing, ticks_since_requester, in_flight, round, is_cut,
                   ticks_able_to_hear, restarts, losses, cuts>>
Restart ==
    /\ ~is_running
    /\ is_running' = TRUE /\ ticks_since_alive' = 0
    /\ in_flight' = [a \in Nodes |-> [b \in Nodes |-> IF a = 0 THEN NoDatagram ELSE in_flight[a][b]]]
    /\ UNCHANGED <<hearing, ticks_since_requester, round, is_cut, ticks_able_to_hear, counts>>

\* another node restarts: it knows nothing, goes round the others from the first on, and a datagram that echoes a
\* stamp from before that is nothing to it
RestartObserver(m) ==
    /\ restarts < MaxRestarts
    /\ last_alive_age' = [last_alive_age EXCEPT ![m] = Unknown]
    /\ connected_since' = [connected_since EXCEPT ![m] = ConnectedAtStart]
    /\ ticks_since_heard' = [ticks_since_heard EXCEPT ![m] = 0]
    /\ in_flight' = [a \in Nodes |-> [b \in Nodes |-> IF a = m \/ (b = m /\ in_flight[a][b].kind = "reply")
                                                      THEN NoDatagram
                                                      ELSE in_flight[a][b]]]
    /\ next_partner' = [next_partner EXCEPT ![m] = NextInRingExcept(N, m, m)]
    /\ ticks_able_to_hear' = [ticks_able_to_hear EXCEPT ![m] = 0]
    /\ restarts' = restarts + 1
    /\ UNCHANGED <<subject, ticks_since_requester, has_started_gossip, is_cut, kills, losses, cuts>>

\* nobody hears anybody, and what was on its way is lost; or they are joined again
Cut ==
    /\ ~is_cut /\ cuts < MaxCuts
    /\ is_cut' = TRUE /\ cuts' = cuts + 1
    /\ in_flight' = [a \in Nodes |-> [b \in Nodes |-> NoDatagram]]
    /\ ticks_able_to_hear' = [m \in Observers |-> 0]
    /\ UNCHANGED <<subject, hearing, ticks_since_requester, round, kills, restarts, losses>>
Rejoin ==
    /\ is_cut
    /\ is_cut' = FALSE
    /\ UNCHANGED <<subject, hearing, ticks_since_requester, in_flight, round, ticks_able_to_hear, counts>>

Next ==
    \/ \E a, b \in Nodes : StartGossip(a, b) \/ DatagramArrives(a, b) \/ DatagramLost(a, b)
    \/ ClockTicks \/ Kill \/ Restart \/ Cut \/ Rejoin \/ \E m \in Observers : RestartObserver(m)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_running \in BOOLEAN /\ ticks_since_alive \in 0 .. FailureTimeout /\ (is_running => ticks_since_alive = 0)
    /\ last_alive_age \in [Observers -> 0 .. FailureTimeout \cup {Unknown}]
    /\ connected_since \in [Observers -> 0 .. FailureTimeout \cup {Unknown}]
    /\ ticks_since_heard \in [Observers -> 0 .. IsolatedAfter]
    /\ ticks_since_requester \in [Observers -> 0 .. RequesterTalkTicks]
    /\ is_cut \in BOOLEAN /\ ticks_able_to_hear \in [Observers -> 0 .. FailureTimeout + HearsWithin]
    /\ \A a, b \in Nodes : in_flight[a][b] \in [kind : {"none", "ask", "answer", "reply"},
                                                echo_age : 0 .. FailureTimeout, own_age : 0 .. FailureTimeout,
                                                subject_age : 0 .. FailureTimeout \cup {Unknown},
                                                transit : 0 .. MaxTransit]
    /\ next_partner \in [Nodes -> Nodes] /\ has_started_gossip \in [Nodes -> BOOLEAN]
    /\ kills \in 0 .. MaxKills /\ restarts \in 0 .. MaxRestarts /\ losses \in 0 .. MaxLosses
    /\ cuts \in 0 .. MaxCuts

\* no node knows the subject to have been alive later than it was
AgeNeverTooYoung == \A m \in Observers : last_alive_age[m] # Unknown => last_alive_age[m] >= ticks_since_alive
\* a node that was killed is taken as failed by every node FailureTimeout after, at the most: by one that began to hear
\* others since,
\* FailureTimeout after that. With the premise that is so of every node that could hear somebody for FailureTimeout and
\* HearsWithin: that a node hears nobody is no way out
KilledIsFailed ==
    ticks_since_alive >= FailureTimeout => \A m \in Observers :
        (connected_since[m] # Unknown /\ connected_since[m] >= FailureTimeout)
        \/ (NetworkIsTimely /\ ticks_able_to_hear[m] >= FailureTimeout + HearsWithin) => IsFailed(m)
\* a node that is running is taken as failed by none (with the premise)
RunningIsNotFailed == is_running /\ kills = 0 => \A m \in Observers : ~IsFailed(m)

=============================================================================
