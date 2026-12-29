-------------------------------- MODULE Fetch ---------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - the candidates are asked in turn, round and round, and nobody's         *)
(*   answer ends it: "I do not hold it" is for now alone                     *)
(* - a node that says it holds the value and provides nothing is moved to    *)
(*   the end of the round, told by two of its answers far enough apart       *)
(* - one that does not answer is passed over, a bounded number of rounds     *)
(* - an answer says what the node holds now, and how much of the value's     *)
(*   class is queued before it; what is asked later never comes before       *)
(*   what was asked sooner; of the classes, the higher is sent first         *)
(* In worlds of: one fetcher, one value of two pieces, two or three nodes    *)
(* that may hold it; one each of a kill, a cut, a lost datagram, a node      *)
(* taken as failed by mistake, a node that comes to hold the value or drops  *)
(* it, one that withholds it.                                                *)
(* Checked: eleven worlds to the end, the largest of 16,466,700 distinct     *)
(* states; 15 broken rules and two broken premises, each caught. All of it   *)
(* takes about 2 hours on eight CPUs, four at a time (../../expected.tsv).   *)
(*                                                                           *)
(* How a node takes a value of another, by datagrams. The models of the      *)
(* decisions have none: there a step is enabled once a running node holds    *)
(* its input. This module checks what that takes for granted, for one value  *)
(* and one node that lacks it (the fetcher): a value a running node within   *)
(* reach goes on holding is taken.                                           *)
(*                                                                           *)
(* The candidates are the nodes the layout names for the value, those of the *)
(* shard that produces it and of the shards that use it (a node comes to     *)
(* hold a value by producing it, or by taking it for its own step), and      *)
(* those the roster has hold it off the layout (a node moved to another      *)
(* shard keeps what it produced).                                            *)
(*                                                                           *)
(* A node answers one of three: it does not hold the value; it holds it, and *)
(* so much is queued before it on its uplink; it holds it and is sending it. *)
(* It answers by what it holds, not by what its record says: a record may    *)
(* say less (what a node took of another is not in it). The value is of      *)
(* several pieces, and whoever provides a piece, it is the value's: pieces   *)
(* of several nodes make it up.                                              *)
(*                                                                           *)
(* Whom the fetcher asks, by the protocol's core, with no optimization:      *)
(* - a candidate that answers and said it holds the value; the one asked     *)
(*   last, as long as it is such a one: a value comes of one node            *)
(* - with none, a node that answered that it does not hold the value, and    *)
(*   said since in a word of its own that it holds it: "I do not hold it" is *)
(*   for now alone                                                           *)
(* - with none, the next candidate in turn (Search), one that does not       *)
(*   answer passed over a bounded number of rounds                           *)
(*                                                                           *)
(* When it switches. A node that says in two answers that it holds the       *)
(* value, and between the two provided no piece of it and said no less       *)
(* queued before it, is stalled: it goes to the end of the round, whatever   *)
(* it says in a word of its own, and the next is asked. So the fetcher holds *)
(* to no node: one may answer, say it holds the value, and not provide it    *)
(* (it never sends, or what it sends never gets through). And it switches    *)
(* from no node that provides: one whose queue goes down is stayed with.     *)
(*                                                                           *)
(* Asking again and switching are two things, each with a time of its own.   *)
(* The fetcher asks again as often as it likes: an ask makes up for a        *)
(* datagram lost. Two answers are compared only if they were given far       *)
(* enough apart; one too soon after the answer it would be compared with     *)
(* says nothing. This stands on a premise of the device's, which no rule     *)
(* here makes: far enough apart is longer than a datagram of the value's     *)
(* class takes on the node's uplink, so between two answers of a node that   *)
(* sends, its queue went down or a piece came.                               *)
(*                                                                           *)
(* A piece on its way comes to the fetcher whatever its node says after it:  *)
(* what that node says later takes the place of what it said, not of what it *)
(* provided. The words that a node is sending and the piece after them are   *)
(* two datagrams of the protocol; here they come together, or are lost       *)
(* together, and two answers are compared as the second is heard. One lost   *)
(* without the other, and answers compared only when the fetcher is to ask   *)
(* again, which is the rule, are ../storage-reads's: where nothing is lost   *)
(* it makes no difference.                                                   *)
(*                                                                           *)
(* What a node says of itself in the roster is the truth as it is said, and  *)
(* the latest stands (a datagram's stamp orders them), so its entry is       *)
(* modelled as the node's state at some time before: no datagram is modelled *)
(* for it (../roster/). Between the fetcher and a node the asks and the      *)
(* answers are datagrams: a path may be cut (both ways: the fetcher takes a  *)
(* node as answering by the echo of its own datagrams), and on a path that   *)
(* is not cut a bounded number are lost.                                     *)
(*                                                                           *)
(* An uplink sends by classes: what a step waits for first, what is asked    *)
(* for many at once (a shard's weights, the values a log is to be filled     *)
(* with) only when none of that waits, and within a class in the order       *)
(* asked. So of a value of a lower class, things of a higher class may come  *)
(* to be queued before it at any time, and what is queued before it may      *)
(* grow; of the highest class, nothing comes before it anew. What a node     *)
(* says is queued before the value is what is queued before it of its own    *)
(* class, which only goes down; the fetcher switches as above by that count. *)
(* That stands on two premises: (a) the higher class is bounded, so the      *)
(* lower one is sent in the end (a step's values are so many, and the uplink *)
(* sends a step's in less than a step's time); and (b) of two answers        *)
(* compared, the node's uplink sent one thing of the value's class in        *)
(* between (or it is the value's round), the higher class sent first.        *)
(*                                                                           *)
(* The premise is the paths': a cut heals (Fairness). It is the one place    *)
(* that says datagrams between two nodes that are running get through in the *)
(* end; a world where a path stays cut is not one the protocol is said to    *)
(* finish in.                                                                *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Search, FetchGuarantee

CONSTANTS
    LayoutNodes,          \* those of them the layout names for the value (the nodes of the shards that produce it or
                          \* use it): the fetcher's candidates from the start
    PieceCount,           \* the value's pieces
    MaxKills,             \* at most MaxKills of them are killed
    MaxCuts,              \* at most MaxCuts times the path between the fetcher and one of them is cut
    MaxMisjudgements,     \* at most MaxMisjudgements times one that is running is taken as failed
    MaxHoldingChanges,    \* at most MaxHoldingChanges times one comes to hold the value or drops it
    MaxLosses,            \* at most MaxLosses datagrams are lost on a path that is not cut
    MaxWithholds,         \* at most MaxWithholds of them come to withhold the value: running, answering, holding it,
                          \* and providing nothing
    MaxQueuedAhead,       \* at most so much is queued on a node's uplink before the fetcher's value, provided to others
                          \* first
    MaxHigherPriority,    \* 0: the value is of the highest class, nothing comes before it anew. Else it is of a lower
                          \* class, and at most MaxHigherPriority things of a higher class are queued before it on a
                          \* node's uplink: anew, at any time
    HigherPriorityRenews  \* how the higher class is bounded: FALSE, at most MaxHigherPriority come in all; TRUE, at
                          \* most MaxHigherPriority between two things of the value's class a node sends (a step's are
                          \* so many), for ever; a node that withholds the value sends what it has of the higher class,
                          \* for ever too
\* (and Search's: CandidateCount, the nodes that may hold the value, the fetcher not among them; MaxSkips)

ASSUME /\ LayoutNodes \subseteq 0 .. CandidateCount - 1 /\ PieceCount \in Nat \ {0}
       /\ {MaxKills, MaxCuts, MaxMisjudgements, MaxHoldingChanges, MaxLosses, MaxWithholds, MaxQueuedAhead,
           MaxHigherPriority} \subseteq Nat
       /\ HigherPriorityRenews \in BOOLEAN

Nodes == 0 .. CandidateCount - 1
None == -1

VARIABLES
    is_running,                  \* [x]: the node runs
    holds,                       \* [x]: it holds the value
    withholds,                   \* [x]: it says it holds the value and provides nothing of it, for good
    is_path_open,                \* [x]: datagrams pass between the fetcher and x
    queued_ahead,                \* [x]: what of the value's class is queued on x's uplink before the fetcher's value;
                                 \* who asks later queues behind it
    sent_since_compared,         \* [x]: x's uplink sent something of the value's class since the answer of x's the next
                                 \* is compared with, or nothing of its class was queued before it then
    higher_queued,               \* [x]: what of a higher class is queued on x's uplink (all of it before the fetcher's
                                 \* value)
    higher_since_sent,           \* [x]: how many of the higher class were queued on x's uplink since it last sent of
                                 \* the value's class
    sent_higher_since_compared,  \* [x]: x's uplink sent something of the higher class since that answer
    roster_holds,                \* [x]: x's entry of the roster: it holds the value
    declared_failed,             \* [x]: x is taken as failed
    known_holders,               \* the nodes off the layout that hold the value, as the fetcher's roster has it
    last_heard,                  \* [x]: what the fetcher heard x say last of the value: "none", "holds", "not-held";
                                 \* "spoke": in a word of its own, that it holds it (not asked since)
    is_stalled,                  \* [x]: x said it holds the value in its last two answers, and between them provided no
                                 \* piece of it and said no less queued before it
    heard_queued_ahead,          \* [x]: how much x said was queued before the value in its last answer, of the value's
                                 \* class (0: none, or not said)
    heard_higher_queued,         \* [x]: ... and of the higher class
    is_unresponsive,             \* [x]: asked, x has not answered for long
    awaiting_answer,             \* [x]: asked, and not answered since
    skipped_rounds,              \* [x]: the rounds x was passed over, running
    last_asked,                  \* the node the value was asked of last
    asks,                        \* the nodes an ask is on its way to
    answers,                     \* [x]: x's answer on its way: "none"; "holds": it is sending, a piece after it;
                                 \* "queued": it holds the value, so much queued before it; "not-held"; "stale": it says
                                 \* it is sending and nothing comes
    piece_in_flight,             \* [x]: a piece of x's is on its way, with that answer or with one whose place it took
    answer_queued_ahead,         \* [x]: how much that answer says is queued before the value, of the value's class
    answer_higher_queued,        \* [x]: ... and of the higher class
    answer_sent_higher,          \* [x]: whether it says x's uplink sent something of the higher class since the answer
                                 \* before
    is_comparable,               \* [x]: that answer was given far enough from the one it is compared with
    received_pieces,             \* the pieces the fetcher has
    needless_switch,             \* a ghost: the fetcher once moved to the end of the round a node that would provide it
                                 \* the value
    kills, cuts, misjudgements, holding_changes, losses, withheld, higher_arrived

\* the nodes' and the paths'; the nodes' uplinks'; what the rosters say
nodes == <<is_running, holds, withholds, is_path_open>>
uplinks == <<queued_ahead, sent_since_compared, higher_queued, higher_since_sent, sent_higher_since_compared>>
roster == <<roster_holds, declared_failed, known_holders>>
\* the fetcher's: what it heard of each; whom it asks next; what came of it
heard == <<last_heard, is_stalled, heard_queued_ahead, heard_higher_queued>>
search == <<is_unresponsive, awaiting_answer, skipped_rounds, last_asked>>
outcome == <<received_pieces, needless_switch>>
\* on their way: an answer, and what it says besides
answering == <<answers, piece_in_flight, is_comparable>>
answer_says == <<answer_queued_ahead, answer_higher_queued, answer_sent_higher>>
in_flight == <<asks, answering, answer_says>>
counts == <<kills, cuts, misjudgements, holding_changes, losses, withheld, higher_arrived>>
vars == <<nodes, uplinks, roster, heard, search, in_flight, outcome, counts>>

\* the fetcher has the value
HasValue == received_pieces = PieceCount
\* whom the fetcher may ask
Candidates == LayoutNodes \cup known_holders
\* ... and those of them taken to provide the value: one that answers, said it holds it and is not stalled
Providers == {x \in Candidates : last_heard[x] = "holds" /\ ~is_unresponsive[x] /\ ~is_stalled[x]}
\* rule: the candidates a round goes through: all of them, whatever they answered before
RoundCandidates == Candidates
\* rule: whose word of its own, that it holds the value, the fetcher goes by at once: one that answered that it does not
\* hold it ("not-held" is for now alone). Not one that said it holds it, which is asked on its answers, and of which one
\* that provided nothing (is_stalled) is passed by the round whatever it says. (Whom the fetcher asks first of those
\* that said nothing yet orders the asks alone: ../counterpart/)
HeedsAnnouncement(x) == last_heard[x] = "not-held"
\* ... and those it asks so, before the round: they said so, were not asked since, and answer (one asked that does not
\* answer is passed over as by the round: it may have been killed since it spoke)
AnnouncedHolders == {x \in Candidates : last_heard[x] = "spoke" /\ ~is_unresponsive[x]}
\* rule: what a node answers, by what it holds: it does not hold the value; it holds it, with so much queued before it;
\* it holds it and sends it
AnswerOf(x) ==
    IF ~holds[x] THEN "not-held" ELSE IF queued_ahead[x] > 0 \/ higher_queued[x] > 0 THEN "queued" ELSE "holds"
\* ... and what comes of it: a node that withholds the value says it is sending it and nothing comes (its queue does
\* not go down either)
AnswerSent(x) == IF AnswerOf(x) = "holds" /\ withholds[x] THEN "stale" ELSE AnswerOf(x)
\* rule: x's answer, after one that said it holds the value, shows it goes on to provide it: a piece comes, or it says
\* less queued before the value of the value's class (what is of a higher class is not counted: it may grow)
ShowsProgress(x) == piece_in_flight[x] \/ (answers[x] = "queued" /\ answer_queued_ahead[x] < heard_queued_ahead[x])
\* a node that would provide the fetcher the value, asked on: running, within reach, holding it and not withholding it
CanProvide(x) == is_running[x] /\ is_path_open[x] /\ holds[x] /\ ~withholds[x]
\* those the fetcher is to hear of: off the layout, and believed to hold the value
HoldersOffLayout == {x \in Nodes \ LayoutNodes : roster_holds[x] /\ ~declared_failed[x]}

Init ==
    /\ is_running = [x \in Nodes |-> TRUE]
    /\ holds \in [Nodes -> BOOLEAN]
    /\ withholds = [x \in Nodes |-> FALSE]
    /\ is_path_open = [x \in Nodes |-> TRUE]
    /\ queued_ahead \in {f \in [Nodes -> 0 .. MaxQueuedAhead] : \A x \in Nodes : ~holds[x] => f[x] = 0}
    /\ sent_since_compared = [x \in Nodes |-> TRUE]
    /\ higher_queued = [x \in Nodes |-> 0]
    /\ higher_since_sent = [x \in Nodes |-> 0]
    /\ sent_higher_since_compared = [x \in Nodes |-> FALSE]
    /\ roster_holds = holds      \* (it comes to be old as the nodes change and are killed)
    /\ declared_failed = [x \in Nodes |-> FALSE]
    /\ known_holders = {}
    /\ last_heard = [x \in Nodes |-> "none"]
    /\ is_stalled = [x \in Nodes |-> FALSE]
    /\ heard_queued_ahead = [x \in Nodes |-> 0]
    /\ heard_higher_queued = [x \in Nodes |-> 0]
    /\ is_unresponsive = [x \in Nodes |-> FALSE]
    /\ awaiting_answer = [x \in Nodes |-> FALSE]
    /\ skipped_rounds = [x \in Nodes |-> 0]
    /\ last_asked = None
    /\ asks = {}
    /\ answers = [x \in Nodes |-> "none"]
    /\ piece_in_flight = [x \in Nodes |-> FALSE]
    /\ answer_queued_ahead = [x \in Nodes |-> 0]
    /\ answer_higher_queued = [x \in Nodes |-> 0]
    /\ answer_sent_higher = [x \in Nodes |-> FALSE]
    /\ is_comparable = [x \in Nodes |-> TRUE]
    /\ received_pieces = 0
    /\ needless_switch = FALSE
    /\ kills = 0 /\ cuts = 0 /\ misjudgements = 0 /\ holding_changes = 0 /\ losses = 0 /\ withheld = 0
    /\ higher_arrived = 0

\* the fetcher asks x for the value: a provider, the one asked last while it is one; with no provider one that said in a
\* word of its own that it holds the value; with none the next in turn, a candidate that does not answer passed over
\* while it has been fewer than MaxSkips rounds. (An ask to a node that was killed, or over a cut path, is lost at once)
Ask(x) ==
    /\ x \in Candidates
    /\ IF Providers # {}
       THEN /\ x \in Providers /\ (last_asked \in Providers => x = last_asked)
            /\ skipped_rounds' = skipped_rounds
       ELSE IF AnnouncedHolders # {}
       THEN /\ x \in AnnouncedHolders
            /\ skipped_rounds' = skipped_rounds
       ELSE /\ x \in RoundCandidates /\ IsNextInRound(RoundCandidates, last_asked, x, is_unresponsive, skipped_rounds)
            /\ skipped_rounds' = SkipsAfterAsking(RoundCandidates, last_asked, x, skipped_rounds)
    /\ last_asked' = x
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = TRUE]
    /\ asks' = IF is_running[x] /\ is_path_open[x] THEN asks \cup {x} ELSE asks
    /\ UNCHANGED <<nodes, uplinks, roster, heard, is_unresponsive, answering, answer_says, outcome, counts>>

\* an answer's time goes by with none: x is taken as not answering (it may yet: the answer is slow)
Unanswered(x) ==
    /\ awaiting_answer[x] /\ ~is_unresponsive[x]
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<nodes, uplinks, roster, heard, awaiting_answer, skipped_rounds, last_asked, in_flight, outcome,
                   counts>>

\* the device's premise: two answers of a node's are far enough apart to be compared once the node's uplink sent
\* something of the value's class between them, what is of a higher class sent first, or nothing is queued before the
\* value any more (a node that withholds the value sends nothing of it, and time goes by all the same). It is the
\* fetcher's clock, taken at its soonest: later, no more is queued before the value.
\* (sent_since_compared[x] with nothing of the value's class queued at the answer before says nothing of the higher
\* class)
ComparisonGapPassed(x) ==
    (sent_since_compared[x] /\ (higher_queued[x] = 0 \/ answer_queued_ahead[x] > 0)) \/ withholds[x]

\* the answer the next is compared with is this one: it was compared, or there is none before it to compare it with (x
\* said nothing to the fetcher yet, or that it lacks the value)
BecomesComparedAnswer(x) == ComparisonGapPassed(x) \/ (last_heard[x] # "holds" /\ answers[x] \in {"none", "not-held"})

\* the ask comes to x, however soon after the one before; x answers, saying how much is queued before the value, of its
\* class and of a higher one. A piece that goes with the answer is of the value's class. (Of two answers on their way
\* the later stands; it is as far from the one compared with as the one whose place it takes, and a piece that went with
\* that one comes all the same)
AskArrives(x) ==
    /\ x \in asks
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = AnswerSent(x)]
    /\ piece_in_flight' = [piece_in_flight EXCEPT ![x] = @ \/ AnswerSent(x) = "holds"]
    /\ answer_queued_ahead' = [answer_queued_ahead EXCEPT ![x] = queued_ahead[x]]
    /\ answer_higher_queued' = [answer_higher_queued EXCEPT ![x] = higher_queued[x]]
    /\ answer_sent_higher' = [answer_sent_higher EXCEPT ![x] = sent_higher_since_compared[x]]
    /\ is_comparable' =
            [is_comparable EXCEPT ![x] = ComparisonGapPassed(x) \/ (answers[x] # "none" /\ is_comparable[x])]
    /\ sent_since_compared' = [sent_since_compared EXCEPT ![x] =
                                  IF BecomesComparedAnswer(x) THEN queued_ahead[x] = 0 ELSE sent_since_compared[x]]
    /\ sent_higher_since_compared' = [sent_higher_since_compared EXCEPT ![x] =
                                         IF BecomesComparedAnswer(x) THEN FALSE ELSE sent_higher_since_compared[x]]
    /\ higher_since_sent' = IF AnswerSent(x) = "holds" THEN [higher_since_sent EXCEPT ![x] = 0] ELSE higher_since_sent
    /\ UNCHANGED <<nodes, queued_ahead, higher_queued, roster, heard, search, outcome, counts>>

\* ... or is lost, one of the MaxLosses
AskLost(x) ==
    /\ x \in asks /\ losses < MaxLosses
    /\ asks' = asks \ {x}
    /\ losses' = losses + 1
    /\ UNCHANGED <<nodes, uplinks, roster, heard, search, answering, answer_says, outcome, kills, cuts, misjudgements,
                   holding_changes, withheld, higher_arrived>>

\* x's answer comes to the fetcher: what x said of the value, and the piece on its way if there is one. One that says it
\* holds the value, said so in the answer it is compared with too, and between the two provided nothing and said no less
\* queued before it of its class (ShowsProgress), is stalled: the fetcher moves it to the end of the round. One given
\* too soon after the answer it would be compared with is not compared, and that answer stands
AnswerArrives(x) ==
    /\ answers[x] # "none"
    /\ LET answer == answers[x]
           said_it_holds == last_heard[x] = "holds"
           too_soon == said_it_holds /\ answer \in {"queued", "stale"} /\ ~is_comparable[x]
           no_progress == said_it_holds /\ answer \in {"queued", "stale"} /\ is_comparable[x] /\ ~ShowsProgress(x)
       IN /\ last_heard' = [last_heard EXCEPT ![x] = IF answer = "not-held" THEN "not-held" ELSE "holds"]
          /\ is_stalled' = [is_stalled EXCEPT ![x] = IF too_soon THEN is_stalled[x] ELSE no_progress]
          /\ heard_queued_ahead' = [heard_queued_ahead EXCEPT ![x] =
                                       IF too_soon THEN heard_queued_ahead[x]
                                       ELSE IF answer = "queued" THEN answer_queued_ahead[x] ELSE 0]
          /\ heard_higher_queued' = [heard_higher_queued EXCEPT ![x] =
                                        IF too_soon THEN heard_higher_queued[x]
                                        ELSE IF answer = "queued" THEN answer_higher_queued[x] ELSE 0]
          /\ needless_switch' = (needless_switch \/ (no_progress /\ CanProvide(x)))
          /\ received_pieces' = IF piece_in_flight[x] THEN received_pieces + 1 ELSE received_pieces
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = FALSE]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = FALSE]
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece_in_flight' = [piece_in_flight EXCEPT ![x] = FALSE]
    /\ is_comparable' = [is_comparable EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<nodes, uplinks, roster, skipped_rounds, last_asked, asks, answer_says, counts>>

AnswerLost(x) ==
    /\ answers[x] # "none" /\ losses < MaxLosses
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece_in_flight' = [piece_in_flight EXCEPT ![x] = FALSE]
    /\ is_comparable' = [is_comparable EXCEPT ![x] = TRUE]
    /\ losses' = losses + 1
    /\ UNCHANGED <<nodes, uplinks, roster, heard, search, asks, answer_says, outcome, kills, cuts, misjudgements,
                   holding_changes, withheld, higher_arrived>>

\* x's entry is as x is now: what it holds, and that it is there
UpdateRosterEntry(x) ==
    /\ is_running[x] /\ (roster_holds[x] # holds[x] \/ declared_failed[x])
    /\ roster_holds' = [roster_holds EXCEPT ![x] = holds[x]]
    /\ declared_failed' = [declared_failed EXCEPT ![x] = FALSE]
    /\ UNCHANGED <<nodes, uplinks, known_holders, heard, search, in_flight, outcome, counts>>

\* x says in a word of its own (its record) that it holds the value, and the fetcher hears it. Nothing makes x say so: a
\* record may say less (what a node took of another is not in it), and the word may be lost
AnnounceHolding(x) ==
    /\ is_running[x] /\ is_path_open[x] /\ holds[x] /\ HeedsAnnouncement(x)
    /\ last_heard' = [last_heard EXCEPT ![x] = "spoke"]
    /\ UNCHANGED <<nodes, uplinks, roster, is_stalled, heard_queued_ahead, heard_higher_queued, search, in_flight,
                   outcome, counts>>

\* one that was killed is taken as failed, once its timeout has run out
DeclareFailed(x) ==
    /\ ~is_running[x] /\ ~declared_failed[x]
    /\ declared_failed' = [declared_failed EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<nodes, uplinks, roster_holds, known_holders, heard, search, in_flight, outcome, counts>>

\* ... or one that is running, by mistake (its datagrams were late)
Misjudge(x) ==
    /\ misjudgements < MaxMisjudgements /\ is_running[x] /\ ~declared_failed[x]
    /\ declared_failed' = [declared_failed EXCEPT ![x] = TRUE]
    /\ misjudgements' = misjudgements + 1
    /\ UNCHANGED <<nodes, uplinks, roster_holds, known_holders, heard, search, in_flight, outcome, kills, cuts,
                   holding_changes, losses, withheld, higher_arrived>>

\* the fetcher's roster comes to say who holds the value off the layout, as believed
LearnHolders ==
    /\ known_holders # HoldersOffLayout
    /\ known_holders' = HoldersOffLayout
    /\ UNCHANGED <<nodes, uplinks, roster_holds, declared_failed, heard, search, in_flight, outcome, counts>>

\* faults and the world. What is on its way to a node that is killed, or over a path that is cut, is lost with it
Kill(x) ==
    /\ kills < MaxKills /\ is_running[x]
    /\ is_running' = [is_running EXCEPT ![x] = FALSE]
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece_in_flight' = [piece_in_flight EXCEPT ![x] = FALSE]
    /\ is_comparable' = [is_comparable EXCEPT ![x] = TRUE]
    /\ kills' = kills + 1
    /\ UNCHANGED <<holds, withholds, is_path_open, uplinks, roster, heard, search, answer_says, outcome, cuts,
                   misjudgements, holding_changes, losses, withheld, higher_arrived>>

CutPath(x) ==
    /\ cuts < MaxCuts /\ is_path_open[x]
    /\ is_path_open' = [is_path_open EXCEPT ![x] = FALSE]
    /\ asks' = asks \ {x}
    /\ answers' = [answers EXCEPT ![x] = "none"]
    /\ piece_in_flight' = [piece_in_flight EXCEPT ![x] = FALSE]
    /\ is_comparable' = [is_comparable EXCEPT ![x] = TRUE]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<is_running, holds, withholds, uplinks, roster, heard, search, answer_says, outcome, kills,
                   misjudgements, holding_changes, losses, withheld, higher_arrived>>

Heal(x) ==
    /\ ~is_path_open[x]
    /\ is_path_open' = [is_path_open EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<is_running, holds, withholds, uplinks, roster, heard, search, in_flight, outcome, counts>>

\* rule: nothing of the value's class is queued anew before the value: who asks later queues behind it
QueuedAheadAfterSend(n) == n - 1
\* x's uplink sends something of the value's class queued before the fetcher's value, to another, once nothing of a
\* higher class is queued (a node that withholds the value sends nothing of its class)
SendQueued(x) ==
    /\ is_running[x] /\ ~withholds[x] /\ queued_ahead[x] > 0 /\ higher_queued[x] = 0
    /\ queued_ahead' = [queued_ahead EXCEPT ![x] = QueuedAheadAfterSend(@)]
    /\ sent_since_compared' = [sent_since_compared EXCEPT ![x] = TRUE]
    /\ higher_since_sent' = [higher_since_sent EXCEPT ![x] = 0]
    /\ UNCHANGED <<nodes, higher_queued, sent_higher_since_compared, roster, heard, search, in_flight, outcome,
                   counts>>

\* x's uplink sends something of a higher class (a node that withholds the value sends this all the same)
SendHigherPriority(x) ==
    /\ is_running[x] /\ higher_queued[x] > 0
    /\ higher_queued' = [higher_queued EXCEPT ![x] = @ - 1]
    /\ sent_higher_since_compared' = [sent_higher_since_compared EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<nodes, queued_ahead, sent_since_compared, higher_since_sent, roster, heard, search, in_flight,
                   outcome, counts>>

\* the premise that bounds the higher class: at most MaxHigherPriority come in all, or (HigherPriorityRenews) between
\* two things of the value's class the node sends; a node that withholds the value, which sends nothing of its class,
\* goes on sending the higher class for ever
HigherPriorityBounded(x) == IF HigherPriorityRenews THEN withholds[x] \/ higher_since_sent[x] < MaxHigherPriority
                            ELSE higher_arrived < MaxHigherPriority

\* something of a higher class comes to be queued on x's uplink, before the fetcher's value (a value of the highest
\* class, MaxHigherPriority = 0, has nothing come before it)
HigherPriorityArrives(x) ==
    /\ is_running[x] /\ holds[x] /\ higher_queued[x] < MaxHigherPriority /\ HigherPriorityBounded(x)
    /\ higher_queued' = [higher_queued EXCEPT ![x] = @ + 1]
    /\ higher_since_sent' = [higher_since_sent EXCEPT ![x] = IF @ < MaxHigherPriority THEN @ + 1 ELSE @]
    /\ higher_arrived' = IF HigherPriorityRenews \/ higher_arrived = MaxHigherPriority THEN higher_arrived
                         ELSE higher_arrived + 1
    /\ UNCHANGED <<nodes, queued_ahead, sent_since_compared, sent_higher_since_compared, roster, heard, search,
                   in_flight, outcome, kills, cuts, misjudgements, holding_changes, losses, withheld>>

\* x comes to hold the value (it produces it, or takes it), or drops it (it is kept no more)
ChangeHolding(x) ==
    /\ holding_changes < MaxHoldingChanges /\ is_running[x]
    /\ holds' = [holds EXCEPT ![x] = ~holds[x]]
    /\ holding_changes' = holding_changes + 1
    /\ UNCHANGED <<is_running, withholds, is_path_open, uplinks, roster, heard, search, in_flight, outcome, kills, cuts,
                   misjudgements, losses, withheld, higher_arrived>>

\* x, up and holding the value, comes to withhold it for good: it goes on answering, and says it holds the value (its
\* record says so), and provides nothing of it: it never sends, or what it sends never gets through
Withhold(x) ==
    /\ withheld < MaxWithholds /\ is_running[x] /\ holds[x] /\ ~withholds[x]
    /\ withholds' = [withholds EXCEPT ![x] = TRUE]
    /\ withheld' = withheld + 1
    /\ UNCHANGED <<is_running, holds, is_path_open, uplinks, roster, heard, search, in_flight, outcome, kills, cuts,
                   misjudgements, holding_changes, losses, higher_arrived>>

\* (until the fetcher has the value: what happens after is nothing of this module's)
Next ==
    /\ ~HasValue
    /\ \/ \E x \in Nodes : Ask(x) \/ Unanswered(x) \/ AskArrives(x) \/ AskLost(x) \/ AnswerArrives(x) \/ AnswerLost(x)
       \/ \E x \in Nodes : UpdateRosterEntry(x) \/ DeclareFailed(x) \/ Misjudge(x) \/ AnnounceHolding(x)
       \/ LearnHolders
       \/ \E x \in Nodes : Kill(x) \/ CutPath(x) \/ Heal(x) \/ ChangeHolding(x) \/ Withhold(x) \/ SendQueued(x)
       \/ \E x \in Nodes : SendHigherPriority(x) \/ HigherPriorityArrives(x)

\* the protocol's own acts are taken when they can be; a datagram on its way arrives unless it is lost; a cut heals;
\* an uplink that has something queued sends it
Fairness ==
    /\ WF_vars(\E x \in Nodes : Ask(x))
    /\ \A x \in Nodes : WF_vars(Unanswered(x)) /\ WF_vars(AskArrives(x)) /\ WF_vars(AnswerArrives(x))
    /\ \A x \in Nodes : WF_vars(UpdateRosterEntry(x)) /\ WF_vars(DeclareFailed(x))
    /\ WF_vars(LearnHolders)
    /\ \A x \in Nodes : WF_vars(Heal(x)) /\ WF_vars(SendQueued(x)) /\ WF_vars(SendHigherPriority(x))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_running \in [Nodes -> BOOLEAN] /\ holds \in [Nodes -> BOOLEAN] /\ is_path_open \in [Nodes -> BOOLEAN]
    /\ withholds \in [Nodes -> BOOLEAN] /\ withheld \in 0 .. MaxWithholds
    /\ roster_holds \in [Nodes -> BOOLEAN] /\ declared_failed \in [Nodes -> BOOLEAN]
    /\ known_holders \subseteq Nodes \ LayoutNodes
    /\ last_heard \in [Nodes -> {"none", "holds", "not-held", "spoke"}] /\ is_stalled \in [Nodes -> BOOLEAN]
    /\ is_unresponsive \in [Nodes -> BOOLEAN] /\ awaiting_answer \in [Nodes -> BOOLEAN]
    /\ skipped_rounds \in [Nodes -> 0 .. MaxSkips]
    /\ last_asked \in Nodes \cup {None}
    /\ asks \subseteq {x \in Nodes : is_running[x] /\ is_path_open[x]}
    /\ answers \in [Nodes -> {"none", "holds", "queued", "not-held", "stale"}]
    /\ \A x \in Nodes : answers[x] # "none" => is_running[x] /\ is_path_open[x]
    /\ received_pieces \in 0 .. PieceCount
    /\ queued_ahead \in [Nodes -> 0 .. MaxQueuedAhead] /\ sent_since_compared \in [Nodes -> BOOLEAN]
    /\ heard_queued_ahead \in [Nodes -> 0 .. MaxQueuedAhead] /\ answer_queued_ahead \in [Nodes -> 0 .. MaxQueuedAhead]
    /\ needless_switch \in BOOLEAN
    /\ higher_queued \in [Nodes -> 0 .. MaxHigherPriority] /\ higher_since_sent \in [Nodes -> 0 .. MaxHigherPriority]
    /\ sent_higher_since_compared \in [Nodes -> BOOLEAN]
    /\ heard_higher_queued \in [Nodes -> 0 .. MaxHigherPriority]
    /\ answer_higher_queued \in [Nodes -> 0 .. MaxHigherPriority] /\ answer_sent_higher \in [Nodes -> BOOLEAN]
    /\ higher_arrived \in 0 .. MaxHigherPriority
    /\ is_comparable \in [Nodes -> BOOLEAN] /\ \A x \in Nodes : answers[x] = "none" => is_comparable[x]
    /\ piece_in_flight \in [Nodes -> BOOLEAN]
    /\ \A x \in Nodes : /\ answers[x] = "holds" => piece_in_flight[x]
                        /\ piece_in_flight[x] => answers[x] # "none" /\ is_comparable[x]
    /\ kills \in 0 .. MaxKills /\ cuts \in 0 .. MaxCuts /\ misjudgements \in 0 .. MaxMisjudgements
    /\ holding_changes \in 0 .. MaxHoldingChanges /\ losses \in 0 .. MaxLosses

\* a value a running node within reach goes on holding, and provides, is taken, whatever a node that withholds it says
Fetched == FetchedWhenHeld(\E x \in Nodes : CanProvide(x), HasValue)

\* the fetcher moves no node that would provide it the value to the end of the round: one whose queue goes down, or that
\* sends it, is asked on. Switching from such a node is what the asks cost: the next candidates are asked, each queues
\* the ask too, and the value may come of several at once
NoNeedlessSwitch == ~needless_switch

=============================================================================
