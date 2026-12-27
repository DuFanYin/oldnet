---------------------------- MODULE OnDemandValues ----------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - a value made only when it is asked for: the node that can make it       *)
(*   begins as it is asked, says that it is making it, keeps the ask and     *)
(*   gives the value once it is made                                         *)
(* - what it needs for that it asks of who asked                             *)
(* In worlds of: one or two nodes that make the value and one or two that    *)
(* take it; one stop or restart, up to two datagrams lost, one node that     *)
(* withholds the value.                                                      *)
(* Checked: nine worlds to the end, the largest of 2,742,015 distinct        *)
(* states; nine broken rules and two broken premises, each caught. All of    *)
(* it takes about 12 minutes on eight CPUs, four at a time                   *)
(* (../../expected.tsv).                                                     *)
(*                                                                           *)
(* How a node takes a value that is made only when it is asked for: the      *)
(* partial sum of the head, which a node of another stage makes from what    *)
(* the last stage hands on. Fetch has a value that lies in the memory of the *)
(* node that gives it, StorageReads one that lies in its storage. What a     *)
(* value made on demand adds is that its producer needs something first, and *)
(* that who asks for the value is who has it: the fetcher waits at the       *)
(* producer, and the producer waits for the fetcher.                         *)
(*                                                                           *)
(* The rules:                                                                *)
(*   - A producer that can make the value (it is on the shard, has its       *)
(*     weights loaded and computes the request) begins as it is asked,       *)
(*     says that it has the value and is making it, and keeps the ask:       *)
(*     the value goes to whoever has an ask kept once it is made. One that   *)
(*     cannot says that it lacks the value.                                  *)
(*   - An answer that says "making" is compared with none, as one that says  *)
(*     "being read" is not (StorageReads): the fetcher stays. Two that say   *)
(*     "sending", with no piece come by the next ask, move the producer to   *)
(*     the end of the turn.                                                  *)
(*   - A producer asks for the input at the node that asked it last for      *)
(*     the value, as long as that one answers, and does not look for it by   *)
(*     name; with that one not answering, at the nodes of its stage in       *)
(*     turn.                                                                 *)
(*   - The value made is kept until its fetcher's next ask would have        *)
(*     come: a lost piece is asked for by then and is given from memory.     *)
(*     An ask of a fetcher that went elsewhere is dropped after a while,     *)
(*     and so is what is made for nobody.                                    *)
(*                                                                           *)
(* A fetcher asks from the beginning of its step. It comes to have the       *)
(* input by its own computing, before that or after, and nothing of that     *)
(* waits for the value.                                                      *)
(*                                                                           *)
(* What is taken for granted, no rule here making it so: a producer that     *)
(* has the input makes the value in the end; a fetcher that asks comes to    *)
(* have the input in the end; a datagram said again and again gets through   *)
(* (at most MaxLosses are lost); and the next ask is late enough for an      *)
(* answer, and what a node sends right after it, to have come, or they are   *)
(* lost.                                                                     *)
(*                                                                           *)
(* Not here: how long a turn is (it grows with the nodes of a shard, and is  *)
(* a matter of time), what else waits on an uplink (StorageReads, Fetch),    *)
(* that asks kept are bounded (AskPlaces), asks left with a node that is to  *)
(* make the value (KeptAsks).                                                *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Search, FetchGuarantee

CONSTANTS
    FetcherCount,  \* the nodes of the last stage that take the value: each asks while it is at the step
    MaxStops,      \* at most so many nodes stop, producers and fetchers together
    MaxRestarts,   \* at most so many times one starts again, or drops what it does for others in another way
    MaxLosses,     \* at most so many datagrams are lost
    MaxWithholds   \* at most so many producers come to withhold the value: what they send of it never gets through
\* (and Search's: CandidateCount, the producers, the nodes on the shard that makes the value; MaxSkips)

ASSUME FetcherCount \in Nat \ {0} /\ {MaxStops, MaxRestarts, MaxLosses, MaxWithholds} \subseteq Nat

Producers == 0 .. CandidateCount - 1
Fetchers == 0 .. FetcherCount - 1
None == -1

VARIABLES
    \* ---- a producer's
    is_up,                  \* [p]: it runs
    can_make,               \* [p]: it is on the shard, its weights loaded, and computes the request
    withholds,              \* [p]: nothing it sends of the value gets through, for good
    job,                    \* [p]: what it does of the value: "none"; "asked": it lacks the input; "making"; "made":
                            \* the value is in its memory
    kept_asks,              \* [p]: the fetchers whose asks it keeps until the value is made
    last_asker,             \* [p]: who asked it last for the value it is at
    asked_since,            \* [p]: the fetchers that asked it since it last sent them the value
    input_last_asked,       \* [p]: the fetcher it asked last for the input
    input_awaiting_answer,  \* [p]: the fetchers it asked for the input that did not answer since
    unresponsive_fetchers,  \* [p]: the fetchers it takes as not answering
    \* ---- a fetcher's
    fetcher_up,             \* [f]: it runs
    at_step,                \* [f]: it is at the step, and lacks the value until it has it
    has_input,              \* [f]: it has what the value is made from
    has_value,              \* [f]: it has the value
    last_asked,             \* [f]: the producer it asked last
    last_heard,             \* [f][p]: what it heard p say last: "nothing"; "lacks"; "has": p has the value, or is
                            \* making it, and there is no answer to compare the next with; "sends": p said it sends it;
                            \* "sends-still": and said so again, which is not compared yet; "moved-on": nothing came
                            \* between the two
    awaiting_answer,        \* [f]: the producers it asked that did not answer since
    unresponsive,           \* [f]: the producers it takes as not answering
    skipped_turns,          \* [f][p]: the turns p was passed over, running
    \* ---- on the way
    asks,                   \* <<f, p>>: an ask for the value
    answers,                \* [p][f]: p's answer (of two, the later stands): "none", "lacks", "making", "sending"
    pieces,                 \* [p][f]: how many times the value is on its way, each a datagram with no words (of more
                            \* than two, no more are told apart)
    input_asks,             \* <<p, f>>: an ask for the input
    input_answers,          \* [f][p]: "none", "lacks", or "input": the input itself
    \* ---- counted
    stops, restarts, losses, withheld,
    \* ---- ghosts, kept for the properties alone
    begun,          \* how many times a producer began to make the value (no more than MostBegun is told apart)
    needless_move,  \* a fetcher once moved on from a producer that would give it the value
    needless_ask    \* a producer once asked for the input a node that lacks it, while the one it is made for has it

producer == <<is_up, can_make, withholds>>
work == <<job, kept_asks, last_asker, asked_since>>
input_search == <<input_last_asked, input_awaiting_answer, unresponsive_fetchers>>
fetcher == <<fetcher_up, at_step, has_input, has_value>>
search == <<last_asked, last_heard, awaiting_answer, unresponsive, skipped_turns>>
in_flight == <<asks, answers, pieces>>
input_in_flight == <<input_asks, input_answers>>
counts == <<stops, restarts, losses, withheld>>
ghosts == <<begun, needless_move, needless_ask>>
vars == <<producer, work, input_search, fetcher, search, in_flight, input_in_flight, counts, ghosts>>

\* f asks for the value
Fetches(f) == fetcher_up[f] /\ at_step[f] /\ ~has_value[f]
\* p would give f the value, asked on
CanProvide(p) == is_up[p] /\ can_make[p] /\ ~withholds[p]
MostBegun == FetcherCount + MaxStops + MaxRestarts + MaxLosses + 1

-----------------------------------------------------------------------------
(* The rules                                                                 *)

\* rule: what p says of the value when it is asked and has not made it: it is making it if it can, else it lacks it
SaysUnmade(p) == IF can_make[p] THEN "making" ELSE "lacks"
\* rule: one that cannot make the value begins nothing for it
BeginsMaking(p) == can_make[p]
\* rule: the ask is kept until the value is made
KeepsAsk == TRUE
\* rule: whom the input is asked of: who asked last for the value
AskerAfter(p, f) == f
\* rule: the input is asked of who asked for the value, as long as that one answers
AsksItsAsker(p) == last_asker[p] # None /\ last_asker[p] \notin unresponsive_fetchers[p]
\* rule: the value made is kept for f until f's next ask would have come. (asked_since: f asked again and the value was
\* not sent since: that ask is on its way, or was lost)
KeptUntilAskedAgain == TRUE

\* what f heard, as it is to ask again: a producer that said twice that it sends the value and of which none came is
\* moved to the end of the turn. (Not while the value is on its way: the premise on the next ask)
Compared(f) == [p \in Producers |-> IF last_heard[f][p] = "sends-still" /\ pieces[p][f] = 0
                                    THEN "moved-on" ELSE last_heard[f][p]]
\* those that have the value, by what they said, and answer
ProvidersBy(f, said) == {p \in Producers : said[p] \in {"has", "sends", "sends-still"} /\ p \notin unresponsive[f]}
\* f is at p, and asks it again: the one asked last as long as it has the value, else any that has
StaysWith(f, p) == /\ Fetches(f)
                   /\ LET G == ProvidersBy(f, Compared(f)) IN p \in G /\ (last_asked[f] \in G => p = last_asked[f])
\* nothing is on its way between f and p of f's asks
Settled(f, p) == <<f, p>> \notin asks /\ answers[p][f] = "none"
\* the premise on when f asks again: not before an answer to its last ask would have come (it came, or it was lost). A
\* world without it (AsksAtAnyTime) has the value taken all the same, only made more often
AskAgain(f) == IF last_asked[f] = None THEN TRUE ELSE Settled(f, last_asked[f])
AsksAtAnyTime(f) == TRUE
\* the premise on the making: p comes to the end of it
MakingEnds(p) == TRUE
\* f wants the value of p no more, or its next ask was lost
NoLongerNeeded(p, f) == Settled(f, p) /\ (~StaysWith(f, p) \/ ~KeptUntilAskedAgain \/ f \in asked_since[p])

\* whom p asks for the input: that one, or the next in turn after the one it asked last. (A node that does not answer is
\* asked in its turn as well: how long one is passed over is Fetch's)
InputFrom(p) == IF AsksItsAsker(p) THEN last_asker[p] ELSE (input_last_asked[p] + 1) % FetcherCount

\* p sends the value to those of `to` that ask for it (nothing gets through of one that withholds it)
Sends(p, to) == IF withholds[p] THEN pieces
                ELSE [pieces EXCEPT ![p] = [f \in Fetchers |->
                         IF f \in to /\ Fetches(f) /\ @[f] < 2 THEN @[f] + 1 ELSE @[f]]]

-----------------------------------------------------------------------------
Init ==
    /\ is_up = [p \in Producers |-> TRUE]
    /\ can_make \in [Producers -> BOOLEAN]
    /\ withholds = [p \in Producers |-> FALSE]
    /\ job = [p \in Producers |-> "none"]
    /\ kept_asks = [p \in Producers |-> {}]
    /\ last_asker = [p \in Producers |-> None]
    /\ asked_since = [p \in Producers |-> {}]
    /\ input_last_asked = [p \in Producers |-> None]
    /\ input_awaiting_answer = [p \in Producers |-> {}]
    /\ unresponsive_fetchers = [p \in Producers |-> {}]
    /\ fetcher_up = [f \in Fetchers |-> TRUE]
    /\ at_step \in {a \in [Fetchers -> BOOLEAN] : a[0]}
    /\ has_input \in {h \in [Fetchers -> BOOLEAN] : \A f \in Fetchers : h[f] => at_step[f]}
    /\ has_value = [f \in Fetchers |-> FALSE]
    /\ last_asked = [f \in Fetchers |-> None]
    /\ last_heard = [f \in Fetchers |-> [p \in Producers |-> "nothing"]]
    /\ awaiting_answer = [f \in Fetchers |-> {}]
    /\ unresponsive = [f \in Fetchers |-> {}]
    /\ skipped_turns = [f \in Fetchers |-> [p \in Producers |-> 0]]
    /\ asks = {} /\ input_asks = {}
    /\ pieces = [p \in Producers |-> [f \in Fetchers |-> 0]]
    /\ answers = [p \in Producers |-> [f \in Fetchers |-> "none"]]
    /\ input_answers = [f \in Fetchers |-> [p \in Producers |-> "none"]]
    /\ stops = 0 /\ restarts = 0 /\ losses = 0 /\ withheld = 0
    /\ begun = 0 /\ needless_move = FALSE /\ needless_ask = FALSE

-----------------------------------------------------------------------------
(* A fetcher                                                                 *)

\* f asks p for the value: one that has it, the one asked last while it is such a one; with none, the next in turn. Now
\* it compares what it heard, and moves on. (An ask to a node that stopped is lost at once)
Ask(f, p) ==
    /\ Fetches(f) /\ AskAgain(f)
    /\ LET said == Compared(f)
           G == ProvidersBy(f, said)
       IN /\ IF G # {}
             THEN /\ p \in G /\ (last_asked[f] \in G => p = last_asked[f])
                  /\ skipped_turns' = skipped_turns
             ELSE /\ IsNextInTurn(Producers, last_asked[f], p, [b \in Producers |-> b \in unresponsive[f]],
                                  skipped_turns[f])
                  /\ skipped_turns' = [skipped_turns EXCEPT ![f] = SkipsAfterAsking(Producers, last_asked[f], p, @)]
          \* (f comes to p from another, or by the turn: what p said before is compared with nothing it says from now
          \* on)
          /\ last_heard' = [last_heard EXCEPT ![f] = [said EXCEPT ![p] =
                               IF @ = "moved-on" THEN "nothing"
                               ELSE IF last_asked[f] # p /\ @ \in {"sends", "sends-still"} THEN "has"
                               ELSE @]]
          /\ needless_move' = (needless_move \/ (/\ losses < 2
                                                 /\ \E b \in Producers :
                                                       said[b] = "moved-on" /\ last_heard[f][b] # "moved-on"
                                                       /\ CanProvide(b)))
    /\ last_asked' = [last_asked EXCEPT ![f] = p]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![f] = @ \cup {p}]
    /\ asks' = IF is_up[p] THEN asks \cup {<<f, p>>} ELSE asks
    /\ asked_since' = IF job[p] = "made" THEN [asked_since EXCEPT ![p] = @ \cup {f}] ELSE asked_since
    /\ UNCHANGED <<producer, job, kept_asks, last_asker, input_search, fetcher, unresponsive, answers, pieces,
                   input_in_flight, counts, begun, needless_ask>>

\* the time of an answer goes by with none
Unanswered(f, p) ==
    /\ Fetches(f) /\ p \in awaiting_answer[f] \ unresponsive[f] /\ Settled(f, p)
    /\ unresponsive' = [unresponsive EXCEPT ![f] = @ \cup {p}]
    /\ UNCHANGED <<producer, work, input_search, fetcher, last_asked, last_heard, awaiting_answer, skipped_turns,
                   in_flight, input_in_flight, counts, ghosts>>

AnswerArrives(f, p) ==
    LET a == answers[p][f]
    IN /\ a # "none"
       /\ answers' = [answers EXCEPT ![p][f] = "none"]
       /\ last_heard' = [last_heard EXCEPT ![f][p] = IF a = "lacks" THEN "lacks"
                                                     ELSE IF @ = "moved-on" THEN @     \* (whatever it says, until the
                                                                                       \* turn comes)
                                                     ELSE IF a = "making" THEN "has"
                                                     ELSE IF @ \in {"sends", "sends-still"} THEN "sends-still"
                                                     ELSE "sends"]
       /\ awaiting_answer' = [awaiting_answer EXCEPT ![f] = @ \ {p}]
       /\ unresponsive' = [unresponsive EXCEPT ![f] = @ \ {p}]
       /\ UNCHANGED <<producer, work, input_search, fetcher, last_asked, skipped_turns, asks, pieces, input_in_flight,
                      counts, ghosts>>

\* what f kept of its search, and what is on its way to it, are of no use once it has the value or is not at the step
SearchEnds(f) ==
    /\ last_asked' = [last_asked EXCEPT ![f] = None]
    /\ last_heard' = [last_heard EXCEPT ![f] = [p \in Producers |-> "nothing"]]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![f] = {}]
    /\ unresponsive' = [unresponsive EXCEPT ![f] = {}]
    /\ skipped_turns' = [skipped_turns EXCEPT ![f] = [p \in Producers |-> 0]]
    /\ answers' = [p \in Producers |-> [answers[p] EXCEPT ![f] = "none"]]
    /\ pieces' = [p \in Producers |-> [pieces[p] EXCEPT ![f] = 0]]

PieceArrives(f, p) ==
    /\ pieces[p][f] > 0
    /\ has_value' = [has_value EXCEPT ![f] = TRUE]
    /\ SearchEnds(f)
    /\ UNCHANGED <<producer, work, input_search, fetcher_up, at_step, has_input, asks, input_in_flight, counts, ghosts>>

\* f comes to the input by its own computing
Computes(f) ==
    /\ fetcher_up[f] /\ at_step[f] /\ ~has_input[f]
    /\ has_input' = [has_input EXCEPT ![f] = TRUE]
    /\ UNCHANGED <<producer, work, input_search, fetcher_up, at_step, has_value, search, in_flight, input_in_flight,
                   counts, ghosts>>

\* f comes to the step, at any time or never
Reaches(f) ==
    /\ fetcher_up[f] /\ ~at_step[f]
    /\ at_step' = [at_step EXCEPT ![f] = TRUE]
    /\ UNCHANGED <<producer, work, input_search, fetcher_up, has_input, has_value, search, in_flight, input_in_flight,
                   counts, ghosts>>

\* the ask for the input comes to f: it gives the input if it has it
InputAskArrives(p, f) ==
    /\ <<p, f>> \in input_asks
    /\ input_asks' = input_asks \ {<<p, f>>}
    /\ input_answers' = [input_answers EXCEPT ![f][p] = IF has_input[f] THEN "input" ELSE "lacks"]
    /\ UNCHANGED <<producer, work, input_search, fetcher, search, in_flight, counts, ghosts>>

-----------------------------------------------------------------------------
(* A producer                                                                *)

\* the ask comes to p. The value is made: p says it sends it, and sends it. Else p begins to make it if it can
AskArrives(p, f) ==
    /\ <<f, p>> \in asks
    /\ asks' = asks \ {<<f, p>>}
    /\ IF job[p] = "made"
       THEN /\ answers' = IF Fetches(f) THEN [answers EXCEPT ![p][f] = "sending"] ELSE answers
            /\ pieces' = Sends(p, {f})
            /\ asked_since' = [asked_since EXCEPT ![p] = @ \ {f}]
            /\ UNCHANGED <<job, kept_asks, last_asker, begun>>
       ELSE /\ answers' = IF Fetches(f) THEN [answers EXCEPT ![p][f] = SaysUnmade(p)] ELSE answers
            /\ IF BeginsMaking(p)
               THEN /\ job' = [job EXCEPT ![p] = IF @ = "none" THEN "asked" ELSE @]
                    /\ last_asker' = [last_asker EXCEPT ![p] = AskerAfter(p, f)]
                    /\ kept_asks' = IF KeepsAsk /\ can_make[p] THEN [kept_asks EXCEPT ![p] = @ \cup {f}] ELSE kept_asks
                    /\ begun' = IF job[p] = "none" /\ begun < MostBegun THEN begun + 1 ELSE begun
               ELSE UNCHANGED <<job, last_asker, kept_asks, begun>>
            /\ UNCHANGED <<pieces, asked_since>>
    /\ UNCHANGED <<producer, input_search, fetcher, search, input_in_flight, counts, needless_move, needless_ask>>

\* p asks for the input. (An ask to a node that stopped is lost at once)
AskForInput(p) ==
    /\ job[p] = "asked"
    /\ LET f == InputFrom(p)
       IN /\ input_last_asked' = [input_last_asked EXCEPT ![p] = f]
          /\ input_awaiting_answer' = [input_awaiting_answer EXCEPT ![p] = @ \cup {f}]
          /\ input_asks' = IF fetcher_up[f] THEN input_asks \cup {<<p, f>>} ELSE input_asks
          /\ needless_ask' = (needless_ask \/ (/\ ~has_input[f]
                                               /\ last_asker[p] \in Fetchers \ unresponsive_fetchers[p]
                                               /\ fetcher_up[last_asker[p]] /\ has_input[last_asker[p]]))
    /\ UNCHANGED <<producer, work, unresponsive_fetchers, fetcher, search, in_flight, input_answers, counts, begun,
                   needless_move>>

InputUnanswered(p, f) ==
    /\ job[p] = "asked" /\ f \in input_awaiting_answer[p] \ unresponsive_fetchers[p]
    /\ <<p, f>> \notin input_asks /\ input_answers[f][p] = "none"
    /\ unresponsive_fetchers' = [unresponsive_fetchers EXCEPT ![p] = @ \cup {f}]
    /\ UNCHANGED <<producer, work, input_last_asked, input_awaiting_answer, fetcher, search, in_flight,
                   input_in_flight, counts, ghosts>>

\* what p kept of its search for the input is of no use once it has it, or makes the value no more
InputSearchEnds(p) ==
    /\ input_last_asked' = [input_last_asked EXCEPT ![p] = None]
    /\ input_awaiting_answer' = [input_awaiting_answer EXCEPT ![p] = {}]
    /\ unresponsive_fetchers' = [unresponsive_fetchers EXCEPT ![p] = {}]

InputAnswerArrives(p, f) ==
    /\ input_answers[f][p] # "none"
    /\ input_answers' = [input_answers EXCEPT ![f][p] = "none"]
    /\ IF job[p] # "asked"
       THEN UNCHANGED <<job, input_search>>
       ELSE IF input_answers[f][p] = "input"
       THEN job' = [job EXCEPT ![p] = "making"] /\ InputSearchEnds(p)
       ELSE /\ input_awaiting_answer' = [input_awaiting_answer EXCEPT ![p] = @ \ {f}]
            /\ unresponsive_fetchers' = [unresponsive_fetchers EXCEPT ![p] = @ \ {f}]
            /\ UNCHANGED <<job, input_last_asked>>
    /\ UNCHANGED <<producer, kept_asks, last_asker, asked_since, fetcher, search, in_flight, input_asks, counts,
                   ghosts>>

\* the value is made, after any time, and goes to whoever has an ask kept
MakeValue(p) ==
    /\ job[p] = "making" /\ can_make[p] /\ MakingEnds(p)
    /\ job' = [job EXCEPT ![p] = "made"]
    /\ pieces' = Sends(p, kept_asks[p])
    /\ kept_asks' = [kept_asks EXCEPT ![p] = {}]
    /\ UNCHANGED <<producer, last_asker, asked_since, input_search, fetcher, search, asks, answers, input_in_flight,
                   counts, ghosts>>

\* p holds nothing of the value any more
WorkEnds(p) ==
    /\ job' = [job EXCEPT ![p] = "none"]
    /\ kept_asks' = [kept_asks EXCEPT ![p] = {}]
    /\ last_asker' = [last_asker EXCEPT ![p] = None]
    /\ asked_since' = [asked_since EXCEPT ![p] = {}]
    /\ InputSearchEnds(p)

\* nobody asks for what p made any more, or for what it is to make
DropValue(p) ==
    /\ \/ job[p] = "made" /\ \A f \in Fetchers : NoLongerNeeded(p, f)
       \/ job[p] = "asked" /\ \A f \in Fetchers : Settled(f, p) /\ ~StaysWith(f, p)
    /\ WorkEnds(p)
    /\ UNCHANGED <<producer, fetcher, search, in_flight, input_in_flight, counts, ghosts>>

\* the ask of one that went elsewhere is dropped
ForgetAsk(p, f) ==
    /\ f \in kept_asks[p] /\ Settled(f, p) /\ ~StaysWith(f, p)
    /\ kept_asks' = [kept_asks EXCEPT ![p] = @ \ {f}]
    /\ UNCHANGED <<producer, job, last_asker, asked_since, input_search, fetcher, search, in_flight, input_in_flight,
                   counts, ghosts>>

\* p comes to where it can make the value, at any time or never
ComesToMake(p) ==
    /\ is_up[p] /\ ~can_make[p]
    /\ can_make' = [can_make EXCEPT ![p] = TRUE]
    /\ UNCHANGED <<is_up, withholds, work, input_search, fetcher, search, in_flight, input_in_flight, counts, ghosts>>

-----------------------------------------------------------------------------
(* The world                                                                 *)

\* what is on its way to a node that stops is lost with it
Stop(p) ==
    /\ stops < MaxStops /\ is_up[p]
    /\ stops' = stops + 1
    /\ is_up' = [is_up EXCEPT ![p] = FALSE]
    /\ can_make' = [can_make EXCEPT ![p] = FALSE]
    /\ WorkEnds(p)
    /\ asks' = {m \in asks : m[2] # p}
    /\ input_answers' = [f \in Fetchers |-> [input_answers[f] EXCEPT ![p] = "none"]]
    /\ UNCHANGED <<withholds, fetcher, search, answers, pieces, input_asks, restarts, losses, withheld, ghosts>>

\* p starts again, or goes to another shard, or takes up another request: what it did for others is gone, and it can
\* make the value again only later
Restart(p) ==
    /\ restarts < MaxRestarts /\ is_up[p] /\ can_make[p]
    /\ restarts' = restarts + 1
    /\ can_make' = [can_make EXCEPT ![p] = FALSE]
    /\ WorkEnds(p)
    /\ UNCHANGED <<is_up, withholds, fetcher, search, in_flight, input_in_flight, stops, losses, withheld, ghosts>>

StopFetcher(f) ==
    /\ stops < MaxStops /\ fetcher_up[f]
    /\ stops' = stops + 1
    /\ fetcher_up' = [fetcher_up EXCEPT ![f] = FALSE]
    /\ at_step' = [at_step EXCEPT ![f] = FALSE]
    /\ has_input' = [has_input EXCEPT ![f] = FALSE]
    /\ SearchEnds(f)
    /\ input_asks' = {m \in input_asks : m[2] # f}
    /\ UNCHANGED <<producer, work, input_search, has_value, asks, input_answers, restarts, losses, withheld, ghosts>>

\* f starts again: it answers, and has the input only if it was in its storage; it comes to the step again later, or
\* never
RestartFetcher(f) ==
    /\ restarts < MaxRestarts /\ fetcher_up[f] /\ at_step[f]
    /\ restarts' = restarts + 1
    /\ at_step' = [at_step EXCEPT ![f] = FALSE]
    /\ has_input' \in {has_input, [has_input EXCEPT ![f] = FALSE]}
    /\ SearchEnds(f)
    /\ UNCHANGED <<producer, work, input_search, fetcher_up, has_value, asks, input_in_flight, stops, losses, withheld,
                   ghosts>>

\* p comes to withhold the value for good
Withhold(p) ==
    /\ withheld < MaxWithholds /\ is_up[p] /\ ~withholds[p]
    /\ withheld' = withheld + 1
    /\ withholds' = [withholds EXCEPT ![p] = TRUE]
    /\ pieces' = [pieces EXCEPT ![p] = [f \in Fetchers |-> 0]]
    /\ UNCHANGED <<is_up, can_make, work, input_search, fetcher, search, asks, answers, input_in_flight, stops,
                   restarts, losses, ghosts>>

\* a datagram is lost
LoseDatagram(p, f) ==
    /\ losses < MaxLosses
    /\ losses' = losses + 1
    /\ \/ <<f, p>> \in asks /\ asks' = asks \ {<<f, p>>} /\ UNCHANGED <<answers, pieces, input_in_flight>>
       \/ /\ answers[p][f] # "none" /\ answers' = [answers EXCEPT ![p][f] = "none"]
          /\ UNCHANGED <<asks, pieces, input_in_flight>>
       \/ pieces[p][f] > 0 /\ pieces' = [pieces EXCEPT ![p][f] = @ - 1] /\ UNCHANGED <<asks, answers, input_in_flight>>
       \/ <<p, f>> \in input_asks /\ input_asks' = input_asks \ {<<p, f>>} /\ UNCHANGED <<in_flight, input_answers>>
       \/ /\ input_answers[f][p] # "none" /\ input_answers' = [input_answers EXCEPT ![f][p] = "none"]
          /\ UNCHANGED <<in_flight, input_asks>>
    /\ UNCHANGED <<producer, work, input_search, fetcher, search, stops, restarts, withheld, ghosts>>

-----------------------------------------------------------------------------
Next ==
    \/ \E p \in Producers, f \in Fetchers :
          \/ Ask(f, p) \/ Unanswered(f, p) \/ AnswerArrives(f, p) \/ PieceArrives(f, p) \/ InputAskArrives(p, f)
          \/ AskArrives(p, f) \/ InputUnanswered(p, f) \/ InputAnswerArrives(p, f) \/ ForgetAsk(p, f)
          \/ LoseDatagram(p, f)
    \/ \E p \in Producers :
          \/ AskForInput(p) \/ MakeValue(p) \/ DropValue(p) \/ ComesToMake(p) \/ Stop(p) \/ Restart(p) \/ Withhold(p)
    \/ \E f \in Fetchers : Computes(f) \/ Reaches(f) \/ StopFetcher(f) \/ RestartFetcher(f)

\* a node's own acts are taken when they can be, and a datagram on its way arrives unless it is lost
Fairness ==
    /\ \A f \in Fetchers : WF_vars(\E p \in Producers : Ask(f, p)) /\ WF_vars(Computes(f))
    /\ \A p \in Producers : WF_vars(AskForInput(p)) /\ WF_vars(MakeValue(p))
    /\ \A p \in Producers, f \in Fetchers :
          /\ WF_vars(Unanswered(f, p)) /\ WF_vars(AnswerArrives(f, p)) /\ WF_vars(PieceArrives(f, p))
          /\ WF_vars(InputAskArrives(p, f)) /\ WF_vars(AskArrives(p, f)) /\ WF_vars(InputUnanswered(p, f))
          /\ WF_vars(InputAnswerArrives(p, f))

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_up \in [Producers -> BOOLEAN] /\ can_make \in [Producers -> BOOLEAN] /\ withholds \in [Producers -> BOOLEAN]
    /\ job \in [Producers -> {"none", "asked", "making", "made"}]
    /\ kept_asks \in [Producers -> SUBSET Fetchers] /\ asked_since \in [Producers -> SUBSET Fetchers]
    /\ last_asker \in [Producers -> Fetchers \cup {None}] /\ input_last_asked \in [Producers -> Fetchers \cup {None}]
    /\ input_awaiting_answer \in [Producers -> SUBSET Fetchers]
    /\ unresponsive_fetchers \in [Producers -> SUBSET Fetchers]
    /\ \A p \in Producers : /\ can_make[p] => is_up[p]
                            /\ job[p] # "none" => is_up[p] /\ last_asker[p] # None
                            /\ job[p] = "made" => can_make[p]
                            /\ job[p] \notin {"asked", "making"} => kept_asks[p] = {}
    /\ fetcher_up \in [Fetchers -> BOOLEAN] /\ at_step \in [Fetchers -> BOOLEAN]
    /\ has_input \in [Fetchers -> BOOLEAN] /\ has_value \in [Fetchers -> BOOLEAN]
    /\ last_asked \in [Fetchers -> Producers \cup {None}]
    /\ last_heard \in [Fetchers -> [Producers -> {"nothing", "lacks", "has", "sends", "sends-still", "moved-on"}]]
    /\ awaiting_answer \in [Fetchers -> SUBSET Producers] /\ unresponsive \in [Fetchers -> SUBSET Producers]
    /\ skipped_turns \in [Fetchers -> [Producers -> 0 .. MaxSkips]]
    /\ asks \subseteq Fetchers \X Producers /\ input_asks \subseteq Producers \X Fetchers
    /\ pieces \in [Producers -> [Fetchers -> 0 .. 2]]
    /\ answers \in [Producers -> [Fetchers -> {"none", "lacks", "making", "sending"}]]
    /\ input_answers \in [Fetchers -> [Producers -> {"none", "lacks", "input"}]]
    /\ stops \in 0 .. MaxStops /\ restarts \in 0 .. MaxRestarts
    /\ losses \in 0 .. MaxLosses /\ withheld \in 0 .. MaxWithholds
    /\ begun \in 0 .. MostBegun /\ needless_move \in BOOLEAN /\ needless_ask \in BOOLEAN

\* a fetcher that stays at the step has the value in the end, while a producer goes on that can make it and gives it
Fetched ==
    \A f \in Fetchers : FetchedWhenHeld(fetcher_up[f] /\ at_step[f] /\ \E p \in Producers : CanProvide(p), has_value[f])

\* the value is made once for each fetcher at most, and once more for each fault: a fetcher that asked one producer that
\* makes it asks no other. (Not where a producer withholds it: with no other that can make it, that one makes it again
\* each time the turn comes round)
MadeOnce == withheld = 0 => begun <= FetcherCount + stops + restarts + losses

\* no fetcher moves on from a producer that would give it the value, but where two datagrams were lost
NoNeedlessMove == ~needless_move

\* no producer asks for the input a node that lacks it, while the one that asked it last for the value has the input and
\* answers
NoNeedlessAsk == ~needless_ask

=============================================================================
