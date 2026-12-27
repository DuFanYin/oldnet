------------------------------- MODULE KeptAsks -------------------------------
(*****************************************************************************)
(* Stands behind these rules:                                                *)
(* - an optimization, the asks kept: a node says what it awaits of the one   *)
(*   that is to make it, and has it as soon as it is made; what it goes by   *)
(*   when that one does not give it is the core's asking                     *)
(* In worlds of: one fetcher, one value, two nodes, one or both of which are *)
(* to make it; one each of a stop, a slow answer, a lost datagram, a value   *)
(* wanted no more.                                                           *)
(* Checked: three worlds to the end, the largest of 331,310 distinct         *)
(* states; three broken rules, each caught. All of it takes about a minute   *)
(* on eight CPUs, four at a time (../../expected.tsv).                       *)
(*                                                                           *)
(* How a node takes a value before it is made: what it says it awaits of     *)
(* another, and what that one does with it. Fetch and FetchSeveral check the *)
(* core, where every ask is of a node that may hold the value now and        *)
(* nothing of an ask is kept. This module checks what is put on top of it so *)
(* that a value costs no trip once it is made, for one value and one node    *)
(* that lacks it (the fetcher).                                              *)
(*                                                                           *)
(* The plan. The layout names the nodes that make the value (the first       *)
(* PlannedCount), the first of them the fetcher's counterpart                *)
(* (CounterpartNode). That a planned node gives the value needs no evidence; *)
(* it is only ever refuted: the node does not answer the fetcher's own asks, *)
(* or it said, after the fetcher began to lack the value, that it neither    *)
(* holds it nor is to make it. What it said before that is older than the    *)
(* question and refutes nothing. Another node holding the value is no reason *)
(* to leave the plan.                                                        *)
(*                                                                           *)
(* The list. What the fetcher awaits of a node is something the fetcher says *)
(* of itself, whole: each time it says it, the node keeps that and nothing   *)
(* of what it kept before (by the list's version). A node gives a value on   *)
(* the list once it holds it; said the same list again it gives nothing      *)
(* again, unless the fetcher has heard the node since the node gave and      *)
(* still awaits the value: then what was given was lost.                     *)
(*                                                                           *)
(* The core stays. With no source, or the value holding the fetcher up for a *)
(* period, the fetcher asks its candidates in turn by name (AskByName): a    *)
(* node that holds the value gives it, and nothing is kept of such an ask.   *)
(* So a plan that fails costs time, never the value.                         *)
(*                                                                           *)
(* Each piece of state has one owner:                                        *)
(* - the world's: is_up, holds, will_produce                                 *)
(* - the fetcher's need: is_wanted, has_value, is_blocked                    *)
(* - the fetcher's evidence of a node: last_heard, heard_since_lacking,      *)
(*   is_unresponsive, awaiting_answer, highest_give_heard                    *)
(* - the fetcher's list to a node: said_awaited, said_version,               *)
(*   answered_version                                                        *)
(* - the fetcher's search: last_asked, skipped_turns                         *)
(* - a node's copy of the fetcher's list: kept_ask, kept_version             *)
(* - a node's giving: give_count                                             *)
(* The rest (`history` and the counts) is kept for the properties.           *)
(*****************************************************************************)
EXTENDS Integers, FiniteSets, Sequences, Numbers, Search, FetchGuarantee

CONSTANTS
    PlannedCount,    \* the first PlannedCount of them are planned: the layout has them make the value (node 0: the
                     \* counterpart)
    MaxStops,        \* at most MaxStops nodes stop
    MaxSlowAnswers,  \* at most MaxSlowAnswers times a node that is up is taken as not answering (its answer was slow)
    MaxLosses,       \* at most MaxLosses datagrams are lost
    MaxWithdrawals   \* at most MaxWithdrawals times the fetcher wants the value no more (it came another way)
\* (and Search's: CandidateCount, the nodes that may give the value; MaxSkips)

ASSUME PlannedCount \in 1 .. CandidateCount /\ {MaxStops, MaxSlowAnswers, MaxLosses, MaxWithdrawals} \subseteq Nat

Nodes == 0 .. CandidateCount - 1
Planned == 0 .. PlannedCount - 1
CounterpartNode == 0
None == -1

VARIABLES
    is_up, holds, will_produce,
    is_wanted, has_value, is_blocked,
    last_heard, heard_since_lacking, is_unresponsive, awaiting_answer, highest_give_heard,
    said_awaited, said_version, answered_version,
    last_asked, skipped_turns,
    kept_ask, kept_version,
    give_count,
    lists_in_flight,       \* on their way to a node: the fetcher's list to it: its version, whether it awaits the value
                           \* of it, and the latest of the node's gives the fetcher had heard past when it said so
    named_asks_in_flight,  \* on their way to a node: an ask by name, and the latest of the node's gives the fetcher had
                           \* heard past when it asked
    answers,               \* [x]: x's datagrams on their way to the fetcher, in the order sent: what x says of the
                           \* value, the version of the list it has, whether it gives the value with it, and how many
                           \* times it gave it. They come in that order or are lost: one that overtakes another counts
                           \* as the other lost until it comes
    gave_value, wasted_gives, lost_gives, counterpart_faulted, was_blocked, said_history,
    stops, slow_answers, losses, withdrawals

world == <<is_up, holds, will_produce>>
need == <<is_wanted, has_value, is_blocked>>
provider_view == <<last_heard, heard_since_lacking, is_unresponsive, awaiting_answer, highest_give_heard>>
said_list == <<said_awaited, said_version, answered_version>>
search == <<last_asked, skipped_turns>>
kept_copy == <<kept_ask, kept_version>>
in_flight == <<lists_in_flight, named_asks_in_flight, answers>>
history == <<gave_value, wasted_gives, lost_gives, counterpart_faulted, was_blocked, said_history>>
counts == <<stops, slow_answers, losses, withdrawals>>
vars == <<world, need, provider_view, said_list, search, kept_copy, give_count, in_flight, history, counts>>

\* what a node says of the value, as it is
StateOfValue(x) == IF holds[x] THEN "holds" ELSE IF will_produce[x] THEN "makes" ELSE "neither"

LacksValue == is_wanted /\ ~has_value
\* a node is refuted: it does not answer the fetcher's own asks; or it said, since the fetcher began to lack the value,
\* that it neither holds it nor is to make it
IsRefuted(x) == is_unresponsive[x] \/ (heard_since_lacking[x] /\ last_heard[x] = "neither")
\* the planned nodes not refuted, and the nodes that said they hold the value and answer
PlannedLeft == {x \in Planned : ~IsRefuted(x)}
Holders == {x \in Nodes : last_heard[x] = "holds" /\ heard_since_lacking[x] /\ ~is_unresponsive[x]}
\* The node the value is awaited of: the first planned node not refuted (the counterpart while it is one); with none,
\* a node that said it holds the value; else none
Source == IF ~LacksValue THEN None
          ELSE IF PlannedLeft # {} THEN MinOf(PlannedLeft)
          ELSE IF Holders # {} THEN MinOf(Holders)
          ELSE None
AwaitsFrom(x) == Source = x
\* rule: the search goes on beside the source once the value has held the fetcher up for a period
MaySearch == Source = None \/ is_blocked
\* rule: a list no older than the copy x has of it takes that one's place, whole
KeptAfterList(x, m) == IF m.version >= kept_version[x] THEN m.awaited ELSE kept_ask[x]

Init ==
    /\ is_up = [x \in Nodes |-> TRUE]
    /\ will_produce \in [Nodes -> BOOLEAN] /\ \A x \in Nodes \ Planned : ~will_produce[x]
    /\ holds \in [Nodes -> BOOLEAN] /\ \A x \in Planned : ~holds[x]   \* (a planned node makes it later, or never)
    /\ is_wanted = TRUE /\ has_value = FALSE /\ is_blocked = FALSE
    \* what the fetcher heard of each before it began to lack the value: nothing, or that it is not to make it (it was
    \* not loaded then, or another request's): older than the question
    /\ last_heard \in [Nodes -> {"none", "neither"}]
    /\ heard_since_lacking = [x \in Nodes |-> FALSE]
    /\ is_unresponsive = [x \in Nodes |-> FALSE]
    /\ awaiting_answer = [x \in Nodes |-> FALSE]
    /\ highest_give_heard = [x \in Nodes |-> 0]
    /\ said_awaited = [x \in Nodes |-> FALSE]
    /\ said_version = [x \in Nodes |-> 0]
    /\ answered_version = [x \in Nodes |-> 0]
    /\ last_asked = None
    /\ skipped_turns = [x \in Nodes |-> 0]
    /\ kept_ask = [x \in Nodes |-> FALSE]
    /\ kept_version = [x \in Nodes |-> 0]
    /\ give_count = [x \in Nodes |-> 0]
    /\ lists_in_flight = {} /\ named_asks_in_flight = {} /\ answers = [x \in Nodes |-> <<>>]
    /\ gave_value = {} /\ wasted_gives = 0 /\ lost_gives = [x \in Nodes |-> 0]
    /\ counterpart_faulted = FALSE /\ was_blocked = FALSE
    /\ said_history = [x \in Nodes |-> <<FALSE>>]
    /\ stops = 0 /\ slow_answers = 0 /\ losses = 0 /\ withdrawals = 0

-----------------------------------------------------------------------------
(* The fetcher                                                               *)

\* The fetcher says its list to x: when what it awaits of x is other than what it last said (a new version), or when x
\* has not answered the version it said. The whole of it each time. It does not tell a node that does not answer that it
\* awaits nothing of it more (that node's copy goes by itself)
SayList(x) ==
    /\ \A m \in lists_in_flight : m.to # x
    /\ answers[x] = <<>>     \* (the answer to what it said before has come, or its time has gone by)
    /\ LET is_new == said_awaited[x] # AwaitsFrom(x)
           version == IF is_new THEN said_version[x] + 1 ELSE said_version[x]
       IN /\ is_new \/ (answered_version[x] < said_version[x] /\ ~is_unresponsive[x])
          /\ ~(is_unresponsive[x] /\ ~AwaitsFrom(x))
          /\ said_awaited' = [said_awaited EXCEPT ![x] = AwaitsFrom(x)]
          /\ said_version' = [said_version EXCEPT ![x] = version]
          /\ said_history' = IF is_new THEN [said_history EXCEPT ![x] = Append(said_history[x], AwaitsFrom(x))]
                             ELSE said_history
          /\ lists_in_flight' = IF is_up[x] THEN lists_in_flight
                                                 \cup {[to |-> x, version |-> version, awaited |-> AwaitsFrom(x),
                                                        highest_give_heard |-> highest_give_heard[x]]}
                                ELSE lists_in_flight
          /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = TRUE]
    /\ UNCHANGED <<world, need, last_heard, heard_since_lacking, is_unresponsive, highest_give_heard, answered_version,
                   search, kept_copy, give_count, named_asks_in_flight, answers, gave_value, wasted_gives, lost_gives,
                   counterpart_faulted, was_blocked, counts>>

\* an answer's time goes by with none: x is taken as not answering (a node that is up: its answer was slow)
Unanswered(x) ==
    /\ awaiting_answer[x] /\ ~is_unresponsive[x]
    /\ is_up[x] => slow_answers < MaxSlowAnswers
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = TRUE]
    /\ slow_answers' = IF is_up[x] THEN slow_answers + 1 ELSE slow_answers
    /\ counterpart_faulted' = (counterpart_faulted \/ x = CounterpartNode)
    /\ UNCHANGED <<world, need, last_heard, heard_since_lacking, awaiting_answer, highest_give_heard, said_list,
                   search, kept_copy, give_count, in_flight, gave_value, wasted_gives, lost_gives, was_blocked,
                   said_history, stops, losses, withdrawals>>

\* the value has held the fetcher up for a period
BecomeBlocked ==
    /\ LacksValue /\ ~is_blocked
    /\ is_blocked' = TRUE /\ was_blocked' = TRUE
    /\ UNCHANGED <<world, is_wanted, has_value, provider_view, said_list, search, kept_copy, give_count, in_flight,
                   gave_value, wasted_gives, lost_gives, counterpart_faulted, said_history, counts>>

\* The search, the core's: with no source, or held up for a period, the fetcher asks x for the value by name, the next
\* in turn; a candidate that does not answer is passed over while it has been fewer than MaxSkips turns
AskByName(x) ==
    /\ LacksValue /\ MaySearch
    /\ \A f \in named_asks_in_flight : f.to # x
    /\ answers[x] = <<>>
    /\ IsNextInTurn(Nodes, last_asked, x, is_unresponsive, skipped_turns)
    /\ skipped_turns' = SkipsAfterAsking(Nodes, last_asked, x, skipped_turns)
    /\ last_asked' = x
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = TRUE]
    /\ named_asks_in_flight' =
           IF is_up[x] THEN named_asks_in_flight \cup {[to |-> x, highest_give_heard |-> highest_give_heard[x]]}
           ELSE named_asks_in_flight
    /\ UNCHANGED <<world, need, last_heard, heard_since_lacking, is_unresponsive, highest_give_heard, said_list,
                   kept_copy, give_count, lists_in_flight, answers, history, counts>>

\* an answer comes: what x says of the value, which version of the list it has, the value if it gives it
AnswerArrives(x) ==
    /\ answers[x] # <<>>
    /\ LET answer == Head(answers[x])
       IN /\ last_heard' = [last_heard EXCEPT ![x] = answer.state]
          /\ highest_give_heard' = [highest_give_heard EXCEPT ![x] =
                                       IF answer.give_count > @ THEN answer.give_count ELSE @]
          /\ answered_version' = [answered_version EXCEPT ![x] = IF answer.version > @ THEN answer.version ELSE @]
          /\ has_value' = (has_value \/ (answer.gives_value /\ is_wanted))
    /\ answers' = [answers EXCEPT ![x] = Tail(@)]
    /\ heard_since_lacking' = [heard_since_lacking EXCEPT ![x] = TRUE]
    /\ is_unresponsive' = [is_unresponsive EXCEPT ![x] = FALSE]
    /\ awaiting_answer' = [awaiting_answer EXCEPT ![x] = FALSE]
    /\ UNCHANGED <<world, is_wanted, is_blocked, said_awaited, said_version, search, kept_copy, give_count,
                   lists_in_flight, named_asks_in_flight, history, counts>>

\* the fetcher wants the value no more: it came another way
StopWanting ==
    /\ withdrawals < MaxWithdrawals /\ LacksValue
    /\ is_wanted' = FALSE
    /\ withdrawals' = withdrawals + 1
    /\ UNCHANGED <<world, has_value, is_blocked, provider_view, said_list, search, kept_copy, give_count, in_flight,
                   history, stops, slow_answers, losses>>

-----------------------------------------------------------------------------
(* A node                                                                    *)

\* x gives the value: its answer carries it, and counts as one more of x's gives
ProvideValue(x, version) ==
    /\ give_count' = [give_count EXCEPT ![x] = @ + 1]
    /\ answers' = [answers EXCEPT ![x] = Append(@, [state |-> "holds", version |-> version, gives_value |-> TRUE,
                                                    give_count |-> give_count[x] + 1])]
    /\ gave_value' = gave_value \cup {x}
    /\ wasted_gives' = IF LacksValue THEN wasted_gives ELSE wasted_gives + 1

\* The fetcher's list comes to x. One no older than the copy x has takes its place, whole. x answers with what it says
\* of the value; and gives it if the list names it and x holds it and has not given it, or gave it and the fetcher,
\* having heard x since, awaits it still (what was given was lost)
ListArrives(m) ==
    /\ m \in lists_in_flight
    /\ lists_in_flight' = lists_in_flight \ {m}
    /\ LET x == m.to
           newer == m.version >= kept_version[x]
           awaited == KeptAfterList(x, m)
           version == IF newer THEN m.version ELSE kept_version[x]
       IN /\ kept_ask' = [kept_ask EXCEPT ![x] = awaited]
          /\ kept_version' = [kept_version EXCEPT ![x] = version]
          /\ IF newer /\ awaited /\ holds[x] /\ (give_count[x] = 0 \/ m.highest_give_heard >= give_count[x])
             THEN ProvideValue(x, version)
             ELSE /\ answers' = [answers EXCEPT ![x] = Append(@, [state |-> StateOfValue(x), version |-> version,
                                                                  gives_value |-> FALSE, give_count |-> give_count[x]])]
                  /\ UNCHANGED <<give_count, gave_value, wasted_gives>>
    /\ UNCHANGED <<world, need, provider_view, said_list, search, named_asks_in_flight, lost_gives,
                   counterpart_faulted, was_blocked, said_history, counts>>

\* a planned node makes the value: it holds it, and gives it if the fetcher's list, as x has it, names it
MakeValue(x) ==
    /\ is_up[x] /\ will_produce[x] /\ ~holds[x]
    /\ holds' = [holds EXCEPT ![x] = TRUE]
    /\ IF kept_ask[x] /\ give_count[x] = 0
       THEN ProvideValue(x, kept_version[x])
       ELSE UNCHANGED <<give_count, answers, gave_value, wasted_gives>>
    /\ UNCHANGED <<is_up, will_produce, need, provider_view, said_list, search, kept_copy, lists_in_flight,
                   named_asks_in_flight, lost_gives, counterpart_faulted, was_blocked, said_history, counts>>

\* An ask by name comes to x: it gives the value if it holds it, and has not given it or the fetcher, having heard x
\* since x gave, asks still (what was given was lost: else it is on its way, and the ask crossed it). Nothing is kept of
\* the ask
NamedAskArrives(f) ==
    /\ f \in named_asks_in_flight
    /\ named_asks_in_flight' = named_asks_in_flight \ {f}
    /\ LET x == f.to
       IN IF holds[x] /\ (give_count[x] = 0 \/ f.highest_give_heard >= give_count[x])
          THEN ProvideValue(x, kept_version[x])
          ELSE /\ answers' = [answers EXCEPT ![x] = Append(@, [state |-> StateOfValue(x), version |-> kept_version[x],
                                                               gives_value |-> FALSE, give_count |-> give_count[x]])]
               /\ UNCHANGED <<give_count, gave_value, wasted_gives>>
    /\ UNCHANGED <<world, need, provider_view, said_list, search, kept_copy, lists_in_flight, lost_gives,
                   counterpart_faulted, was_blocked, said_history, counts>>

-----------------------------------------------------------------------------
(* The world                                                                 *)

Stop(x) ==
    /\ stops < MaxStops /\ is_up[x]
    /\ is_up' = [is_up EXCEPT ![x] = FALSE]
    /\ lists_in_flight' = {m \in lists_in_flight : m.to # x}
    /\ named_asks_in_flight' = {f \in named_asks_in_flight : f.to # x}
    /\ answers' = [answers EXCEPT ![x] = <<>>]
    /\ stops' = stops + 1
    /\ counterpart_faulted' = (counterpart_faulted \/ x = CounterpartNode)
    /\ UNCHANGED <<holds, will_produce, need, provider_view, said_list, search, kept_copy, give_count, gave_value,
                   wasted_gives, lost_gives, was_blocked, said_history, slow_answers, losses, withdrawals>>

ListLost(m) ==
    /\ m \in lists_in_flight /\ losses < MaxLosses
    /\ lists_in_flight' = lists_in_flight \ {m}
    /\ losses' = losses + 1
    /\ counterpart_faulted' = (counterpart_faulted \/ m.to = CounterpartNode)
    /\ UNCHANGED <<world, need, provider_view, said_list, search, kept_copy, give_count, named_asks_in_flight, answers,
                   gave_value, wasted_gives, lost_gives, was_blocked, said_history, stops, slow_answers, withdrawals>>

AnswerLost(x) ==
    /\ answers[x] # <<>> /\ losses < MaxLosses
    /\ answers' = [answers EXCEPT ![x] = Tail(@)]
    /\ losses' = losses + 1
    /\ lost_gives' = IF Head(answers[x]).gives_value THEN [lost_gives EXCEPT ![x] = @ + 1] ELSE lost_gives
    /\ counterpart_faulted' = (counterpart_faulted \/ x = CounterpartNode)
    /\ UNCHANGED <<world, need, provider_view, said_list, search, kept_copy, give_count, lists_in_flight,
                   named_asks_in_flight, gave_value, wasted_gives, was_blocked, said_history, stops, slow_answers,
                   withdrawals>>

Next ==
    \/ \E x \in Nodes : SayList(x) \/ Unanswered(x) \/ AskByName(x) \/ MakeValue(x) \/ Stop(x) \/ AnswerArrives(x)
                        \/ AnswerLost(x)
    \/ \E m \in lists_in_flight : ListArrives(m) \/ ListLost(m)
    \/ \E f \in named_asks_in_flight : NamedAskArrives(f)
    \/ BecomeBlocked \/ StopWanting

Fairness ==
    /\ \A x \in Nodes : WF_vars(SayList(x)) /\ WF_vars(Unanswered(x)) /\ WF_vars(MakeValue(x))
                        /\ WF_vars(AnswerArrives(x))
    /\ \A x \in Nodes : WF_vars(\E m \in lists_in_flight : m.to = x /\ ListArrives(m))
    /\ \A x \in Nodes : WF_vars(\E f \in named_asks_in_flight : f.to = x /\ NamedAskArrives(f))
    /\ WF_vars(\E x \in Nodes : AskByName(x))
    /\ WF_vars(BecomeBlocked)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                                *)

TypeOK ==
    /\ is_up \in [Nodes -> BOOLEAN] /\ holds \in [Nodes -> BOOLEAN] /\ will_produce \in [Nodes -> BOOLEAN]
    /\ {is_wanted, has_value, is_blocked} \subseteq BOOLEAN
    /\ last_heard \in [Nodes -> {"none", "holds", "makes", "neither"}] /\ heard_since_lacking \in [Nodes -> BOOLEAN]
    /\ is_unresponsive \in [Nodes -> BOOLEAN] /\ awaiting_answer \in [Nodes -> BOOLEAN]
    /\ said_awaited \in [Nodes -> BOOLEAN] /\ kept_ask \in [Nodes -> BOOLEAN]
    /\ said_version \in [Nodes -> Nat] /\ give_count \in [Nodes -> Nat]
    \* a node keeps no list, and answers none, that the fetcher did not say; nor does the fetcher hear of a give not
    \* given
    /\ \A x \in Nodes : /\ kept_version[x] \in 0 .. said_version[x] /\ answered_version[x] \in 0 .. said_version[x]
                        /\ highest_give_heard[x] \in 0 .. give_count[x]
                        /\ said_history[x] \in Seq(BOOLEAN) /\ Len(said_history[x]) = said_version[x] + 1
                        /\ answers[x] \in Seq([state : {"holds", "makes", "neither"}, version : 0 .. said_version[x],
                                               gives_value : BOOLEAN, give_count : 0 .. give_count[x]])
    /\ last_asked \in Nodes \cup {None} /\ skipped_turns \in [Nodes -> 0 .. MaxSkips]
    /\ lists_in_flight \subseteq [to : Nodes, version : Nat, awaited : BOOLEAN, highest_give_heard : Nat]
    /\ named_asks_in_flight \subseteq [to : Nodes, highest_give_heard : Nat]
    /\ gave_value \subseteq Nodes /\ wasted_gives \in Nat /\ lost_gives \in [Nodes -> 0 .. MaxLosses]
    /\ {counterpart_faulted, was_blocked} \subseteq BOOLEAN
    /\ stops \in 0 .. MaxStops /\ slow_answers \in 0 .. MaxSlowAnswers /\ losses \in 0 .. MaxLosses
    /\ withdrawals \in 0 .. MaxWithdrawals

\* a value that an up node holds, or is to make, is taken (or wanted no more): whatever the plan came to
Fetched == FetchedWhenHeld(\E x \in Nodes : is_up[x] /\ (holds[x] \/ will_produce[x]), has_value \/ ~is_wanted)

\* While nothing befell the counterpart (it did not stop, no datagram between the two was lost, it was never taken as
\* not answering) and it is to make the value, and the value has not held the fetcher up for a period, no other node
\* gave it: the fetcher stayed on the plan, whatever it heard of the others
OnlyCounterpartProvides ==
    (will_produce[CounterpartNode] /\ ~counterpart_faulted /\ ~was_blocked) => gave_value \subseteq {CounterpartNode}

\* a node's copy of the fetcher's list is what the fetcher said in that version: nothing is added to it, nothing stays
\* of a version before
KeptIsWhatWasSaid == \A x \in Nodes : kept_ask[x] = said_history[x][kept_version[x] + 1]

\* a node gives the value once, and again only as often as what it gave was lost: saying the list again, or asking
\* by name while what was given is on its way, brings nothing twice
ProvidedOnce == \A x \in Nodes : give_count[x] <= 1 + lost_gives[x]

=============================================================================
