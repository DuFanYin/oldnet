-------------------------------- MODULE Head --------------------------------
(***************************************************************************)
(* A request's head, and the lane it is computed in. The head is what the  *)
(* others go on by: the request itself, its admission, the tokens made of  *)
(* it, and whether it ended. Each node that hears of an admission keeps a  *)
(* head of it in its storage, so a node that starts again has it, and a    *)
(* node that lacks it has it of any other that does.                       *)
(*                                                                         *)
(* What a node is told (the lane's last admission, how many tokens were    *)
(* made, which requests ended) only grows, and two copies join: the        *)
(* admission of the greater number stands (of the same number, the request *)
(* of the greater name), the more tokens stand, and ended is ended. A      *)
(* requester has one request at a time and numbers them upwards, so a word *)
(* of its request numbered i also says that its requests below i ended.    *)
(*                                                                         *)
(* A lane is where a request is computed, not where it waits for its       *)
(* requester: once its last token is made the lane is empty, and the       *)
(* answer stays in the heads until the requester takes it. A coordinator   *)
(* admits a request into a lane that is empty in its own head, under a     *)
(* number one greater than any it knows once it has heard every node it    *)
(* takes as up (settled); it writes the head first, and tells the          *)
(* requester the request is accepted once every node it takes as up has    *)
(* written it too. Whether a requester speaks is in no decision: from      *)
(* "accepted" on, the network does not rely on it.                         *)
(*                                                                         *)
(* No time and no messages, only the order of events. To hear is an act:   *)
(* a node joins into its head what another that is up, on the same side    *)
(* of a cut, holds (what is told travels on every datagram; the request    *)
(* itself and the tokens are asked for by name and come, Taken). To        *)
(* compute is an act too, always possible for a node on no coordinator's   *)
(* role whose head has the lane's request live: how the values it is made  *)
(* of are not lost is another model's.                                     *)
(*                                                                         *)
(* One lane: what lanes share (the shards, the role, the list of who holds *)
(* what) is other models'; the rules here are a lane's own.                *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,       \* nodes 0 .. N - 1; any of them may hold the coordinator's role
    R,       \* requesters 0 .. R - 1
    Q,       \* a requester numbers its requests 1 .. Q
    T,       \* the tokens of a request
    K,       \* admission numbers go up to K
    F,       \* at most F stops
    MORTAL,  \* the nodes that may stop
    CUTS,    \* at most CUTS times the nodes are parted into two sides
    WP       \* at most WP storages emptied

VARIABLES
    up,        \* up[n]: n runs
    side,      \* side[n]: the side of a cut n is on (0 or 1); all on 0 when there is no cut
    role,      \* the nodes that hold the coordinator's role
    head,      \* head[n]: what n knows of the lane and its requests, in its storage
    want,      \* want[q]: the number of requester q's request (0: none yet)
    saying,    \* saying[q]: q is saying "I am waiting" for it
    finished,  \* finished[q]: q took all its tokens
    accepted,  \* (a record) the requests a coordinator told their requesters it accepted
    accRow,    \* (a record) accRow[r]: the admission r was last accepted under
    stops, cuts, wipes

vars == <<up, side, role, head, want, saying, finished, accepted, accRow, stops, cuts, wipes>>
world == <<up, side, role, stops, cuts, wipes>>
requester == <<want, saying, finished>>
records == <<accepted, accRow>>

Nodes == 0 .. N - 1
Requesters == 0 .. R - 1
\* a request's name: its requester and its number
Requests == Requesters \X (1 .. Q)
Max(a, b) == IF a < b THEN b ELSE a
MaxOf(S) == CHOOSE x \in S : \A y \in S : y <= x

\* names are ordered: by requester, then by number
NoRequest == <<-1, 0>>
NameLess(a, b) == a[1] < b[1] \/ (a[1] = b[1] /\ a[2] < b[2])
\* an admission (a row): its number and the request
NoRow == [k |-> 0, r |-> NoRequest]
Rows == {NoRow} \cup [k : 1 .. K, r : Requests]
RowLess(a, b) == a.k < b.k \/ (a.k = b.k /\ NameLess(a.r, b.r))
RowLeq(a, b) == a = b \/ RowLess(a, b)
RowMax(a, b) == IF RowLess(a, b) THEN b ELSE a

-----------------------------------------------------------------------------
(* The head                                                                *)

\* adm: the lane's last admission; ended[q]: q's requests up to this number ended; tok[r]: the tokens of r it holds;
\* body: the requests it holds the request itself of
Empty == [adm |-> NoRow, ended |-> [q \in Requesters |-> 0], tok |-> [r \in Requests |-> 0], body |-> {}]

IsEnded(h, r) == r[2] <= h.ended[r[1]]

\* a word of q's request numbered i says that q's requests below i ended; a node lets go of the request itself and the
\* tokens of an ended request, and keeps the lane's last admission, whose request it knows as ended
Normalize(h) ==
    LET named == h.body \cup (IF h.adm.k > 0 THEN {h.adm.r} ELSE {})
        e == [q \in Requesters |-> MaxOf({h.ended[q]} \cup {x[2] - 1 : x \in {y \in named : y[1] = q}})]
    IN [adm |-> h.adm, ended |-> e,
        tok |-> [r \in Requests |-> IF r[2] <= e[r[1]] THEN 0 ELSE h.tok[r]],
        body |-> {r \in h.body : r[2] > e[r[1]]}]

JoinEnded(a, b) == [q \in Requesters |-> Max(a[q], b[q])]
\* two copies join: the greater admission stands, the more tokens, ended is ended
Join(a, b) ==
    Normalize([adm |-> RowMax(a.adm, b.adm), ended |-> JoinEnded(a.ended, b.ended),
               tok |-> [r \in Requests |-> Max(a.tok[r], b.tok[r])], body |-> a.body \cup b.body])

\* the lane's request is computed: admitted, not ended, its last token not made, as h has it
Computing(h) == h.adm.k > 0 /\ ~IsEnded(h, h.adm.r) /\ h.tok[h.adm.r] < T

\* what a node has of its head when it starts again: all of it, from its storage
Recover(h) == h

-----------------------------------------------------------------------------
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ side = [n \in Nodes |-> 0]
    /\ role = {N - 1}
    /\ head = [n \in Nodes |-> Empty]
    /\ want = [q \in Requesters |-> 0]
    /\ saying = [q \in Requesters |-> FALSE]
    /\ finished = [q \in Requesters |-> FALSE]
    /\ accepted = {}
    /\ accRow = [r \in Requests |-> NoRow]
    /\ stops = 0 /\ cuts = 0 /\ wipes = 0

\* n and m hear one another: both up, on the same side
Hears(n, m) == up[n] /\ up[m] /\ side[n] = side[m]

\* n hears m: what m holds joins into n's head
Hear(n, m) ==
    /\ n # m /\ Hears(n, m) /\ Join(head[n], head[m]) # head[n]
    /\ head' = [head EXCEPT ![n] = Join(head[n], head[m])]
    /\ UNCHANGED <<world, requester, records>>

\* n, on no coordinator's role, computes the lane's request as its head has it: one token more, into its head
Make(n) ==
    /\ up[n] /\ n \notin role /\ Computing(head[n]) /\ head[n].adm.r \in head[n].body
    /\ head' = [head EXCEPT ![n].tok[head[n].adm.r] = @ + 1]
    /\ UNCHANGED <<world, requester, records>>

-----------------------------------------------------------------------------
(* The coordinator                                                         *)

\* c has heard every node it takes as up: it knows no greater admission, nothing more ended
Settled(c) ==
    \A m \in Nodes : Hears(c, m) =>
        RowLeq(head[m].adm, head[c].adm) /\ \A q \in Requesters : head[m].ended[q] <= head[c].ended[q]

\* the lane is empty in c's head: never admitted, or its request ended, or all its tokens are made and in c's head
Free(c) == ~Computing(head[c])
\* a request to admit: neither ended nor computed to its last token, as c's head has it
Admissible(c, r) == ~IsEnded(head[c], r) /\ head[c].tok[r] < T
\* the number of an admission: one greater than any c knows
Number(c) == head[c].adm.k + 1

\* c hears requester q, which is saying it waits for its request: what that says of q's requests below it
HearWaiting(c, q) ==
    /\ c \in role /\ up[c] /\ saying[q] /\ head[c].ended[q] < want[q] - 1
    /\ head' = [head EXCEPT ![c] = Normalize([@ EXCEPT !.ended[q] = want[q] - 1])]
    /\ UNCHANGED <<world, requester, records>>

\* c, settled, admits r, whose requester says it waits for it, into the lane empty in c's head: c writes the head
Admit(c, r) ==
    /\ c \in role /\ up[c] /\ Settled(c)
    /\ saying[r[1]] /\ want[r[1]] = r[2]
    /\ Admissible(c, r) /\ Free(c) /\ Number(c) <= K
    /\ head' = [head EXCEPT ![c] = Normalize([@ EXCEPT !.adm = [k |-> Number(c), r |-> r], !.body = @ \cup {r}])]
    /\ UNCHANGED <<world, requester, records>>

\* every node c takes as up has written the head of c's last admission
AllWrote(c) == \A m \in Nodes : Hears(c, m) => head[m].adm = head[c].adm /\ head[c].adm.r \in head[m].body

\* c tells the requester its request is accepted: from here on the network does not rely on the requester
Accept(c) ==
    /\ c \in role /\ up[c] /\ head[c].adm.k > 0 /\ AllWrote(c)
    /\ LET r == head[c].adm.r IN
       /\ r \notin accepted \/ accRow[r] # head[c].adm \/ (saying[r[1]] /\ want[r[1]] = r[2])
       /\ accepted' = accepted \cup {r}
       /\ accRow' = [accRow EXCEPT ![r] = head[c].adm]
       /\ saying' = IF want[r[1]] = r[2] THEN [saying EXCEPT ![r[1]] = FALSE] ELSE saying
    /\ UNCHANGED <<world, head, want, finished>>

\* no coordinator is heard: n takes the role
TakeOver(n) ==
    /\ up[n] /\ n \notin role /\ \A c \in role : ~Hears(n, c)
    /\ role' = role \cup {n}
    /\ UNCHANGED <<up, side, head, stops, cuts, wipes, requester, records>>

\* c hears a coordinator of a greater id: it steps down
StepDown(c) ==
    /\ c \in role /\ \E d \in role : d > c /\ Hears(c, d)
    /\ role' = role \ {c}
    /\ UNCHANGED <<up, side, head, stops, cuts, wipes, requester, records>>

-----------------------------------------------------------------------------
(* The requester: nothing it does is taken to happen                        *)

\* q's requests up to this number it ended: those below the one it wants, and that one once it took all its tokens
EndedBy(q) == IF finished[q] THEN want[q] ELSE want[q] - 1

\* q starts its next request: the one before ends
Start(q) ==
    /\ want[q] < Q
    /\ want' = [want EXCEPT ![q] = @ + 1]
    /\ saying' = [saying EXCEPT ![q] = TRUE]
    /\ finished' = [finished EXCEPT ![q] = FALSE]
    /\ UNCHANGED <<world, head, records>>

\* q says "I am waiting" again
Resay(q) ==
    /\ want[q] > 0 /\ ~finished[q] /\ ~saying[q]
    /\ saying' = [saying EXCEPT ![q] = TRUE]
    /\ UNCHANGED <<world, head, want, finished, records>>

\* q takes its tokens of a node that is up and holds them all
Finish(q) ==
    /\ want[q] > 0 /\ ~finished[q] /\ \E n \in Nodes : up[n] /\ head[n].tok[<<q, want[q]>>] = T
    /\ finished' = [finished EXCEPT ![q] = TRUE]
    /\ saying' = [saying EXCEPT ![q] = FALSE]
    /\ UNCHANGED <<world, head, want, records>>

\* q tells coordinator c what it ended
SayEnded(q, c) ==
    /\ c \in role /\ up[c] /\ EndedBy(q) > head[c].ended[q]
    /\ head' = [head EXCEPT ![c] = Normalize([@ EXCEPT !.ended[q] = EndedBy(q)])]
    /\ UNCHANGED <<world, requester, records>>

-----------------------------------------------------------------------------
(* Faults                                                                  *)

Stop(n) ==
    /\ n \in MORTAL /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ role' = role \ {n}
    /\ stops' = stops + 1
    /\ UNCHANGED <<side, head, cuts, wipes, requester, records>>

\* n starts again, on no role, with what it recovers of its head
Restart(n) ==
    /\ ~up[n]
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ head' = [head EXCEPT ![n] = Recover(@)]
    /\ UNCHANGED <<side, role, stops, cuts, wipes, requester, records>>

\* n's storage is emptied, n up or down
Wipe(n) ==
    /\ wipes < WP /\ head[n] # Empty
    /\ head' = [head EXCEPT ![n] = Empty]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<up, side, role, stops, cuts, requester, records>>

\* the nodes of S are cut off from the others
Cut(S) ==
    /\ cuts < CUTS /\ \A n \in Nodes : side[n] = 0
    /\ side' = [n \in Nodes |-> IF n \in S THEN 1 ELSE 0]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, role, head, stops, wipes, requester, records>>

Heal ==
    /\ \E n \in Nodes : side[n] # 0
    /\ side' = [n \in Nodes |-> 0]
    /\ UNCHANGED <<up, role, head, stops, cuts, wipes, requester, records>>

-----------------------------------------------------------------------------
Next ==
    \/ \E n, m \in Nodes : Hear(n, m)
    \/ \E n \in Nodes : Make(n) \/ Accept(n) \/ TakeOver(n) \/ StepDown(n) \/ Stop(n) \/ Restart(n) \/ Wipe(n)
    \/ \E c \in Nodes, r \in Requests : Admit(c, r)
    \/ \E c \in Nodes, q \in Requesters : HearWaiting(c, q) \/ SayEnded(q, c)
    \/ \E S \in (SUBSET Nodes) \ {{}, Nodes} : Cut(S)
    \/ Heal
    \/ \E q \in Requesters : Start(q) \/ Resay(q) \/ Finish(q)

\* the network's acts are taken when they go on being possible; a node that stopped starts again; a cut heals. Nothing
\* of the requester's is
Fairness ==
    /\ \A n, m \in Nodes : WF_vars(Hear(n, m))
    /\ \A n \in Nodes : WF_vars(Make(n)) /\ WF_vars(Accept(n)) /\ WF_vars(StepDown(n)) /\ WF_vars(Restart(n))
    /\ \A c \in Nodes, r \in Requests : WF_vars(Admit(c, r))
    /\ \A c \in Nodes, q \in Requesters : WF_vars(HearWaiting(c, q))
    /\ WF_vars(\E n \in Nodes : TakeOver(n))
    /\ WF_vars(Heal)

Spec == Init /\ [][Next]_vars /\ Fairness

-----------------------------------------------------------------------------
(* Properties                                                              *)

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ side \in [Nodes -> {0, 1}] /\ role \subseteq Nodes
    /\ \A n \in Nodes : head[n].adm \in Rows /\ head[n].ended \in [Requesters -> 0 .. Q]
                        /\ head[n].tok \in [Requests -> 0 .. T] /\ head[n].body \subseteq Requests
    /\ want \in [Requesters -> 0 .. Q] /\ saying \in [Requesters -> BOOLEAN] /\ finished \in [Requesters -> BOOLEAN]
    /\ accepted \subseteq Requests /\ accRow \in [Requests -> Rows]

\* r is computed to its last token, which is in a node's storage
Done(r) == \E n \in Nodes : head[n].tok[r] = T
\* r's requester ended it
Ended(r) == r[2] < want[r[1]] \/ (r[2] = want[r[1]] /\ finished[r[1]])

\* an accepted request is computed to its last token, or its requester ends it: whether the requester speaks or not
Live == \A r \in Requests : r \in accepted ~> (Done(r) \/ Ended(r))

\* a requester that says it waits is in the end told its request is accepted, or the request is computed
Heard == \A q \in Requesters : saying[q] ~> (~saying[q] \/ Done(<<q, want[q]>>))

\* one request in the lane at a time: while an accepted request is neither computed nor ended, no node holds an
\* admission of another request above the one it was accepted under
LaneKept ==
    \A r \in accepted : (~Done(r) /\ ~Ended(r)) =>
        \A n \in Nodes : head[n].adm.r = r \/ RowLeq(head[n].adm, accRow[r])

\* what a node is told only grows: its lane's admission and the tokens of a request that did not end (unless its
\* storage is emptied)
ToldGrows ==
    [][\A n \in Nodes : wipes' = wipes =>
         /\ RowLeq(head[n].adm, head'[n].adm)
         /\ \A r \in Requests : head[n].tok[r] <= head'[n].tok[r] \/ IsEnded(head'[n], r)]_vars

\* an ended request is not brought back to life: a node that knows it ended knows it ever after (unless its storage
\* is emptied)
EndedStays == [][\A n \in Nodes, q \in Requesters : wipes' = wipes => head[n].ended[q] <= head'[n].ended[q]]_vars

\* that a request ended comes to every node that is up
ToldAll == \A r \in Requests : (\E n \in Nodes : IsEnded(head[n], r)) ~> (\A n \in Nodes : up[n] => IsEnded(head[n], r))

=============================================================================
