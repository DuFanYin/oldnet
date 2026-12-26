-------------------------------- MODULE Queue --------------------------------
(***************************************************************************)
(* A request's head, and a lane in which requests wait their turn instead  *)
(* of being pushed out of it. Each node keeps in its storage the head of   *)
(* every request it heard was admitted: the request itself, its row (the   *)
(* number it was admitted under), the tokens made of it, and which         *)
(* requests ended. A request a node holds the request itself and a row     *)
(* of, neither computed to its last token nor ended, is queued at that     *)
(* node. The node computes the one of its queue whose row comes first      *)
(* (the least number, of the same number the least name); the others      *)
(* wait, their heads kept, and to change what it computes a node lets go   *)
(* of its run (the KV cache) alone. Two rows of one request join to the    *)
(* one that comes first; rows of different requests each stand.            *)
(*                                                                         *)
(* A row of a request not ended counts only with the request itself: a     *)
(* node takes a row it hears together with the request itself, of the node *)
(* that says it, or not at all. What a node puts in its storage is written *)
(* later: it says, gives and is counted for only what is written, and a    *)
(* stop loses what was put and not written.                                *)
(*                                                                         *)
(* Who admits is a switch (ANY). Off: a coordinator, settled, admits a     *)
(* request into the lane when nothing is queued in its own head, and says  *)
(* "accepted" once every node it takes as up wrote the request and its     *)
(* row. On: there is no role; a node that hears a requester gives its      *)
(* request a row, one greater than any it saw, once it heard one other     *)
(* node; the node the requester talks to says "accepted" once M other      *)
(* nodes it hears wrote the request and its row.                           *)
(*                                                                         *)
(* No time and no messages, only the order of events. To hear is an act:   *)
(* a node joins into its head what another that is up, on the same side    *)
(* of a cut, says: the row of the request that one computes (with the      *)
(* request itself), the tokens of the requests the hearer holds a row of   *)
(* (asked for by name, Taken), which requests ended (relayed) and the      *)
(* greatest number. A token is made by S nodes at once (one a shard), up,  *)
(* on one side, on no role, each computing the request. With S = 1 a node  *)
(* computes what its queue puts first at each step; with S > 1 each node   *)
(* holds a run of its own and takes up another as a step of its own, so    *)
(* the nodes that are to make a token together may hold different runs.    *)
(*                                                                         *)
(* One lane, one stage of S shards, any node on any shard: what lanes      *)
(* share and where nodes are is other models'.                             *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,       \* nodes 0 .. N - 1
    R,       \* requesters 0 .. R - 1
    Q,       \* a requester numbers its requests 1 .. Q
    T,       \* the tokens of a request
    K,       \* row numbers go up to K
    S,       \* the nodes a token takes: S up nodes of one side, on no role, each computing the request
    ANY,     \* TRUE: any node that hears a requester gives its request a row; FALSE: a coordinator admits
    M,       \* with ANY: the other nodes that must have written a request and its row before "accepted"
    QC,      \* with ANY: a node gives no row while QC requests are queued at it
    TALKALL, \* with ANY: TRUE, a requester talks to every node; FALSE, requester q to node q % N alone
    LATE,    \* TRUE: what a node puts is written later; FALSE: at once (for a world with no stop, where it is the same)
    ENDS,    \* TRUE: a requester takes its tokens and says what it ended; FALSE: never (every request is wanted)
    KEPT,    \* of how many requesters a node remembers what they ended (R: of every one, which is the rule)
    TOLD,    \* of how many requesters a node says at once what they ended (R: of every one)
    F,       \* at most F stops
    MORTAL,  \* the nodes that may stop
    CUTS,    \* at most CUTS times the nodes are parted into two sides
    WP       \* at most WP storages emptied

ASSUME LATE \/ F = 0
ASSUME KEPT \in 1 .. R /\ TOLD \in 1 .. R

VARIABLES
    up,        \* up[n]: n runs
    side,      \* side[n]: the side of a cut n is on (0 or 1); all on 0 when there is no cut
    role,      \* the nodes that hold the coordinator's role (none with ANY)
    mem,       \* mem[n]: n's head as n holds it: what it put in its storage, written or not; n acts on it
    disk,      \* disk[n]: n's head as written in its storage: what n says, gives and is counted for
    run,       \* run[n]: with S > 1, the request whose run (KV cache) n holds
    heard,     \* heard[n]: n heard another node since its storage was last emptied (kept in its storage)
    gone,      \* gone[n] (a record): the requests n let go of as ended, or wrote that they ended, since its storage was
               \* last emptied
    want,      \* want[q]: the number of requester q's request (0: none yet)
    saying,    \* saying[q]: q is talking, saying it wants its request
    took,      \* took[r]: the tokens of request r its requester took, from the first on
    accepted,  \* (a record) the requests whose requesters were told "accepted"
    stops, cuts, wipes

vars == <<up, side, role, mem, disk, run, heard, gone, want, saying, took, accepted, stops, cuts, wipes>>
world == <<up, side, role, stops, cuts, wipes>>
requester == <<want, saying, took>>
node == <<mem, disk, run, heard, gone>>

Nodes == 0 .. N - 1
Requesters == 0 .. R - 1
\* a request's name: its requester and its number
Requests == Requesters \X (1 .. Q)
Max(a, b) == IF a < b THEN b ELSE a
Min(a, b) == IF a < b THEN a ELSE b
MaxOf(X) == CHOOSE x \in X : \A y \in X : y <= x
\* the sets of nodes that make a token together
Groups == {G \in SUBSET Nodes : Cardinality(G) = S}

\* names are ordered: by requester, then by number
NoRequest == <<-1, 0>>
NameLess(a, b) == a[1] < b[1] \/ (a[1] = b[1] /\ a[2] < b[2])
\* a row: its number and the request; rows are ordered by number, then by name
NoRow == [k |-> 0, r |-> NoRequest]
Rows == {NoRow} \cup [k : 1 .. K, r : Requests]
RowLess(a, b) == a.k < b.k \/ (a.k = b.k /\ NameLess(a.r, b.r))
RowMax(a, b) == IF RowLess(a, b) THEN b ELSE a

-----------------------------------------------------------------------------
(* The head                                                                *)

\* adm[r]: the number of r's row (0: none); body: the requests whose request itself it holds; tok[r]: the tokens of r
\* it holds; ended[q]: q's requests up to this number ended; top: the greatest number it saw; low: a floor, below which
\* rows are let go (the rule keeps none: it stays NoRow; the broken variant floor raises it)
Empty == [adm |-> [r \in Requests |-> 0], body |-> {}, tok |-> [r \in Requests |-> 0],
          ended |-> [q \in Requesters |-> 0], top |-> 0, low |-> NoRow]

IsEnded(h, r) == r[2] <= h.ended[r[1]]
RowOf(h, r) == [k |-> h.adm[r], r |-> r]
\* h holds the request itself and a row of r
Has(h, r) == h.adm[r] > 0 /\ r \in h.body

\* a row of a request not ended counts only with the request itself: it is heard with it and queued with it
WithBody == TRUE

\* r is queued in h: a row, the request itself, its last token not made, not ended
Queued(h, r) == h.adm[r] > 0 /\ (WithBody => r \in h.body) /\ h.tok[r] < T /\ ~IsEnded(h, r)
Queue(h) == {r \in Requests : Queued(h, r)}
\* the request of h's queue whose row comes first
First(h) ==
    IF Queue(h) = {} THEN NoRequest
    ELSE CHOOSE r \in Queue(h) : \A x \in Queue(h) : x = r \/ RowLess(RowOf(h, r), RowOf(h, x))
\* the request node n is to compute, as head h has it: the first of its queue
LaneOf(n, h) == First(h)

\* what h says ended: what it was told, and, since a requester has one request at a time and numbers them upwards, a
\* row or the request itself of q's request numbered i says that q's requests below i ended
EndedOf(h) ==
    LET named == {r \in Requests : h.adm[r] > 0 \/ r \in h.body}
    IN [q \in Requesters |-> MaxOf({h.ended[q]} \cup {x[2] - 1 : x \in {y \in named : y[1] = q}})]

\* a node lets go of the head of an ended request: its row, the request itself, its tokens
Normalize(h) ==
    LET e == EndedOf(h)
        live(r) == r[2] > e[r[1]]
    IN [adm |-> [r \in Requests |-> IF live(r) THEN h.adm[r] ELSE 0],
        body |-> {r \in h.body : live(r)},
        tok |-> [r \in Requests |-> IF live(r) THEN h.tok[r] ELSE 0],
        ended |-> e, top |-> h.top, low |-> h.low]

\* A node remembers what ended of every requester (KEPT = R): a number a requester, in its storage, never let go of.
\* With a bound on it (KEPT < R), of more requesters than KEPT that it holds nothing of, it remembers those it heard of
\* last, and is as if never told of the others. h: its head before, g: with what it heard
Later(h, g, q, p) ==
    LET new(x) == g.ended[x] > h.ended[x]
    IN (new(q) /\ ~new(p)) \/ (new(q) = new(p) /\ q > p)
Remember(h, g) ==
    LET loose == {q \in Requesters : g.ended[q] > 0 /\ \A r \in Requests : r[1] = q => g.adm[r] = 0 /\ r \notin g.body}
        over == {q \in loose : Cardinality({x \in loose \ {q} : Later(h, g, x, q)}) >= KEPT}
    IN IF KEPT >= R THEN g
       ELSE [g EXCEPT !.ended = [q \in Requesters |-> IF q \in over THEN 0 ELSE @[q]]]

\* two rows of one request join to the one that comes first, the smaller number
RowJoin(a, b) == IF a = 0 THEN b ELSE IF b = 0 THEN a ELSE Min(a, b)
\* ended is ended, relayed
JoinEnded(a, b) == [q \in Requesters |-> Max(a[q], b[q])]

\* what node m says, as written
Said(m) == disk[m]

\* the requesters of which a node, s, says at once what they ended to another, h: any TOLD of them, so that each has its
\* turn
Telling(h, s) == IF TOLD >= R THEN {Requesters} ELSE {X \in SUBSET Requesters : Cardinality(X) = TOLD}
\* or of those alone a request of whom the other holds: an answer to its saying so. Then a node that holds nothing of a
\* request may never learn that it ended (ToldAll does not hold, and is not needed: LetGoAtRest)
TellingHeld(h, s) == {{q \in Requesters : \E r \in Requests : r[1] = q /\ h.adm[r] > 0}}

\* h, the head of a node, once it hears s, what node m says: the row of the request m is to compute and (as it is
\* written, m has it) the request itself; the tokens of the requests the hearer holds a row of; what the requesters of X
\* ended; the greatest number
Hearing(h, m, s, X) ==
    LET r == LaneOf(m, s)
        e == JoinEnded(h.ended, [q \in Requesters |-> IF q \in X THEN s.ended[q] ELSE 0])
        take == r # NoRequest /\ r[2] > e[r[1]]
        adm == IF take THEN [h.adm EXCEPT ![r] = RowJoin(@, s.adm[r])] ELSE h.adm
        body == IF take /\ WithBody THEN h.body \cup {r} ELSE h.body
        heeded == Normalize([adm |-> adm, body |-> body,
                             tok |-> [x \in Requests |-> IF adm[x] > 0 THEN Max(h.tok[x], s.tok[x]) ELSE h.tok[x]],
                             ended |-> e, top |-> Max(h.top, s.top), low |-> RowMax(h.low, s.low)])
    IN Remember(h, heeded)

\* what n lets go of when it stops computing r, which is still queued, for another request: nothing of the head (its
\* run, the KV cache, goes by itself)
Displace(h, r) == h

\* n computes r: with S = 1, r is first in its queue; with S > 1, it holds r's run
Computes(n, r) == IF S = 1 THEN LaneOf(n, mem[n]) = r ELSE run[n] = r

\* q took all the tokens of its request
Finished(q) == want[q] > 0 /\ took[<<q, want[q]>>] = T
\* r's requester ended it
Ended(r) == r[2] < want[r[1]] \/ (r[2] = want[r[1]] /\ Finished(r[1]))
\* what n let go of as ended, once d is what it has written
GoneBy(n, d) == gone[n] \cup {r \in Requests : IsEnded(d, r) \/ (Ended(r) /\ disk[n].adm[r] > 0 /\ d.adm[r] = 0)}

\* the nodes' heads become X: what is put, written later or at once
Put(X) ==
    /\ mem' = X /\ disk' = IF LATE THEN disk ELSE X
    /\ gone' = IF LATE THEN gone ELSE [n \in Nodes |-> GoneBy(n, X[n])]

-----------------------------------------------------------------------------
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ side = [n \in Nodes |-> 0]
    /\ role = IF ANY THEN {} ELSE {N - 1}
    /\ mem = [n \in Nodes |-> Empty]
    /\ disk = [n \in Nodes |-> Empty]
    /\ run = [n \in Nodes |-> NoRequest]
    /\ heard = [n \in Nodes |-> FALSE]
    /\ gone = [n \in Nodes |-> {}]
    /\ want = [q \in Requesters |-> 0]
    /\ saying = [q \in Requesters |-> FALSE]
    /\ took = [r \in Requests |-> 0]
    /\ accepted = {}
    /\ stops = 0 /\ cuts = 0 /\ wipes = 0

\* n and m hear one another: both up, on the same side
Hears(n, m) == up[n] /\ up[m] /\ side[n] = side[m]

\* n hears m
Hear(n, m) ==
    /\ n # m /\ Hears(n, m)
    /\ \E X \in Telling(mem[n], Said(m)) : LET h == Hearing(mem[n], m, Said(m), X) IN
       /\ h # mem[n] \/ (ANY /\ ~heard[n])
       /\ Put([mem EXCEPT ![n] = h])
    /\ heard' = IF ANY THEN [heard EXCEPT ![n] = TRUE] ELSE heard
    /\ UNCHANGED <<world, run, requester, accepted>>

\* what n put is written: its storage answers
Write(n) ==
    /\ LATE /\ up[n] /\ disk[n] # mem[n]
    /\ disk' = [disk EXCEPT ![n] = mem[n]]
    /\ gone' = [gone EXCEPT ![n] = GoneBy(n, mem[n])]
    /\ UNCHANGED <<world, mem, run, heard, requester, accepted>>

\* with S > 1: n, on no role, takes up the run of the request it is to compute, letting go of the run it held
Switch(n) ==
    /\ S > 1 /\ up[n] /\ n \notin role /\ run[n] # LaneOf(n, mem[n])
    /\ run' = [run EXCEPT ![n] = LaneOf(n, mem[n])]
    /\ Put([mem EXCEPT ![n] = IF run[n] # NoRequest /\ Queued(@, run[n]) THEN Displace(@, run[n]) ELSE @])
    /\ UNCHANGED <<world, heard, requester, accepted>>

\* the nodes of G, up, on one side, on no role, each computing r, make r's next token, into their heads
Make(G, r) ==
    /\ \A g \in G : up[g] /\ g \notin role /\ Computes(g, r) /\ Queued(mem[g], r) /\ r \in mem[g].body
    /\ \A g, x \in G : side[g] = side[x] /\ mem[g].tok[r] = mem[x].tok[r]
    /\ Put([n \in Nodes |-> IF n \in G THEN Normalize([mem[n] EXCEPT !.tok[r] = @ + 1]) ELSE mem[n]])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

-----------------------------------------------------------------------------
(* Admission                                                               *)

\* the number of a new row: one greater than any the head saw
Number(h) == h.top + 1
\* r may be given a row in h: it holds no row of it, and r is neither ended nor computed to its last token
Admissible(h, r) == h.adm[r] = 0 /\ ~IsEnded(h, r) /\ h.tok[r] < T
\* the row is given: the request itself (the requester's) and the row, put in the storage together
Admitted(h, r) == Normalize([h EXCEPT !.adm[r] = Number(h), !.body = @ \cup {r}, !.top = Max(@, Number(h))])

\* the coordinator's: c has heard every node it takes as up: it knows no greater number, nothing more ended
Settled(c) ==
    \A m \in Nodes : Hears(c, m) =>
        Said(m).top <= mem[c].top /\ \A q \in Requesters : Said(m).ended[q] <= mem[c].ended[q]
\* or of the numbers alone, where a node is told what ended only of the requests it holds
SettledOfNumbers(c) == \A m \in Nodes : Hears(c, m) => Said(m).top <= mem[c].top
\* the coordinator's: nothing is queued in its head
Free(c) == LaneOf(c, mem[c]) = NoRequest

\* coordinator c, settled, with nothing queued in its head, admits r, whose requester says it wants it
Admit(c, r) ==
    /\ ~ANY /\ c \in role /\ up[c] /\ Settled(c) /\ Free(c)
    /\ saying[r[1]] /\ want[r[1]] = r[2]
    /\ Admissible(mem[c], r) /\ Number(mem[c]) <= K
    /\ Put([mem EXCEPT ![c] = Admitted(@, r)])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

\* any node's: n may give a row once it heard one other node (and learnt the numbers it saw)
MayGive(n) == heard[n]

\* requester q talks to node n: with ANY, every node or one; else the coordinator
Talks(q, n) == IF ANY THEN TALKALL \/ n = q % N ELSE n \in role

\* n hears requester q say it wants r, and gives r a row
Give(n, r) ==
    /\ ANY /\ up[n] /\ MayGive(n) /\ Talks(r[1], n)
    /\ saying[r[1]] /\ want[r[1]] = r[2]
    /\ Admissible(mem[n], r) /\ Cardinality(Queue(mem[n])) < QC /\ Number(mem[n]) <= K
    /\ Put([mem EXCEPT ![n] = Admitted(@, r)])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

\* "written": with ANY, M other nodes n hears wrote r and its row; else every node n takes as up did
Wrote(n, r) ==
    IF ANY THEN Cardinality({m \in Nodes \ {n} : Hears(n, m) /\ Has(Said(m), r)}) >= M
    ELSE \A m \in Nodes : Hears(n, m) => Has(Said(m), r)

\* n, which wrote r and its row, tells r's requester, talking to it, that r is accepted: from here on the network does
\* not rely on the requester, which falls silent
Accept(n, r) ==
    /\ up[n] /\ Talks(r[1], n) /\ r \notin accepted
    /\ saying[r[1]] /\ want[r[1]] = r[2]
    /\ Has(Said(n), r) /\ Wrote(n, r)
    /\ accepted' = accepted \cup {r}
    /\ saying' = [saying EXCEPT ![r[1]] = FALSE]
    /\ UNCHANGED <<world, node, want, took>>

\* no coordinator is heard: n takes the role (and lets go of its run)
TakeOver(n) ==
    /\ ~ANY /\ up[n] /\ n \notin role /\ \A c \in role : ~Hears(n, c)
    /\ role' = role \cup {n}
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ UNCHANGED <<up, side, stops, cuts, wipes, mem, disk, heard, gone, requester, accepted>>

\* c hears a coordinator of a greater id: it steps down
StepDown(c) ==
    /\ c \in role /\ \E d \in role : d > c /\ Hears(c, d)
    /\ role' = role \ {c}
    /\ UNCHANGED <<up, side, stops, cuts, wipes, node, requester, accepted>>

-----------------------------------------------------------------------------
(* The requester: nothing it does is taken to happen                        *)

\* q's requests up to this number it ended: those below the one it wants, and that one once it took all its tokens
EndedBy(q) == IF Finished(q) THEN want[q] ELSE want[q] - 1

\* q starts its next request: the one before ends
Start(q) ==
    /\ want[q] < Q
    /\ want' = [want EXCEPT ![q] = @ + 1]
    /\ saying' = [saying EXCEPT ![q] = TRUE]
    /\ UNCHANGED <<world, node, took, accepted>>

\* q talks again
Resay(q) ==
    /\ want[q] > 0 /\ ~Finished(q) /\ ~saying[q]
    /\ saying' = [saying EXCEPT ![q] = TRUE]
    /\ UNCHANGED <<world, node, want, took, accepted>>

\* q takes the next token of its request, of a node that is up and has it written; with the last it has done talking
Take(q) ==
    /\ ENDS /\ want[q] > 0 /\ ~Finished(q)
    /\ LET r == <<q, want[q]>> IN
        /\ \E n \in Nodes : up[n] /\ Said(n).tok[r] > took[r]
        /\ took' = [took EXCEPT ![r] = @ + 1]
        /\ saying' = [saying EXCEPT ![q] = @ /\ took[r] + 1 < T]
    /\ UNCHANGED <<world, node, want, accepted>>

\* n's head once requester q tells it that its requests up to number i ended
Heeding(n, q, i) == Remember(mem[n], Normalize([mem[n] EXCEPT !.ended[q] = i]))

\* n hears requester q, which says the number of the request it wants: q's requests below it ended
HearRequester(n, q) ==
    /\ up[n] /\ Talks(q, n) /\ saying[q] /\ mem[n].ended[q] < want[q] - 1
    /\ Put([mem EXCEPT ![n] = Heeding(n, q, want[q] - 1)])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

\* q tells a node it talks to what it ended
SayEnded(q, n) ==
    /\ ENDS /\ up[n] /\ Talks(q, n) /\ EndedBy(q) > mem[n].ended[q]
    /\ Put([mem EXCEPT ![n] = Heeding(n, q, EndedBy(q))])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

-----------------------------------------------------------------------------
(* Faults                                                                  *)

\* n stops: what it put and did not write is lost, and its run
Stop(n) ==
    /\ n \in MORTAL /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ role' = role \ {n}
    /\ stops' = stops + 1
    /\ mem' = [mem EXCEPT ![n] = disk[n]]
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ UNCHANGED <<side, cuts, wipes, disk, heard, gone, requester, accepted>>

\* n starts again, on no role, with what its storage holds
Restart(n) ==
    /\ ~up[n]
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<side, role, stops, cuts, wipes, node, requester, accepted>>

\* n's storage is emptied, n up or down: n has nothing of any head
Wipe(n) ==
    /\ wipes < WP /\ (mem[n] # Empty \/ disk[n] # Empty)
    /\ mem' = [mem EXCEPT ![n] = Empty]
    /\ disk' = [disk EXCEPT ![n] = Empty]
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ heard' = [heard EXCEPT ![n] = FALSE]
    /\ gone' = [gone EXCEPT ![n] = {}]
    /\ wipes' = wipes + 1
    /\ UNCHANGED <<up, side, role, stops, cuts, requester, accepted>>

\* the nodes of X are cut off from the others
Cut(X) ==
    /\ cuts < CUTS /\ \A n \in Nodes : side[n] = 0
    /\ side' = [n \in Nodes |-> IF n \in X THEN 1 ELSE 0]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, role, stops, wipes, node, requester, accepted>>

Heal ==
    /\ \E n \in Nodes : side[n] # 0
    /\ side' = [n \in Nodes |-> 0]
    /\ UNCHANGED <<up, role, stops, cuts, wipes, node, requester, accepted>>

\* n holds a row of r and not the request itself: it takes the request itself of a node that holds it. The rule never
\* comes to this (a row comes with the request itself, and so is never held without it); the broken variant row-alone
\* does
Fetch(n, m, r) ==
    /\ n # m /\ Hears(n, m) /\ mem[n].adm[r] > 0 /\ r \notin mem[n].body /\ r \in Said(m).body
    /\ Put([mem EXCEPT ![n].body = @ \cup {r}])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

-----------------------------------------------------------------------------
\* what the network does by itself, including that a node that stopped starts again and a cut heals
Network ==
    \/ \E n, m \in Nodes : Hear(n, m)
    \/ \E n, m \in Nodes, r \in Requests : Fetch(n, m, r)
    \/ \E n \in Nodes : Write(n) \/ Switch(n) \/ TakeOver(n) \/ StepDown(n) \/ Restart(n)
    \/ \E G \in Groups, r \in Requests : Make(G, r)
    \/ \E n \in Nodes, r \in Requests : Admit(n, r) \/ Give(n, r) \/ Accept(n, r)
    \/ \E n \in Nodes, q \in Requesters : HearRequester(n, q)
    \/ Heal

Next ==
    \/ Network
    \/ \E n \in Nodes : Stop(n) \/ Wipe(n)
    \* node 0 stays on side 0: a cut is a set of the other nodes (the same cut with the sides named the other way round
    \* is the same world)
    \/ \E X \in (SUBSET (Nodes \ {0})) \ {{}} : Cut(X)
    \/ \E q \in Requesters : Start(q) \/ Resay(q) \/ Take(q) \/ \E n \in Nodes : SayEnded(q, n)

\* the network's acts are taken when they go on being possible. Nothing of the requester's is, and no fault.
\*
\* Every behavior has finitely many steps that are not stutters: what a node holds only grows, to a bound (a row comes
\* or goes to a smaller number, the request itself and tokens come, what ended grows and lets the rest go, the greatest
\* number grows), a node's run and the role follow from it, the faults are bounded, and a requester has at most Q
\* requests, says each again at most once after "accepted" and ends each once. So one weak fairness for all the
\* network's acts is the same as one for each act (an act that went on being possible and was never taken would have
\* the network go on acting for ever), and a behavior comes to rest: a state in which the network can do nothing more,
\* where it stays unless the requester or a fault acts
Fairness == WF_vars(Network)

Spec == Init /\ [][Next]_vars /\ Fairness

\* the network can do nothing more
AtRest == ~ENABLED Network

-----------------------------------------------------------------------------
(* Properties                                                              *)

Heads == [adm : [Requests -> 0 .. K], body : SUBSET Requests, tok : [Requests -> 0 .. T],
          ended : [Requesters -> 0 .. Q], top : 0 .. K, low : Rows]

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ side \in [Nodes -> {0, 1}] /\ role \subseteq Nodes
    /\ mem \in [Nodes -> Heads] /\ disk \in [Nodes -> Heads]
    /\ run \in [Nodes -> Requests \cup {NoRequest}] /\ heard \in [Nodes -> BOOLEAN]
    /\ gone \in [Nodes -> SUBSET Requests]
    /\ want \in [Requesters -> 0 .. Q] /\ saying \in [Requesters -> BOOLEAN] /\ took \in [Requests -> 0 .. T]
    /\ accepted \subseteq Requests

\* r is computed to its last token, which is written in a node's storage
Done(r) == \E n \in Nodes : disk[n].tok[r] = T

\* an accepted request is computed to its last token, or its requester ends it: whether the requester speaks or not
Live == \A r \in Requests : r \in accepted ~> (Done(r) \/ Ended(r))

\* a requester that goes on talking is in the end told its request is accepted, or the request is computed
Heard == \A q \in Requesters : saying[q] ~> (~saying[q] \/ Done(<<q, want[q]>>))

\* no lane is taken for ever: in the end nothing is queued at any node that is up (a request queued is computed to its
\* last token or ended; requests are finitely many)
Drains == <>[](\A n \in Nodes : up[n] => Queue(mem[n]) = {})

\* what a node has written only grows (unless its storage is emptied): the greatest number; a request's row comes or
\* is joined to a smaller number, and its tokens grow, unless the request ended
RowGrows(a, b) == a = 0 \/ (b # 0 /\ b <= a)
ToldGrows ==
    [][\A n \in Nodes : wipes' = wipes =>
         /\ disk[n].top <= disk'[n].top
         /\ \A r \in Requests : IsEnded(disk'[n], r) \/
               (RowGrows(disk[n].adm[r], disk'[n].adm[r]) /\ disk[n].tok[r] <= disk'[n].tok[r])]_vars

\* an ended request is not brought back to life: a node that has written that it ended has it ever after (unless its
\* storage is emptied)
EndedStays == [][\A n \in Nodes, q \in Requesters : wipes' = wipes => disk[n].ended[q] <= disk'[n].ended[q]]_vars

\* the same as it is seen: a request a node let go of as ended does not come back to it (a node that forgets that it
\* ended would take it up again of one that comes back holding it, and compute it once more)
NoneRevived == \A n \in Nodes : \A r \in gone[n] : mem[n].adm[r] = 0

\* that a request ended comes to every node that is up
ToldAll == \A r \in Requests : (\E n \in Nodes : IsEnded(disk[n], r)) ~> (\A n \in Nodes : up[n] => IsEnded(disk[n], r))

\* The same four at rest. As every behavior comes to rest and may stay there for good (the requester silent, no more
\* faults), each of the four holds if and only if what it asks for holds in every state at rest (Live: given that what
\* is written of an accepted request's tokens is not emptied after it is done, else LiveAtRest asks more). These are
\* invariants, and are checked far faster than the four
LiveAtRest == AtRest => \A r \in accepted : Done(r) \/ Ended(r)
HeardAtRest == AtRest => \A q \in Requesters : saying[q] => Done(<<q, want[q]>>)
DrainsAtRest == AtRest => \A n \in Nodes : Queue(mem[n]) = {}
ToldAllAtRest ==
    AtRest => \A r \in Requests : (\E n \in Nodes : IsEnded(disk[n], r)) => \A n \in Nodes : IsEnded(disk[n], r)
\* what that is for: at rest no node holds a request that a node knows to have ended
LetGoAtRest ==
    AtRest => \A r \in Requests : (\E n \in Nodes : IsEnded(disk[n], r)) => \A n \in Nodes : disk[n].adm[r] = 0

\* a behavior comes to rest and stays there (what the invariants above stand on; checked where the worlds are small)
Rests == <>[]AtRest

\* What the requester of a request may observe (Ideal, ../../1-observed/ideal/): it gets the request's tokens one after
\* another, and every one of them if it goes on wanting that request and takes the tokens there are. Whether it goes on
\* talking is not asked: the network does not wait for it. That each token is right is not this model's: a value's name
\* fixes its bits
Observed(r) == INSTANCE Ideal WITH L <- T, delivered <- took[r], correct <- TRUE
IdealSafe == \A r \in Requests : Observed(r)!SafeSpec
IdealLive == \A r \in Requests : (<>[](want[r[1]] = r[2]) /\ WF_vars(Take(r[1]))) => Observed(r)!Answered

=============================================================================
