-------------------------------- MODULE Queue --------------------------------
(***************************************************************************)
(* A request's head, and a lane in which requests wait their turn instead  *)
(* of being pushed out of it. Each node keeps in its storage the head of   *)
(* every request it heard was admitted: the request itself, its row (the   *)
(* number it was admitted under), the tokens made of it, and which         *)
(* requests ended. A request a node holds the request itself and a row     *)
(* of, neither computed to its last token nor ended, is queued at that     *)
(* node. Of its queue a node computes the one whose row comes first (the   *)
(* least number, of the same number the least name), but for those a node  *)
(* that is up says it holds every token of: of such a one it takes the     *)
(* tokens, and does not compute it, unless the node that said so stops, is *)
(* emptied or is cut off. The others wait, their heads kept, and to change *)
(* what it computes a node lets go of its run (the KV cache) alone. With   *)
(* none to compute it keeps the run it holds. Two rows of one request join *)
(* to the one that comes first; rows of different requests each stand.     *)
(*                                                                         *)
(* A row of a request not ended counts only with the request itself: a     *)
(* node takes a row it hears together with the request itself, of the node *)
(* that says it, or not at all. What a node puts in its storage is written *)
(* later: it says, gives and is counted for only what is written, and a    *)
(* stop loses what was put and not written.                                *)
(*                                                                         *)
(* Nobody's place it is to admit: any node that hears a requester gives    *)
(* its request a row, one greater than any it saw, once it heard one other *)
(* node; two nodes that hear it, or a cut's two sides, may each give one.  *)
(* The node the requester talks to says "accepted" once it wrote the       *)
(* request and its row itself and M other nodes it hears did (all it       *)
(* hears, when they are fewer).                                            *)
(*                                                                         *)
(* No time and no messages, only the order of events. To hear is an act: a *)
(* node joins into its head what another that is up, on the same side of a *)
(* cut, says: the row of one request that one holds (with the request      *)
(* itself), any of them, each in its turn, computed to its last token or   *)
(* not, or no row, as the request itself has not come; which requests      *)
(* ended (relayed); and the greatest number. The tokens of a request it    *)
(* holds a row of a node asks for by name (Taken), an act of its own. How  *)
(* many tokens a node holds of a request goes with what it says, and is    *)
(* taken as known at once to all that hear it: a word on its way is late,  *)
(* and at rest every word is heard. A token is made by S nodes at once     *)
(* (one a shard), up, on one side, each computing the request. With S = 1  *)
(* a node computes at each step what it is to compute then; with S > 1     *)
(* each node holds a run of its own and takes up another as a step of its  *)
(* own, so the nodes that are to make a token together may hold different  *)
(* runs.                                                                   *)
(*                                                                         *)
(* One stage of S shards, any node on any shard: where nodes are is other  *)
(* models'.                                                                *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,       \* nodes 0 .. N - 1
    R,       \* requesters 0 .. R - 1
    Q,       \* a requester numbers its requests 1 .. Q
    T,       \* the tokens of a request
    K,       \* row numbers go up to K
    S,       \* the nodes a token takes: S up nodes of one side, each computing the request
    M,       \* the other nodes that must have written a request and its row before "accepted" (all heard, if fewer)
    TALKALL, \* TRUE: a requester talks to any node, now one, now another; FALSE: requester q to node q % N alone
    LATE,    \* TRUE: what a node puts is written later; FALSE: at once (for a world with no stop, where it is the same)
    ENDS,    \* TRUE: a requester takes its tokens and says what it ended; FALSE: never (every request is wanted)
    KEPT,    \* of how many requesters a node remembers what they ended (R: of every one, which is the rule)
    TOLD,    \* of how many requesters a node says at once what they ended (R: of every one)
    F,       \* at most F stops
    BACK,    \* TRUE: a node that stopped starts again, with what its storage holds; FALSE: it stays down for good
    MORTAL,  \* the nodes that may stop
    CUTS,    \* at most CUTS times the nodes are parted into two sides
    WP       \* at most WP storages emptied

ASSUME LATE \/ F = 0
ASSUME KEPT \in 1 .. R /\ TOLD \in 1 .. R

VARIABLES
    up,        \* up[n]: n runs
    side,      \* side[n]: the side of a cut n is on (0 or 1); all on 0 when there is no cut
    mem,       \* mem[n]: n's head as n holds it: what it put in its storage, written or not; n acts on it
    disk,      \* disk[n]: n's head as written in its storage: what n says, gives and is counted for
    run,       \* run[n]: with S > 1, the request whose run (KV cache) n holds
    heard,     \* heard[n]: n heard another node since it last started, or since its storage was last emptied
    gone,      \* gone[n] (a record): the requests n let go of as ended, or wrote that they ended, since its storage was
               \* last emptied
    want,      \* want[q]: the number of requester q's request (0: none yet)
    saying,    \* saying[q]: q is talking, saying it wants its request
    took,      \* took[r]: the tokens of request r its requester took, from the first on
    accepted,  \* (a record) the requests whose requesters were told "accepted"
    known,     \* (a record) the greatest number that was written at every node when a storage was emptied
    stops, cuts, wipes

vars == <<up, side, mem, disk, run, heard, gone, want, saying, took, accepted, known, stops, cuts, wipes>>
world == <<up, side, known, stops, cuts, wipes>>
requester == <<want, saying, took>>
node == <<mem, disk, run, heard, gone>>

Nodes == 0 .. N - 1
Requesters == 0 .. R - 1
\* a request's name: its requester and its number
Requests == Requesters \X (1 .. Q)
Max(a, b) == IF a < b THEN b ELSE a
Min(a, b) == IF a < b THEN a ELSE b
MaxOf(X) == CHOOSE x \in X : \A y \in X : y <= x
MinOf(X) == CHOOSE x \in X : \A y \in X : x <= y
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
\* the request of X whose row comes first in h
FirstOf(h, X) ==
    IF X = {} THEN NoRequest
    ELSE CHOOSE r \in X : \A x \in X : x = r \/ RowLess(RowOf(h, r), RowOf(h, x))

\* n and m hear one another: both up, on the same side
Hears(n, m) == up[n] /\ up[m] /\ side[n] = side[m]
\* what node m says, as written
Said(m) == disk[m]

\* the requests a node that n hears says it holds every token of
WholeElsewhere(n) == {r \in Requests : \E m \in Nodes \ {n} : Hears(n, m) /\ Said(m).tok[r] = T}
\* what n is to compute, as head h has it: what is queued, but for those: their tokens are there to be taken
ToCompute(n, h) == Queue(h) \ WholeElsewhere(n)
\* the request node n is to compute: of those the first
LaneOf(n, h) == FirstOf(h, ToCompute(n, h))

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
\* the more tokens
TokJoin(a, b) == Max(a, b)

\* the requests a node says the row of, one at a time and each in its turn, any of them now: every one it holds, those
\* computed to their last token too (a node that never held one hears of it from those that did). Or none: the hearer has
\* the rest of the word, the greatest number with it, while the request itself has not come and the row does not count
Saying(s) == {NoRequest} \cup {r \in Requests : s.adm[r] > 0 /\ (WithBody => r \in s.body)}

\* the requesters of which a node, s, says at once what they ended to another, h: any TOLD of them, so that each has its
\* turn
Telling(h, s) == IF TOLD >= R THEN {Requesters} ELSE {X \in SUBSET Requesters : Cardinality(X) = TOLD}
\* or of those alone a request of whom the other holds: an answer to its saying so. Then a node that holds nothing of a
\* request may never learn that it ended (ToldAll does not hold, and is not needed: LetGoAtRest)
TellingHeld(h, s) == {{q \in Requesters : \E r \in Requests : r[1] = q /\ h.adm[r] > 0}}

\* h, the head of a node, once it hears s, what another says: the row of r and (as it is written, that one has it) the
\* request itself; what the requesters of X ended; the greatest number
Hearing(h, s, r, X) ==
    LET e == JoinEnded(h.ended, [q \in Requesters |-> IF q \in X THEN s.ended[q] ELSE 0])
        take == r # NoRequest /\ r[2] > e[r[1]]
        adm == IF take THEN [h.adm EXCEPT ![r] = RowJoin(@, s.adm[r])] ELSE h.adm
        body == IF take /\ WithBody THEN h.body \cup {r} ELSE h.body
        heeded == Normalize([adm |-> adm, body |-> body, tok |-> h.tok,
                             ended |-> e, top |-> Max(h.top, s.top), low |-> RowMax(h.low, s.low)])
    IN Remember(h, heeded)

\* what n lets go of when it stops computing r, which is still queued, for another request: nothing of the head (its
\* run, the KV cache, goes by itself)
Displace(h, r) == h

\* what n computes: with S = 1, what it is to compute; with S > 1, the request whose run it holds
Computing(n) == IF S = 1 THEN LaneOf(n, mem[n]) ELSE run[n]

\* q took all the tokens of its request
Finished(q) == want[q] > 0 /\ took[<<q, want[q]>>] = T
\* r's requester ended it
Ended(r) == r[2] < want[r[1]] \/ (r[2] = want[r[1]] /\ Finished(r[1]))
\* what n let go of as ended, once d is what it has written
GoneBy(n, d) == gone[n] \cup {r \in Requests : IsEnded(d, r) \/ (Ended(r) /\ disk[n].adm[r] > 0 /\ d.adm[r] = 0)}

\* what a node that stopped has of its head when it starts again: all that is written
Recover(d) == d

\* the nodes' heads become X: what is put, written later or at once
Put(X) ==
    /\ mem' = X /\ disk' = IF LATE THEN disk ELSE X
    /\ gone' = IF LATE THEN gone ELSE [n \in Nodes |-> GoneBy(n, X[n])]

-----------------------------------------------------------------------------
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ side = [n \in Nodes |-> 0]
    /\ mem = [n \in Nodes |-> Empty]
    /\ disk = [n \in Nodes |-> Empty]
    /\ run = [n \in Nodes |-> NoRequest]
    /\ heard = [n \in Nodes |-> FALSE]
    /\ gone = [n \in Nodes |-> {}]
    /\ want = [q \in Requesters |-> 0]
    /\ saying = [q \in Requesters |-> FALSE]
    /\ took = [r \in Requests |-> 0]
    /\ accepted = {}
    /\ known = 0
    /\ stops = 0 /\ cuts = 0 /\ wipes = 0

\* n hears m
Hear(n, m) ==
    /\ n # m /\ Hears(n, m)
    /\ \E r \in Saying(Said(m)), X \in Telling(mem[n], Said(m)) : LET h == Hearing(mem[n], Said(m), r, X) IN
       /\ h # mem[n] \/ ~heard[n]
       /\ Put([mem EXCEPT ![n] = h])
    /\ heard' = [heard EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<world, run, requester, accepted>>

\* n, which holds a row of r, takes the tokens of r that m has: asked for by name
TakeTokens(n, m, r) ==
    /\ n # m /\ Hears(n, m) /\ mem[n].adm[r] > 0 /\ ~IsEnded(mem[n], r) /\ Has(Said(m), r)
    /\ LET k == TokJoin(mem[n].tok[r], Said(m).tok[r]) IN
       /\ k # mem[n].tok[r]
       /\ Put([mem EXCEPT ![n].tok[r] = k])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

\* what n put is written: its storage answers
Write(n) ==
    /\ LATE /\ up[n] /\ disk[n] # mem[n]
    /\ disk' = [disk EXCEPT ![n] = mem[n]]
    /\ gone' = [gone EXCEPT ![n] = GoneBy(n, mem[n])]
    /\ UNCHANGED <<world, mem, run, heard, requester, accepted>>

\* with S > 1: n takes up the run of the request it is to compute, letting go of the run it held; with none to compute it
\* keeps that
Switch(n) ==
    /\ S > 1 /\ up[n] /\ LaneOf(n, mem[n]) \notin {NoRequest, run[n]}
    /\ run' = [run EXCEPT ![n] = LaneOf(n, mem[n])]
    /\ Put([mem EXCEPT ![n] = IF run[n] # NoRequest /\ Queued(@, run[n]) THEN Displace(@, run[n]) ELSE @])
    /\ UNCHANGED <<world, heard, requester, accepted>>

\* the nodes of G, up, on one side, each computing r, make r's next token, into their heads
Make(G, r) ==
    /\ \A g \in G : up[g] /\ Computing(g) = r /\ Queued(mem[g], r) /\ r \in mem[g].body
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

\* n may give a row once it heard one other node (and learnt the greatest number that one saw)
MayGive(n) == heard[n]

\* requester q talks to node n
Talks(q, n) == TALKALL \/ n = q % N

\* n hears requester q say it wants r, and gives r a row
Give(n, r) ==
    /\ up[n] /\ MayGive(n) /\ Talks(r[1], n)
    /\ saying[r[1]] /\ want[r[1]] = r[2]
    /\ Admissible(mem[n], r) /\ Number(mem[n]) <= K
    /\ Put([mem EXCEPT ![n] = Admitted(@, r)])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

\* M other nodes n hears wrote r and its row; every one it hears, when they are fewer
Wrote(n, r) ==
    LET others == {m \in Nodes \ {n} : Hears(n, m)}
    IN Cardinality({m \in others : Has(Said(m), r)}) >= MinOf({M, Cardinality(others)})

\* n, which wrote r and its row, tells r's requester, talking to it, that r is accepted: from here on the network does
\* not rely on the requester, which falls silent
Accept(n, r) ==
    /\ up[n] /\ Talks(r[1], n) /\ r \notin accepted
    /\ saying[r[1]] /\ want[r[1]] = r[2]
    /\ Has(Said(n), r) /\ Wrote(n, r)
    /\ accepted' = accepted \cup {r}
    /\ saying' = [saying EXCEPT ![r[1]] = FALSE]
    /\ UNCHANGED <<world, node, want, took>>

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
    /\ stops' = stops + 1
    /\ mem' = [mem EXCEPT ![n] = Recover(disk[n])] /\ disk' = [disk EXCEPT ![n] = Recover(disk[n])]
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ heard' = [heard EXCEPT ![n] = FALSE]
    /\ UNCHANGED <<side, known, cuts, wipes, gone, requester, accepted>>

\* n starts again, with what its storage holds
Restart(n) ==
    /\ BACK /\ ~up[n]
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<side, known, stops, cuts, wipes, node, requester, accepted>>

\* the greatest number written at every node, now or as a storage was emptied before
Everywhere == Max(known, MinOf({disk[n].top : n \in Nodes}))

\* n's storage is emptied, n up or down: n has nothing of any head
Wipe(n) ==
    /\ wipes < WP /\ (mem[n] # Empty \/ disk[n] # Empty)
    /\ mem' = [mem EXCEPT ![n] = Empty]
    /\ disk' = [disk EXCEPT ![n] = Empty]
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ heard' = [heard EXCEPT ![n] = FALSE]
    /\ gone' = [gone EXCEPT ![n] = {}]
    /\ wipes' = wipes + 1 /\ known' = Everywhere
    /\ UNCHANGED <<up, side, stops, cuts, requester, accepted>>

\* the nodes of X are cut off from the others
Cut(X) ==
    /\ cuts < CUTS /\ \A n \in Nodes : side[n] = 0
    /\ side' = [n \in Nodes |-> IF n \in X THEN 1 ELSE 0]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, known, stops, wipes, node, requester, accepted>>

Heal ==
    /\ \E n \in Nodes : side[n] # 0
    /\ side' = [n \in Nodes |-> 0]
    /\ UNCHANGED <<up, known, stops, cuts, wipes, node, requester, accepted>>

\* n holds a row of r and not the request itself: it takes the request itself of a node that holds it. The rule never
\* comes to this (a row comes with the request itself, and so is never held without it); the broken variant row-alone
\* does
Fetch(n, m, r) ==
    /\ n # m /\ Hears(n, m) /\ mem[n].adm[r] > 0 /\ r \notin mem[n].body /\ r \in Said(m).body
    /\ Put([mem EXCEPT ![n].body = @ \cup {r}])
    /\ UNCHANGED <<world, run, heard, requester, accepted>>

-----------------------------------------------------------------------------
\* what the network does by itself, including that a node that stopped starts again (BACK) and a cut heals
Network ==
    \/ \E n, m \in Nodes : Hear(n, m)
    \/ \E n, m \in Nodes, r \in Requests : TakeTokens(n, m, r) \/ Fetch(n, m, r)
    \/ \E n \in Nodes : Write(n) \/ Switch(n) \/ Restart(n)
    \/ \E G \in Groups, r \in Requests : Make(G, r)
    \/ \E n \in Nodes, r \in Requests : Give(n, r) \/ Accept(n, r)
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
\* number grows), a node's run follows from what the nodes hold, the faults are bounded, and a requester has at most Q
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
    /\ up \in [Nodes -> BOOLEAN] /\ side \in [Nodes -> {0, 1}] /\ known \in 0 .. K
    /\ mem \in [Nodes -> Heads] /\ disk \in [Nodes -> Heads]
    /\ run \in [Nodes -> Requests \cup {NoRequest}] /\ heard \in [Nodes -> BOOLEAN]
    /\ gone \in [Nodes -> SUBSET Requests]
    /\ want \in [Requesters -> 0 .. Q] /\ saying \in [Requesters -> BOOLEAN] /\ took \in [Requests -> 0 .. T]
    /\ accepted \subseteq Requests

\* r is computed to its last token, which is written in the storage of a node that is up
Done(r) == \E n \in Nodes : up[n] /\ disk[n].tok[r] = T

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

\* a request keeps its place: once a number is written at every node, no row given later is of that number or a smaller
\* one. So of a request whose number came to all, what is queued before it only grows less, whatever requests come after
KeepsPlace == \A n \in Nodes : up[n] /\ MayGive(n) => Number(mem[n]) > Everywhere

\* a node is taken off a request it is still to compute for another it is to compute, never for one a node it hears says
\* it holds every token of: it would let go of its run, and take up in its place one of which it only wants the tokens
NoNeedlessSwitch ==
    [][\A n \in Nodes :
         (/\ up[n] /\ up'[n] /\ Computing(n)' \notin {NoRequest, Computing(n)}
          /\ Computing(n) \in ToCompute(n, mem[n])')
         => Computing(n)' \notin WholeElsewhere(n)']_vars

\* that a request ended comes to every node that is up
ToldAll == \A r \in Requests : (\E n \in Nodes : IsEnded(disk[n], r)) ~> (\A n \in Nodes : up[n] => IsEnded(disk[n], r))

\* The same four at rest. As every behavior comes to rest and may stay there for good (the requester silent, no more
\* faults), each of the four holds if and only if what it asks for holds in every state at rest (Live: given that what
\* is written of an accepted request's tokens is not emptied after it is done, else LiveAtRest asks more). These are
\* invariants, and are checked far faster than the four (what each asks for is looked at first: whether a state is at
\* rest takes longest to tell)
LiveAtRest == (\A r \in accepted : Done(r) \/ Ended(r)) \/ ~AtRest
HeardAtRest == (\A q \in Requesters : saying[q] => Done(<<q, want[q]>>)) \/ ~AtRest
DrainsAtRest == (\A n \in Nodes : up[n] => Queue(mem[n]) = {}) \/ ~AtRest
\* at rest a node that is up knows that r ended
KnownEnded(r) == \E n \in Nodes : up[n] /\ IsEnded(disk[n], r)
ToldAllAtRest == (\A r \in Requests, n \in Nodes : KnownEnded(r) /\ up[n] => IsEnded(disk[n], r)) \/ ~AtRest
\* what that is for: at rest no node holds a request that a node knows to have ended
LetGoAtRest == (\A r \in Requests, n \in Nodes : KnownEnded(r) /\ up[n] => disk[n].adm[r] = 0) \/ ~AtRest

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
