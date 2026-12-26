-------------------------------- MODULE Queue --------------------------------
(***************************************************************************)
(* How a request comes in, waits its turn and ends, with no node in a      *)
(* place of its own. A requester has one request at a time and numbers it  *)
(* itself: one more than the greatest number that a node reported to it    *)
(* since it had the request, and than any it used. The number is the       *)
(* request's name, with the requester's, and its place: the least number   *)
(* is computed first, of the same number the least requester. A number a   *)
(* requester says ends whatever it asked for under a smaller one; to end a *)
(* request with no other to ask for, it says its next number with no       *)
(* request behind it (an empty number).                                    *)
(*                                                                         *)
(* Each node keeps in its storage a head: of every requester one cell, the *)
(* greatest number it heard of, whether it has that request itself, and    *)
(* the tokens made of it. Two cells of one requester join to the greater   *)
(* number. What a node puts in its storage is written later: it says,      *)
(* gives and is counted for only what is written, and a stop loses what    *)
(* was put and not written. A number new to a node that came with the      *)
(* request itself may be written first, the request after it, with a stop  *)
(* between the two.                                                        *)
(*                                                                         *)
(* A request a node has, not computed to its last token, is queued at that *)
(* node. Of its queue a node computes the first, but for those that a node *)
(* it hears says it holds every token of: of such a one it takes the       *)
(* tokens. The others wait, their heads kept, and to change what it        *)
(* computes a node lets go of its run (the KV cache) alone. With none to   *)
(* compute it keeps the run it holds.                                      *)
(*                                                                         *)
(* What a node says to another: the cell of a request it has, each in its  *)
(* turn, computed to its last token or not; to one that says it has a      *)
(* request, that the requester is at a greater number, if it knows so; and *)
(* the greatest number it knows, of its cells and of what others reported  *)
(* to it since it started (this it keeps in memory alone). It reports a    *)
(* number to a requester once it heard one other node.                     *)
(*                                                                         *)
(* A requester says its number until MIN nodes told it that they wrote it, *)
(* with the request itself if there is one: it is accepted, or known to    *)
(* have ended. It counts them itself, and turns from one that told it so   *)
(* to the next.                                                            *)
(*                                                                         *)
(* No time and no messages, only the order of events. To hear is an act: a *)
(* node joins into its head one thing that another, up and on the same     *)
(* side of a cut, says. Of a request it may hear the name alone, the       *)
(* request itself coming later. The tokens of a request it has a node asks *)
(* for by name (Taken), an act of its own. How many tokens a node holds of *)
(* a request goes with what it says, and is taken as known at once to all  *)
(* that hear it. A token is made by S nodes at once (one a shard), up, on  *)
(* one side, each computing the request. With S = 1 a node computes at     *)
(* each step what it is to compute then; with S > 1 each node holds a run  *)
(* of its own and takes up another as a step of its own, so the nodes that *)
(* are to make a token together may hold different runs.                   *)
(*                                                                         *)
(* One stage of S shards, any node on any shard: where nodes are is other  *)
(* models'.                                                                *)
(***************************************************************************)
EXTENDS Integers, FiniteSets

CONSTANTS
    N,       \* nodes 0 .. N - 1
    R,       \* requesters 0 .. R - 1
    Q,       \* a requester has at most Q requests, one after another
    T,       \* the tokens of a request
    K,       \* numbers go up to K
    S,       \* the nodes a token takes: S up nodes of one side, each computing the request
    MIN,     \* the nodes that must have told a requester that they wrote its number
    TALKALL, \* TRUE: a requester tells its number to any node, now one, now another; FALSE: to one after another in a
             \* fixed order, requester q to node q first (Talks). That a node wrote it, it hears of any
    APART,   \* TRUE: the name of a request may be heard before the request itself; FALSE: they come together
    LATE,    \* TRUE: what a node puts is written later; FALSE: at once (for a world with no stop, where it is the same)
    ENDS,    \* TRUE: a requester takes its tokens and says that it ended its request; FALSE: never
    F,       \* at most F stops
    BACK,    \* TRUE: a node that stopped starts again, with what its storage holds; FALSE: it stays down for good
    MORTAL,  \* the nodes that may stop
    CUTS,    \* at most CUTS times the nodes are parted into two sides
    WP       \* at most WP storages emptied

ASSUME LATE \/ F = 0

VARIABLES
    up,        \* up[n]: n runs
    side,      \* side[n]: the side of a cut n is on (0 or 1); all on 0 when there is no cut
    mem,       \* mem[n]: n's head as n holds it: what it put in its storage, written or not; n acts on it
    disk,      \* disk[n]: n's head as written in its storage: what n says, gives and is counted for
    run,       \* run[n]: with S > 1, the request whose run (KV cache) n holds
    heard,     \* heard[n]: n heard another node since it last started, or since its storage was last emptied
    rep,       \* rep[n]: the greatest number others reported to n since then, if it is greater than those n has written
               \* (0: it is not)
    gone,      \* gone[n] (a record): of each requester, the greatest number n learned it ended, since its storage was
               \* last emptied: as n was to write it, before letting go of anything (Heed), where what is put is
               \* written at once; as written, with LATE
    num,       \* num[q]: the number requester q says (0: none yet)
    nth,       \* nth[q]: how many requests q had: num[q] is of its nth[q]-th, or
    empty,     \* empty[q]: ... of none: q says that that one ended
    saying,    \* saying[q]: q is talking, saying its number
    by,        \* by[q]: the nodes that told q they wrote its number (until they are MIN)
    told,      \* told[q]: they were MIN: q's request was accepted, or is known to have ended
    took,      \* took[r]: the tokens of request r its requester took, from the first on
    wrong,     \* a requester was given a token of another request
    known,     \* (a record) the greatest number that was written at every node when a storage was emptied
    stops, cuts, wipes

vars == <<up, side, mem, disk, run, heard, rep, gone, num, nth, empty, saying, by, told, took, wrong, known, stops,
          cuts, wipes>>
world == <<up, side, known, stops, cuts, wipes>>
requester == <<num, nth, empty, saying, by, told, took, wrong>>
node == <<mem, disk, run, heard, rep, gone>>

Nodes == 0 .. N - 1
Requesters == 0 .. R - 1
\* a requester's requests, its first, its second ...: what they are to it. The nodes know numbers
Requests == Requesters \X (1 .. Q)
Max(a, b) == IF a < b THEN b ELSE a
MaxOf(X) == CHOOSE x \in X : \A y \in X : y <= x
MinOf(X) == CHOOSE x \in X : \A y \in X : x <= y
\* the sets of nodes that make a token together
Groups == {G \in SUBSET Nodes : Cardinality(G) = S}

\* a request's name: its requester and its number
NoRequest == <<-1, 0>>
\* the order of requests: by number, of the same number by requester
Before(a, b) == a[2] < b[2] \/ (a[2] = b[2] /\ a[1] < b[1])

-----------------------------------------------------------------------------
(* The head                                                                *)

\* a cell: n the requester's number; t the tokens of the request, -1: the request itself is not here (the number is
\* empty, or it has not come yet); of (a ghost): which of the requester's requests it is, 0 with t = -1
NoCell == [n |-> 0, t |-> -1, of |-> 0]
Empty == [q \in Requesters |-> NoCell]
Name(h, q) == <<q, h[q].n>>
\* the greatest number among the cells of h
Greatest(h) == MaxOf({h[q].n : q \in Requesters})

\* the cell a, once w is heard: the greater number stands; of the same one, the request itself comes to who lacks it.
\* (The tokens are asked for by name, TakeTokens)
Joined(a, w) ==
    IF w.n > a.n THEN [w EXCEPT !.t = IF @ = -1 THEN -1 ELSE 0]
    ELSE IF w.n = a.n /\ a.t = -1 /\ w.t >= 0 THEN [w EXCEPT !.t = 0]
    ELSE a
\* what is heard of a cell w: all of it, or the name alone
Heard1(w, whole) == IF whole THEN w ELSE [w EXCEPT !.t = -1, !.of = 0]
Whole == IF APART THEN BOOLEAN ELSE {TRUE}

\* what a node does with its head as it changes: nothing more. (Broken variants let go of some of it)
Heed(h) == h

\* q's request is queued in h: the request itself is here, and its last token is not made
Queue(h) == {q \in Requesters : h[q].t >= 0 /\ h[q].t < T}
\* the first of the requests of X (requesters: each has one)
FirstOf(h, X) ==
    IF X = {} THEN NoRequest ELSE Name(h, CHOOSE q \in X : \A x \in X : x = q \/ Before(Name(h, q), Name(h, x)))

\* n and m hear one another: both up, on the same side
Hears(n, m) == up[n] /\ up[m] /\ side[n] = side[m]
\* what node m says, as written
Said(m) == disk[m]

\* the requests of h that a node n hears says it holds every token of
WholeElsewhere(n, h) ==
    {q \in Requesters : \E m \in Nodes \ {n} : Hears(n, m) /\ Said(m)[q].n = h[q].n /\ Said(m)[q].t = T}
\* what n is to compute, as head h has it: what is queued, but for those: their tokens are there to be taken
ToCompute(n, h) == Queue(h) \ WholeElsewhere(n, h)
\* the request node n is to compute: of those the first
LaneOf(n, h) == FirstOf(h, ToCompute(n, h))
\* what n computes: with S = 1, what it is to compute; with S > 1, the request whose run it holds
Computing(n) == IF S = 1 THEN LaneOf(n, mem[n]) ELSE run[n]

\* the requests m tells the cell of, one at a time and each in its turn, any of them now: every one it has, those
\* computed to their last token too
InTurn(m) == {q \in Requesters : Said(m)[q].t >= 0}
\* ... and what m answers n at once: n tells of a request, and m knows the requester to be at a greater number
Answers(n, m) == {q \in InTurn(n) : Said(m)[q].n > Said(n)[q].n}

\* the greatest number m knows, which goes with all it says: of its cells, and of what others reported to it. (The cells
\* alone do not do: one word of another brings few of them)
Report(m) == Max(Greatest(disk[m]), rep[m])
\* m tells it to a requester once it heard one other node: one whose storage was emptied does not know what numbers are
\* used
Reports(m) == heard[m]

\* q took all the tokens of its request
Finished(q) == nth[q] > 0 /\ took[<<q, nth[q]>>] = T
\* r's requester ended it
Ended(r) == r[2] < nth[r[1]] \/ (r[2] = nth[r[1]] /\ Finished(r[1]))

\* what n lets go of when it stops computing q's request, which is still queued, for another: nothing of the head (its
\* run, the KV cache, goes by itself)
Displace(h, q) == h
\* what a node that stopped has of its head when it starts again: all that is written
Recover(d) == d

\* the nodes' heads become X, and what others reported to them Y: what is put, written later or at once
Beyond(d, y) == IF y > Greatest(d) THEN y ELSE 0
GoneBy(n, d) == [q \in Requesters |-> Max(gone[n][q], d[q].n - 1)]
Put(X, Y) ==
    LET X1 == [n \in Nodes |-> IF X[n] = mem[n] THEN X[n] ELSE Heed(X[n])]
        D == IF LATE THEN disk ELSE X1
    IN /\ mem' = X1 /\ disk' = D
       /\ rep' = [n \in Nodes |-> Beyond(D[n], Y[n])]
       /\ gone' = IF LATE THEN gone ELSE [n \in Nodes |-> GoneBy(n, X[n])]

-----------------------------------------------------------------------------
Init ==
    /\ up = [n \in Nodes |-> TRUE]
    /\ side = [n \in Nodes |-> 0]
    /\ mem = [n \in Nodes |-> Empty]
    /\ disk = [n \in Nodes |-> Empty]
    /\ run = [n \in Nodes |-> NoRequest]
    /\ heard = [n \in Nodes |-> FALSE]
    /\ rep = [n \in Nodes |-> 0]
    /\ gone = [n \in Nodes |-> [q \in Requesters |-> 0]]
    /\ num = [q \in Requesters |-> 0]
    /\ nth = [q \in Requesters |-> 0]
    /\ empty = [q \in Requesters |-> FALSE]
    /\ saying = [q \in Requesters |-> FALSE]
    /\ by = [q \in Requesters |-> {}]
    /\ told = [q \in Requesters |-> FALSE]
    /\ took = [r \in Requests |-> 0]
    /\ wrong = FALSE
    /\ known = 0
    /\ stops = 0 /\ cuts = 0 /\ wipes = 0

\* n hears m: a cell, or none that it did not have; and the greatest number m knows
Hear(n, m) ==
    /\ n # m /\ Hears(n, m)
    /\ \E q \in InTurn(m) \cup Answers(n, m) \cup {-1}, whole \in Whole :
       LET h == IF q = -1 THEN mem[n] ELSE [mem[n] EXCEPT ![q] = Joined(@, Heard1(Said(m)[q], whole))] IN
       /\ q = -1 => whole
       /\ h # mem[n] \/ (q = -1 /\ (~heard[n] \/ Report(m) > Report(n)))
       /\ Put([mem EXCEPT ![n] = h], [rep EXCEPT ![n] = Max(@, Report(m))])
    /\ heard' = [heard EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<world, run, requester>>

\* n, which has q's request, takes the tokens of it that m has: asked for by name
TakeTokens(n, m, q) ==
    /\ n # m /\ Hears(n, m) /\ mem[n][q].t >= 0
    /\ Said(m)[q].n = mem[n][q].n /\ Said(m)[q].t > mem[n][q].t
    /\ Put([mem EXCEPT ![n][q].t = Said(m)[q].t], rep)
    /\ UNCHANGED <<world, run, heard, requester>>

\* head h as written so far when a number new to it, d being what is written, came with the request itself: the number
\* first, the request itself not yet
NumberFirst(d, h) ==
    [q \in Requesters |-> IF h[q].n > d[q].n /\ h[q].t >= 0 THEN [h[q] EXCEPT !.t = -1, !.of = 0] ELSE h[q]]
\* what n put is written: its storage answers; all of it, or the numbers before the requests that came with them
Write(n) ==
    /\ LATE /\ up[n] /\ disk[n] # mem[n]
    /\ \E d \in {mem[n], NumberFirst(disk[n], mem[n])} :
       /\ disk' = [disk EXCEPT ![n] = d]
       /\ rep' = [rep EXCEPT ![n] = Beyond(d, @)]
       /\ gone' = [gone EXCEPT ![n] = GoneBy(n, d)]
    /\ UNCHANGED <<world, mem, run, heard, requester>>

\* with S > 1: n takes up the run of the request it is to compute, letting go of the run it held; with none to compute
\* it keeps that
Switch(n) ==
    /\ S > 1 /\ up[n] /\ LaneOf(n, mem[n]) \notin {NoRequest, run[n]}
    /\ run' = [run EXCEPT ![n] = LaneOf(n, mem[n])]
    /\ Put([mem EXCEPT ![n] = IF \E q \in Queue(@) : Name(@, q) = run[n] THEN Displace(@, run[n][1]) ELSE @], rep)
    /\ UNCHANGED <<world, heard, requester>>

\* the nodes of G, up, on one side, each computing q's request, make its next token, into their heads
Make(G, q) ==
    /\ \A g \in G : up[g] /\ q \in Queue(mem[g]) /\ mem[g][q].t >= 0 /\ Computing(g) = Name(mem[g], q)
    /\ \A g, x \in G : side[g] = side[x] /\ mem[g][q].n = mem[x][q].n /\ mem[g][q].t = mem[x][q].t
    /\ Put([n \in Nodes |-> IF n \in G THEN [mem[n] EXCEPT ![q].t = @ + 1] ELSE mem[n]], rep)
    /\ UNCHANGED <<world, run, heard, requester>>

-----------------------------------------------------------------------------
(* The requester: nothing it does is taken to happen                        *)

\* the number q takes, having heard x reported: greater than x, and than any it used
Next1(q, x) == Max(x, num[q]) + 1

\* requester q tells its number to node n: to one after another, in an order of its own, leaving one that told it that
\* it wrote it, and passing over one that does not answer. (An empty number goes round among the nodes only to those
\* that have a request of q's: that enough of them write it is q's own doing)
Talks(q, n) ==
    LET turn(m) == (m - q) % N IN
    TALKALL \/ (n \notin by[q] /\ \A m \in Nodes : turn(m) < turn(n) => m \in by[q] \/ ~up[m])

\* q says a number of its own: whatever it asked for before has ended
Says(q, x, i, e) ==
    /\ num' = [num EXCEPT ![q] = x] /\ nth' = [nth EXCEPT ![q] = i] /\ empty' = [empty EXCEPT ![q] = e]
    /\ saying' = [saying EXCEPT ![q] = TRUE]
    /\ by' = [by EXCEPT ![q] = {}] /\ told' = [told EXCEPT ![q] = FALSE]

\* q has its next request, and hears node n report a number: it takes its own. When the nodes come to hear of it is
\* HearRequester's: soon, or long after
Start(q, n) ==
    /\ nth[q] < Q /\ up[n] /\ Reports(n) /\ Next1(q, Report(n)) <= K
    /\ Says(q, Next1(q, Report(n)), nth[q] + 1, FALSE)
    /\ UNCHANGED <<world, node, took, wrong>>

\* q, which took its last token, says so by its next number, with no request behind it: it need hear no node for that
End(q) ==
    /\ ENDS /\ Finished(q) /\ ~empty[q] /\ num[q] < K
    /\ Says(q, num[q] + 1, nth[q], TRUE)
    /\ UNCHANGED <<world, node, took, wrong>>

\* q falls silent, at any time; or talks again, while there is something it wants
Quiet(q) ==
    /\ saying[q]
    /\ saying' = [saying EXCEPT ![q] = FALSE]
    /\ UNCHANGED <<world, node, num, nth, empty, by, told, took, wrong>>
Resay(q) ==
    /\ num[q] > 0 /\ ~saying[q] /\ IF empty[q] THEN ~told[q] ELSE ~Finished(q)
    /\ saying' = [saying EXCEPT ![q] = TRUE]
    /\ UNCHANGED <<world, node, num, nth, empty, by, told, took, wrong>>

\* q takes the next token of its request, of a node that is up and has it written; with the last it has done talking
Take(q) ==
    /\ ENDS /\ num[q] > 0 /\ ~empty[q] /\ ~Finished(q)
    /\ LET r == <<q, nth[q]>> IN
       \E n \in Nodes :
          /\ up[n] /\ Said(n)[q].n = num[q] /\ Said(n)[q].t > took[r]
          /\ took' = [took EXCEPT ![r] = @ + 1]
          /\ saying' = [saying EXCEPT ![q] = @ /\ took[r] + 1 < T]
          /\ wrong' = (wrong \/ Said(n)[q].of # nth[q])
    /\ UNCHANGED <<world, node, num, nth, empty, by, told>>

\* a node takes a request it hears of, whoever told what of it before
Admits(q) == TRUE

\* n hears requester q, which says its number, and the request itself with it or not yet
HearRequester(n, q) ==
    /\ up[n] /\ Talks(q, n) /\ saying[q] /\ Admits(q)
    /\ \E whole \in (IF empty[q] THEN {FALSE} ELSE Whole) :
       LET w == [n |-> num[q], t |-> IF whole THEN 0 ELSE -1, of |-> IF whole THEN nth[q] ELSE 0] IN
       /\ Joined(mem[n][q], w) # mem[n][q]
       /\ Put([mem EXCEPT ![n][q] = Joined(@, w)], rep)
    /\ UNCHANGED <<world, run, heard, requester>>

\* how many must have told q so
Enough(X) == Cardinality(X) >= MIN

\* q hears node n say that it wrote q's number, with the request itself if there is one. With the last it needs q was
\* told: the network relies on it no more, and it falls silent
HearWrote(q, n) ==
    /\ up[n] /\ saying[q] /\ ~told[q] /\ n \notin by[q]
    /\ Said(n)[q].n = num[q] /\ (empty[q] \/ Said(n)[q].t >= 0)
    /\ LET X == by[q] \cup {n} IN
       /\ by' = [by EXCEPT ![q] = IF Enough(X) THEN {} ELSE X]
       /\ told' = [told EXCEPT ![q] = Enough(X)]
       /\ saying' = [saying EXCEPT ![q] = ~Enough(X)]
    /\ UNCHANGED <<world, node, num, nth, empty, took, wrong>>

-----------------------------------------------------------------------------
(* Faults                                                                  *)

\* n stops: what it put and did not write is lost, its run, and what it had in memory of others' reports
Stop(n) ==
    /\ n \in MORTAL /\ up[n] /\ stops < F
    /\ up' = [up EXCEPT ![n] = FALSE]
    /\ stops' = stops + 1
    /\ mem' = [mem EXCEPT ![n] = Recover(disk[n])] /\ disk' = [disk EXCEPT ![n] = Recover(disk[n])]
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ heard' = [heard EXCEPT ![n] = FALSE] /\ rep' = [rep EXCEPT ![n] = 0]
    /\ UNCHANGED <<side, known, cuts, wipes, gone, requester>>

\* n starts again, with what its storage holds
Restart(n) ==
    /\ BACK /\ ~up[n]
    /\ up' = [up EXCEPT ![n] = TRUE]
    /\ UNCHANGED <<side, known, stops, cuts, wipes, node, requester>>

\* the greatest number that came to every node: each wrote that number of its requester, or a greater one; now, or as a
\* storage was emptied before
Everywhere == Max(known, MaxOf({MinOf({disk[n][q].n : n \in Nodes}) : q \in Requesters}))

\* n's storage is emptied, n up or down: n has nothing of any head
Wipe(n) ==
    /\ wipes < WP /\ (mem[n] # Empty \/ disk[n] # Empty)
    /\ mem' = [mem EXCEPT ![n] = Empty]
    /\ disk' = [disk EXCEPT ![n] = Empty]
    /\ run' = [run EXCEPT ![n] = NoRequest]
    /\ heard' = [heard EXCEPT ![n] = FALSE] /\ rep' = [rep EXCEPT ![n] = 0]
    /\ gone' = [gone EXCEPT ![n] = [q \in Requesters |-> 0]]
    /\ wipes' = wipes + 1 /\ known' = Everywhere
    /\ UNCHANGED <<up, side, stops, cuts, requester>>

\* the nodes of X are cut off from the others
Cut(X) ==
    /\ cuts < CUTS /\ \A n \in Nodes : side[n] = 0
    /\ side' = [n \in Nodes |-> IF n \in X THEN 1 ELSE 0]
    /\ cuts' = cuts + 1
    /\ UNCHANGED <<up, known, stops, wipes, node, requester>>

Heal ==
    /\ \E n \in Nodes : side[n] # 0
    /\ side' = [n \in Nodes |-> 0]
    /\ UNCHANGED <<up, known, stops, cuts, wipes, node, requester>>

-----------------------------------------------------------------------------
\* what the network does by itself, including that a node that stopped starts again (BACK) and a cut heals
Network ==
    \/ \E n, m \in Nodes : Hear(n, m)
    \/ \E n, m \in Nodes, q \in Requesters : TakeTokens(n, m, q)
    \/ \E n \in Nodes : Write(n) \/ Switch(n) \/ Restart(n)
    \/ \E G \in Groups, q \in Requesters : Make(G, q)
    \/ \E n \in Nodes, q \in Requesters : HearRequester(n, q) \/ HearWrote(q, n)
    \/ Heal

Next ==
    \/ Network
    \/ \E n \in Nodes : Stop(n) \/ Wipe(n)
    \* node 0 stays on side 0: a cut is a set of the other nodes (the same cut with the sides named the other way round
    \* is the same world)
    \/ \E X \in (SUBSET (Nodes \ {0})) \ {{}} : Cut(X)
    \/ \E q \in Requesters : End(q) \/ Quiet(q) \/ Resay(q) \/ Take(q) \/ \E n \in Nodes : Start(q, n)

\* the network's acts are taken when they go on being possible. Nothing of the requester's is, and no fault.
\*
\* Every behavior has finitely many acts of the network's: what a node holds only grows, to a bound (a cell's number,
\* then the request itself, then its tokens; what others reported), a node's run follows from what the nodes hold, a
\* requester has at most Q requests and counts at most MIN nodes for each number, and the faults are bounded. So one
\* weak fairness for all the network's acts is the same as one for each: from some time on the network does nothing
\* more, and what it could do whatever the requesters do is done (a requester may go on falling silent and talking again
\* for ever)
Fairness == WF_vars(Network)

Spec == Init /\ [][Next]_vars /\ Fairness

\* the network can do nothing more
AtRest == ~ENABLED Network

-----------------------------------------------------------------------------
(* Properties                                                              *)

Heads == [Requesters -> [n : 0 .. K, t : -1 .. T, of : 0 .. Q]]

TypeOK ==
    /\ up \in [Nodes -> BOOLEAN] /\ side \in [Nodes -> {0, 1}] /\ known \in 0 .. K
    /\ mem \in [Nodes -> Heads] /\ disk \in [Nodes -> Heads]
    /\ run \in [Nodes -> (Requesters \X (1 .. K)) \cup {NoRequest}] /\ heard \in [Nodes -> BOOLEAN]
    /\ rep \in [Nodes -> 0 .. K] /\ gone \in [Nodes -> [Requesters -> 0 .. K]]
    /\ num \in [Requesters -> 0 .. K] /\ nth \in [Requesters -> 0 .. Q] /\ empty \in [Requesters -> BOOLEAN]
    /\ saying \in [Requesters -> BOOLEAN] /\ told \in [Requesters -> BOOLEAN]
    /\ by \in [Requesters -> SUBSET Nodes] /\ took \in [Requests -> 0 .. T] /\ wrong \in BOOLEAN

\* r is its requester's request now
Now(r) == nth[r[1]] = r[2] /\ ~empty[r[1]]
\* ... and was accepted
Accepted(r) == Now(r) /\ told[r[1]]
\* r is computed to its last token, which is written in the storage of a node that is up
Done(r) == Now(r) /\ \E n \in Nodes : up[n] /\ disk[n][r[1]].n = num[r[1]] /\ disk[n][r[1]].t = T

\* an accepted request is computed to its last token, or its requester ends it: whether the requester speaks or not
Live == \A r \in Requests : Accepted(r) ~> (Done(r) \/ Ended(r))

\* no lane is taken for ever: in the end nothing is queued at any node that is up (a request queued is computed to its
\* last token or ended; requests are finitely many)
Drains == <>[](\A n \in Nodes : up[n] => Queue(mem[n]) = {})

\* what a node has written only grows (unless its storage is emptied): a requester's number; of the same number, the
\* request itself, then its tokens
ToldGrows ==
    [][\A n \in Nodes, q \in Requesters : wipes' = wipes =>
         \/ disk[n][q].n < disk'[n][q].n
         \/ disk[n][q].n = disk'[n][q].n /\ disk[n][q].t <= disk'[n][q].t]_vars

\* an ended request is not brought back to life: a node that has written that a requester is at a number has it so ever
\* after (unless its storage is emptied)
EndedStays == [][\A n \in Nodes, q \in Requesters : wipes' = wipes => disk[n][q].n <= disk'[n][q].n]_vars

\* the same as it is seen: a node has no request that it learned had ended (one that forgets so would take it up again
\* of one that comes back holding it, and compute it once more)
NoneRevived == \A n \in Nodes, q \in Requesters : mem[n][q].t >= 0 => mem[n][q].n > gone[n][q]

\* a request keeps its place: once a number came to every node, any number a requester takes on hearing a node report is
\* greater. So of a request that came to all, what is before it is what was there, and of each requester at the most the
\* one request it had taken a number for by then: it only grows less. (The premise, where storages are emptied: the
\* first word a node hears after it is not of another that was emptied and heard none since. Checked with one emptied)
KeepsPlace == \A q \in Requesters, n \in Nodes : up[n] /\ Reports(n) => Next1(q, Report(n)) > Everywhere

\* a node is taken off a request it is still to compute for another it is to compute, never for one a node it hears says
\* it holds every token of: it would let go of its run, and take up in its place one of which it only wants the tokens
NoNeedlessSwitch ==
    [][\A n \in Nodes :
         (/\ up[n] /\ up'[n] /\ Computing(n)' \notin {NoRequest, Computing(n)}
          /\ \E q \in ToCompute(n, mem[n])' : Name(mem'[n], q) = Computing(n))
         => Computing(n)'[1] \notin WholeElsewhere(n, mem[n])']_vars

Up == {n \in Nodes : up[n]}
\* The same at rest. As every behavior comes to what the network does no more, and may stay there for good (the
\* requesters silent, no more faults), Live and Drains hold if and only if what they ask for holds in every state at
\* rest (Live: given that what is written of an accepted request's tokens is not emptied after it is done, else
\* LiveAtRest asks more). These are invariants, and are checked far faster (what each asks for is looked at first:
\* whether a state is at rest takes longest to tell)
LiveAtRest == (\A r \in Requests : Accepted(r) => Done(r) \/ Ended(r)) \/ ~AtRest
DrainsAtRest == (\A n \in Nodes : up[n] => Queue(mem[n]) = {}) \/ ~AtRest
\* a requester that goes on talking is told, while there are as many nodes as must tell it; and its request is computed,
\* while there are as many as a token takes
HeardAtRest ==
    \/ \A q \in Requesters : saying[q] =>
          /\ told[q] \/ Cardinality(Up) < MIN
          /\ empty[q] \/ Done(<<q, nth[q]>>) \/ Cardinality(Up) < S
    \/ ~AtRest
\* a request that ended is let go of: no node has a request of a requester that some node knows to be at a greater
\* number. (That it ended need not come to a node that has nothing of it)
LetGoAtRest ==
    \/ \A q \in Requesters, n, m \in Nodes : up[n] /\ up[m] /\ disk[n][q].t >= 0 => disk[m][q].n <= disk[n][q].n
    \/ ~AtRest

\* What the requester of a request may observe (Ideal, ../../1-observed/ideal/): it gets the request's tokens one after
\* another, and no other request's; and every one of them if it goes on wanting that request, says so until it is told,
\* and takes the tokens there are. That a request's token is the right one is not this model's: a value's name fixes its
\* bits
Observed(r) == INSTANCE Ideal WITH L <- T, delivered <- took[r], correct <- ~wrong
IdealSafe == \A r \in Requests : Observed(r)!SafeSpec
IdealLive ==
    \A r \in Requests :
        (<>[](nth[r[1]] = r[2] /\ (saying[r[1]] \/ told[r[1]] \/ Finished(r[1]))) /\ WF_vars(Take(r[1])))
        => Observed(r)!Answered

=============================================================================
