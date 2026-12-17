------------------------------ MODULE SysModel ------------------------------
(***************************************************************************)
(* The system model of the protocol as the code has it: rule A with        *)
(* checkpoints and every rule the code implements (item 42). Translated    *)
(* from the exhaustive checker sysmodel_exhaust.py run with --rule A       *)
(* --flags code (see README.md for the rules and the mapping); the Python  *)
(* is retired, this module is the checker of record.                      *)
(*                                                                         *)
(* A tiny abstract world: G groups x P seats, N nodes, one conversation of *)
(* L steps with J syncs per step. No time and no messages, only the order *)
(* of events: a value that is asked for and held is taken at once; values *)
(* are dropped by every node at once when the last group's progress is K  *)
(* steps past them. Position x = (steps done) * J + syncs of the current   *)
(* step that have their sum; x = 0 is the empty state.                    *)
(*                                                                         *)
(* Every successor is put in canonical form (Canon, the Python canon()),  *)
(* so that TLC's distinct states equal the Python's states=.               *)
(***************************************************************************)
EXTENDS Integers, FiniteSets, Sequences

CONSTANTS
    G, P,       \* groups x seats per group
    N,          \* nodes
    L, J,       \* steps of the conversation, syncs per step
    K,          \* a value of step s is dropped when the last group's progress >= s + K
    W,          \* steps in flight: group 0 may take the input of step s when s <= top + W
    F, RS,      \* at most F kills (shutdowns), at most RS restarts
    S,          \* at most S stale records in the client's hands at once
    HB,         \* at most HB times the client does not see a node that is up
    CP          \* the checkpoint steps (a non-empty set)

VARIABLES
    nodes,  \* nodes[i]: the node's record, see Node
    R,      \* the round (an attempt of the request)
    ct,     \* tokens the client has
    top,    \* the last group's progress (last step it finished; -1: none)
    fu,     \* kills so far
    ru,     \* restarts so far
    hu,     \* hides so far
    so,     \* restarts of the round since the last kill/restart/hide/show (capped at 2)
    sol,    \* restarts of the round since the last fault the client knows of (kill, gone, up, hide, show)
    stale,  \* the client's stale records: a set of [node, rec, early] (early: older than some kill)
    s0,     \* this round's start (-1: from the empty state)
    cc,     \* the highest second level the client has told (the floor of a start and of an announcement)
    cr,     \* this round's common checkpoint
    cc2,    \* this round's second level (nodes drop the checkpoints below it)
    de,     \* the dead ends the client remembers: a set of [c, qs, hs, kind] (see Start and Found)
    fz,     \* the hidden nodes the client hears of through a neighbour: [node, seat, rdy, sv] as it
            \* last heard them itself (their checkpoints stay as they were then)
    ckt,    \* item 137: the farthest last group's progress the client has heard of in this round
            \* (Client::last_step), the views of the states before this one taken in (see Next)
    cru     \* times the client stopped and a node took its role over (Replace), at most CR

vars == <<nodes, R, ct, top, fu, ru, hu, so, sol, stale, s0, cc, cr, cc2, de, fz, ckt, cru>>

-----------------------------------------------------------------------------
(* Constants derived as in the Python. *)

Nodes == 0 .. N - 1
SEATS == G * P
Seats == 0 .. SEATS - 1
LJ == L * J
LAST == G - 1
\* The client is a role a node takes on, and when it stops another node takes it over (Replace): at
\* most CR times. A definition, not a constant, so that every configuration without it is the
\* model as before (CR = 0: cru stays 0, the same states); a configuration sets it with
\* "CR <- CROne". Each take-over is a fault, like a kill: the restarts since it count from zero.
CR == 0
CROne == 1
CRTwo == 2

RCAP == F + RS + 2 * HB + CR + 3
NONE == -2          \* the Python's None (a checkpoint step is >= -1: -1 is the empty state)

ASSUME /\ G \in Nat \ {0} /\ P \in Nat \ {0} /\ N \in Nat \ {0}
       /\ L \in Nat \ {0} /\ J \in Nat \ {0} /\ K \in Nat /\ W \in Nat
       /\ F \in Nat /\ RS \in Nat /\ S \in Nat /\ HB \in Nat
       /\ CP # {} /\ CP \subseteq 0 .. L - 1

Max(a, b) == IF a >= b THEN a ELSE b
Min(a, b) == IF a <= b THEN a ELSE b
MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m
B2N(b) == IF b THEN 1 ELSE 0
Grp(seat) == seat \div P
GroupSeats(g) == g * P .. g * P + P - 1

\* a < b lexicographically (sequences of the same length)
LexLess(a, b) == \E k \in 1 .. Len(a) : (\A j \in 1 .. k - 1 : a[j] = b[j]) /\ a[k] < b[k]

\* the two largest elements of T (all of T if it has fewer)
Top2(T) == IF Cardinality(T) <= 2 THEN T ELSE LET m == MaxOf(T) IN {m, MaxOf(T \ {m})}

\* the neighbour seats of seat q (Directory::neighbours): the seats of its group, the seat at the
\* same rank in the groups before and after (the last group and group 0 are neighbours), and the
\* output head's partners (item 93): group g's partner is the last group's seat of rank g mod P
NbrSeatsOf(q) ==
    LET g == q \div P
        k == q % P
        base == GroupSeats(g) \cup {((g + 1) % G) * P + k, ((g - 1 + G) % G) * P + k}
        head == IF g # LAST THEN {LAST * P + (g % P)}
                ELSE {gg * P + kk : gg \in {gg \in 0 .. LAST - 1 : gg % P = k}, kk \in 0 .. P - 1}
    IN base \cup head

NBRS == [q \in Seats |-> NbrSeatsOf(q)]

-----------------------------------------------------------------------------
(* A node: the Python tuple (ST, SEAT, RDY, RD, X, INP, HV, TK, HS, STK,  *)
(* HID, SV) (the Python's WU and UW are always 0 with the code's rules).  *)
(* The 0/1 fields are BOOLEAN; the bitmaps are sets:                      *)
(*   hv: the sync points y of this round it computed and still holds;     *)
(*   sv: the checkpoints X(q, c) it stores, as pairs <<q, c>>.            *)

Node(st, seat, rdy, rd, x, inp, hv, tk, hs, stk, hid, sv, kt) ==
    [st |-> st,   \* "up", "dead" (shut down, not yet judged gone), "gone"
     seat |-> seat,
     rdy |-> rdy, \* ready (its seat's slice is loaded)
     rd |-> rd,   \* the round it is in (-1: restarted)
     x |-> x,     \* position
     inp |-> inp, \* the input of the next step is there
     hv |-> hv,
     tk |-> tk,   \* tokens it made (last group)
     hs |-> hs,   \* has a state of this round it can compute from
     stk |-> stk, \* stuck: judged it cannot go on, or has nothing to take (said so in its record)
     hid |-> hid, \* the client does not hear it itself
     sv |-> sv,
     kt |-> kt]   \* item 137: the last group's progress as it knows it in its round (-1 out of the
                  \* round): never lower in the round, between the start and top; its record says it

GoneNode(sv) == Node("gone", 0, FALSE, -1, 0, FALSE, {}, 0, FALSE, FALSE, FALSE, sv, -1)

Stores(i, q) == q = i % SEATS \/ q = (i + 1) % SEATS

\* node (or record) n holds X(q, c); the empty state X(q, -1) every node that is not gone has (C1')
Holds(n, q, c) == IF c < 0 THEN n.st # "gone" ELSE <<q, c>> \in n.sv

\* the state after step c is below the kept line (item 132) for one who knows progress t
Behind(c, t) == c < t - K

\* C6's upper bound for one who knows progress t: the start, t, the common checkpoint
Upper(t) == Max(Max(s0, t), cr)

\* the checkpoint step a node without a state pulls first: the start or the common checkpoint
FTarget == Max(s0, cr)

\* Python canon(n, R, top, s0, ru, cr): the canonical form of a node under the new globals.
Canon(n, R2, top2, ru2) ==
    IF n.st = "gone"
    THEN GoneNode(IF ru2 >= RS THEN {} ELSE n.sv)   \* never restarts again: nobody can get its checkpoints
    ELSE LET live == n.rdy /\ n.rd >= R2
             full == live /\ n.hs
             x1 == IF full THEN n.x ELSE 0
             lo == (top2 - K + 1) * J
         IN [n EXCEPT
               !.tk = IF Grp(n.seat) # LAST THEN 0 ELSE n.tk,
               !.x = x1,
               !.inp = full /\ n.inp /\ x1 % J = 0 /\ x1 < LJ,
               !.hv = IF ~full THEN {} ELSE IF lo > 0 THEN {y \in n.hv : y >= lo} ELSE n.hv,
               !.hs = full,
               !.stk = live /\ n.stk,
               !.hid = IF n.st = "dead" THEN FALSE ELSE n.hid,
               !.kt = IF n.rd = R2 THEN n.kt ELSE -1]

-----------------------------------------------------------------------------
(* Initial state *)

Init ==
    /\ nodes = [i \in Nodes |->
                  Canon(Node("up", i % SEATS, TRUE, 0, 0, FALSE, {}, 0, TRUE, FALSE, FALSE, {}, -1), 0, -1, 0)]
    /\ R = 0 /\ ct = 0 /\ top = -1 /\ fu = 0 /\ ru = 0 /\ hu = 0 /\ so = 0 /\ sol = 0
    /\ stale = {} /\ s0 = -1 /\ cc = -1 /\ cr = -1 /\ cc2 = -1 /\ de = {} /\ fz = {} /\ ckt = -1
    /\ cru = 0

-----------------------------------------------------------------------------
(* The client's view (view_of): node -> record, for the nodes it hears of: *)
(* not gone, and not hidden unless an up neighbour it hears is there (B2).  *)
(* A stale record replaces the node's own; a node heard only through a     *)
(* neighbour keeps the checkpoints of when it was last heard (nbrrec;      *)
(* none if its seat or readiness changed since).                           *)

StaleIdx == {e.node : e \in stale}

SeenIn(nd, i) ==
    \/ ~nd[i].hid
    \/ \E j \in Nodes \ {i} : nd[j].st = "up" /\ ~nd[j].hid /\ nd[j].seat \in NBRS[nd[i].seat]

Seen(i) == SeenIn(nodes, i)

Visible == {i \in Nodes : nodes[i].st # "gone" /\ Seen(i)}

BaseRec(i) == IF i \in StaleIdx THEN (CHOOSE e \in stale : e.node = i).rec ELSE nodes[i]

ViewRec(i) ==
    LET b == BaseRec(i) IN
    IF \E e \in fz : e.node = i
    THEN LET e == CHOOSE e \in fz : e.node = i
         IN [b EXCEPT !.sv = IF b.seat = e.seat /\ b.rdy = e.rdy THEN e.sv ELSE {}]
    ELSE b

View == [i \in Visible |-> ViewRec(i)]

\* the part of view v of the nodes that are up (the quiet rule: the dead are quiet)
ViewUp(v) == [i \in {i \in DOMAIN v : nodes[i].st = "up"} |-> v[i]]

On(v, p) == {i \in DOMAIN v : v[i].seat = p}

\* stalebound: the progress view v tells the client (NodeView::last_step): the tokens of this round
\* (at most top), the start, the last group's records in view, and (item 137) the progress every
\* record of this round in view says its node knows
CTopSeen(v) ==
    MaxOf({Min(ct - 1, top), s0} \cup
          {v[i].x \div J - 1 : i \in {i \in DOMAIN v : Grp(v[i].seat) = LAST /\ v[i].rd = R /\ v[i].rdy /\ v[i].hs}})
CTop(v) == Max(CTopSeen(v), MaxOf({v[i].kt : i \in {i \in DOMAIN v : v[i].rd = R}} \cup {-1}))
\* item 137: the progress the client goes by (Client::last_step): the farthest of this round, the
\* views before this state's (ckt) and this one
CTopK(v) == Max(ckt, CTop(v))

-----------------------------------------------------------------------------
(* Emitting a successor (Python emit and mkstate).                        *)
(* g: the new globals, a record with the variables' names.                *)

Glob == [R |-> R, ct |-> ct, top |-> top, fu |-> fu, ru |-> ru, hu |-> hu, so |-> so,
         sol |-> sol, stale |-> stale, s0 |-> s0, cc |-> cc, cr |-> cr, cc2 |-> cc2, de |-> de,
         fz |-> fz, cru |-> cru]

\* The client's stale records go when the last group's progress moves.
StaleAfter(g) == IF g.top # top THEN {} ELSE g.stale

\* nl: the new raw nodes; every node is canonicalized under the new globals; fz keeps the
\* nodes still hidden; the client takes in this state's view (ckt, item 137), and a new round
\* starts it again at its start
Emit(nl, g) ==
    LET nn == [j \in Nodes |-> Canon(nl[j], g.R, g.top, g.ru)] IN
    /\ nodes' = nn
    /\ R' = g.R /\ ct' = g.ct /\ top' = g.top /\ fu' = g.fu /\ ru' = g.ru /\ hu' = g.hu
    /\ so' = g.so /\ sol' = g.sol /\ s0' = g.s0 /\ cc' = g.cc /\ cr' = g.cr /\ cc2' = g.cc2
    /\ de' = g.de
    /\ stale' = StaleAfter(g)
    /\ fz' = {e \in g.fz : nn[e.node].hid}
    /\ ckt' = IF g.R # R THEN g.s0 ELSE IF g.cru # cru THEN CTop(View) ELSE CTopK(View)
    /\ cru' = g.cru

\* emit(..., may_stale=True): node i's event; besides the plain successor, one where the
\* client still has node i's previous record (the '~' side-copy)
EmitMay(i, nl, g) ==
    LET stl == StaleAfter(g)
        side == /\ S > 0 /\ Cardinality(stl) < S /\ i \notin StaleIdx
                /\ g.top = top
                /\ Canon(nl[i], g.R, g.top, g.ru) # nodes[i]
    IN \/ Emit(nl, g)
       \/ /\ side
          /\ Emit(nl, [g EXCEPT !.stale = stl \cup {[node |-> i, rec |-> nodes[i], early |-> FALSE]}])

\* node i's event alone
EmitNode(i, new, g) == Emit([nodes EXCEPT ![i] = new], g)
EmitNodeMay(i, new, g) == EmitMay(i, [nodes EXCEPT ![i] = new], g)

DropStale(i) == {e \in stale : e.node # i}

-----------------------------------------------------------------------------
(* Checkpoint helpers *)

\* deadsrc: X(q, c) is a remembered dead end for the holders H: some entry for c and seat q has
\* every one of H among its holders
RememberedDead(q, c, H) == \E e \in de : e.c = c /\ q \in e.qs /\ \A u \in H : <<u, q>> \in e.hs

\* told_holders: the holders of X(q, c) the client counts in view v (the list it tells a node
\* that pulls); a remembered dead end is not told
HoldersIn(v, q, c) == {u \in DOMAIN v : Holds(v[u], q, c)}
ToldHolders(v, q, c) ==
    LET H == HoldersIn(v, q, c)
    IN IF c >= 0 /\ RememberedDead(q, c, H) THEN {} ELSE H

\* the holders R10 and R10' count: the same (deadsrc; the broken deadsrcbad counts dead ends)
ToldHoldersR10(v, q, c) == ToldHolders(v, q, c)

\* the kept line as the client applies it (the broken linebad does not)
BehindC(c, t) == Behind(c, t)
BehindAs(cl, c, t) == IF cl THEN BehindC(c, t) ELSE Behind(c, t)

\* a checkpoint step within [start, upper bound] (the broken cp_anysave: any)
InRange(c, hi) == s0 <= c /\ c <= hi

\* own_restore: the latest own checkpoint of n's seat (the empty state too when the start is -1),
\* not before the start, within the upper bound, above step `above`, not below the kept line,
\* for one who knows progress t (NONE: none); cl: as the client sees it
OwnRestore(n, t, above, cl) ==
    LET hi == Upper(t)
        C == {c \in (IF s0 < 0 THEN {-1} ELSE {}) \cup CP :
                /\ c > above
                /\ Holds(n, n.seat, c)
                /\ InRange(c, hi)
                /\ ~BehindAs(cl, c, t)}
    IN IF C = {} THEN NONE ELSE MaxOf(C)

\* targets: the steps node i (seat q) pulls: max(start, common), and (far) every step of the
\* client's list within [start, upper bound]; above `above`, not below the line
Targets(i, q, v, t, above, cl) ==
    LET f == FTarget
        hi == Upper(t)
        T1 == IF f >= 0 /\ f > above /\ ~BehindAs(cl, f, t) THEN {f} ELSE {}
        T2 == IF i \in DOMAIN v
              THEN {c \in CP : /\ s0 <= c /\ c <= hi /\ c > above /\ ~BehindAs(cl, c, t)
                               /\ ToldHolders(v, q, c) # {}}
              ELSE {}
    IN T1 \cup T2

\* can X(q, .) be pulled from node j (record m) by the layout (P1)?
Askable(j, m, q) == m.seat = q \/ Stores(j, q)

\* get_choice: what node i (no usable state, or stuck at step `above`) takes, for one who knows
\* progress t: its own checkpoint or the farthest target it can pull, whichever is farther;
\* "wait" when a target's only sources are shut down and not yet judged gone (alsoDead).
\* kind "own" / "pull" / "wait" / "none".
GetChoice(i, v, t, above, alsoDead) ==
    LET n == nodes[i]
        q == n.seat
        own == OwnRestore(n, t, above, FALSE)
        listed == i \in DOMAIN v
        Src(c) == {u \in Nodes \ {i} :
                     /\ nodes[u].st \in {"up", "dead"}
                     /\ Holds(nodes[u], q, c)
                     /\ \/ Askable(u, nodes[u], q)
                        \/ listed /\ u \in DOMAIN v /\ Holds(v[u], q, c)}
        HasUp(c) == \E u \in Src(c) : nodes[u].st = "up"
        HasDead(c) == \E u \in Src(c) : nodes[u].st = "dead"
        D == {c \in Targets(i, q, v, t, above, FALSE) :
                (own # NONE /\ own >= c) \/ HasUp(c) \/ (alsoDead /\ HasDead(c))}
    IN IF D # {}
       THEN LET c == MaxOf(D) IN
            IF own # NONE /\ own >= c THEN [kind |-> "own", c |-> own]
            ELSE IF HasUp(c) THEN [kind |-> "pull", c |-> c]
            ELSE [kind |-> "wait", c |-> c]
       ELSE IF own # NONE THEN [kind |-> "own", c |-> own] ELSE [kind |-> "none", c |-> NONE]

\* client_sees_get: does the client, knowing progress t, see something node i (record rec) can
\* take: its own checkpoint, or a target that someone else on its list holds?
ClientSeesGet(i, rec, v, t, above) ==
    \/ OwnRestore(rec, t, above, TRUE) # NONE
    \/ \E c \in Targets(i, rec.seat, v, t, above, TRUE) : ToldHoldersR10(v, rec.seat, c) \ {i} # {}

\* group 0 starting from X(q, c): did the input of step c + 1 (the token) come with it?
G0Inp(seat, c) == seat < P /\ c + 1 <= top + W

\* the tokens a node starting from X(q, c) has: the checkpoint carries the token of step c
CPTok(n, c) == IF Grp(n.seat) = LAST THEN Max(n.tk, c + 1) ELSE n.tk

\* node n starts from X(seat, c), with its token (c = -1: the empty state); it keeps the
\* values it holds and the checkpoint
RestoreNode(n, c) ==
    IF c < 0
    THEN Node("up", n.seat, TRUE, R, 0, n.seat < P, n.hv, n.tk, TRUE, FALSE, n.hid, n.sv, n.kt)
    ELSE Node("up", n.seat, TRUE, R, (c + 1) * J, G0Inp(n.seat, c), n.hv, CPTok(n, c),
              TRUE, FALSE, n.hid, n.sv \cup {<<n.seat, c>>}, n.kt)

\* a last-group node starting from X(q, c): its record says step c is done
RTop2(n, c) == IF Grp(n.seat) = LAST THEN Max(top, c) ELSE top

\* stalebound: the progress a node may know: any in [start, top] (NodeRequest::top: what the values,
\* the polls and the last stage's records told it, never the common checkpoint; Upper adds that)
KT == s0 .. top
\* item 137: node n's choices, never below what it knew (its kt)
KTn(n) == Max(n.kt, s0) .. top

-----------------------------------------------------------------------------
(* Computing *)

\* the nodes that can compute now
Act == {i \in Nodes : nodes[i].st = "up" /\ nodes[i].rdy /\ nodes[i].rd = R /\ nodes[i].hs}

TokMax ==
    LET T == {nodes[i].tk : i \in {i \in Nodes : nodes[i].st = "up" /\ Grp(nodes[i].seat) = LAST}}
    IN MaxOf(T \cup {0})

\* can_input: is the input of the next step there for node i (in Act)? (hstage: the group
\* before hands over its value from any of its seats)
CanInput(i) ==
    LET n == nodes[i]
        s == n.x \div J
    IN IF n.seat < P
       THEN s = 0 \/ (s <= top + W /\ (ct >= s \/ TokMax >= s))
       ELSE \E b \in Act : Grp(nodes[b].seat) = Grp(n.seat) - 1 /\ (s * J + J - 1) \in nodes[b].hv

\* can_sync: can node i (in Act) have the sum of its sync point x?
CanSync(i) ==
    LET x == nodes[i].x
        Same == {b \in Act : Grp(nodes[b].seat) = Grp(nodes[i].seat)}
    IN \/ \E b \in Same : x \in nodes[b].hv
       \/ {nodes[b].seat % P : b \in {b \in Same : nodes[b].x = x /\ (x % J # 0 \/ nodes[b].inp)}}
            = 0 .. P - 1

NeedsInput(i) == nodes[i].x % J = 0 /\ ~nodes[i].inp

\* head (item 93): the output head's rows need an up, ready node on every seat
HeadOk == \A q \in Seats : \E m \in Nodes : nodes[m].st = "up" /\ nodes[m].rdy /\ nodes[m].seat = q

Waiting(i) ==
    /\ i \in Act /\ nodes[i].x < LJ
    /\ IF NeedsInput(i) THEN ~CanInput(i) ELSE ~CanSync(i)

\* in: the input of the next step arrives
In(i) ==
    /\ i \in Act /\ nodes[i].x < LJ /\ NeedsInput(i) /\ CanInput(i)
    /\ EmitNodeMay(i, [nodes[i] EXCEPT !.inp = TRUE], Glob)

\* sy: a sync; at the end of a checkpoint step (not below the second level) the node takes
\* X(q, c) and pushes it to any subset of the up nodes on other seats that store the seat;
\* or (ownrefuse) its storage refuses it: not kept, not said, not pushed. The last group does
\* not finish a step (its token) while the output head lacks a node on some seat.
Sync(i) ==
    LET n == nodes[i]
        x2 == n.x + 1
        s == x2 \div J - 1
        ends == x2 % J = 0
        last == Grp(n.seat) = LAST
        tk2 == IF ends /\ last /\ s + 1 > n.tk THEN s + 1 ELSE n.tk
        top2 == IF ends /\ last /\ s > top THEN s ELSE top
        save == ends /\ s \in CP /\ s >= cc2
        b == <<n.seat, s>>
        Tgt == IF ~save THEN {}
               ELSE {j \in Nodes \ {i} : /\ nodes[j].st = "up" /\ nodes[j].seat # n.seat
                                         /\ Stores(j, n.seat) /\ ~(b \in nodes[j].sv)}
        New(sv) == Node("up", n.seat, TRUE, R, x2, FALSE, n.hv \cup {n.x}, tk2, n.hs, FALSE, n.hid, sv, n.kt)
    IN /\ i \in Act /\ n.x < LJ /\ ~NeedsInput(i) /\ CanSync(i)
       /\ ~(ends /\ last /\ ~HeadOk)
       /\ \/ /\ save
             /\ EmitMay(i, [nodes EXCEPT ![i] = New(n.sv)], [Glob EXCEPT !.top = top2])
          \/ \E T \in SUBSET Tgt :
               EmitMay(i, [j \in Nodes |-> IF j = i THEN New(IF save THEN n.sv \cup {b} ELSE n.sv)
                                          ELSE IF j \in T THEN [nodes[j] EXCEPT !.sv = @ \cup {b}]
                                          ELSE nodes[j]],
                       [Glob EXCEPT !.top = top2])

-----------------------------------------------------------------------------
(* A node's other events *)

\* rd: the node hears of the new round: from its own X(q, start) unless it is below the line
\* (stalebound: by the progress it knows, any in [start, top], which it keeps: item 137), else
\* the empty state (start -1) or "fetching"
Round(i) ==
    LET n == nodes[i]
        own0 == s0 >= 0 /\ n.rdy /\ Holds(n, n.seat, s0)
    IN /\ n.st = "up" /\ n.rd < R
       /\ \E k \in KT :
            IF own0 /\ ~Behind(s0, k)
            THEN EmitNodeMay(i, [RestoreNode(n, s0) EXCEPT !.kt = k], [Glob EXCEPT !.top = RTop2(n, s0)])
            ELSE EmitNodeMay(i, Node("up", n.seat, n.rdy, R, 0, FALSE, {}, n.tk, n.rdy /\ s0 < 0, FALSE,
                                     n.hid, n.sv, k), Glob)

\* ld: the node finishes loading its seat's slice
Load(i) ==
    LET n == nodes[i] IN
    /\ n.st = "up" /\ ~n.rdy
    /\ EmitNodeMay(i, Node("up", n.seat, TRUE, n.rd, 0, FALSE, {}, n.tk, n.hs, FALSE, n.hid, n.sv, n.kt), Glob)

\* rv / fe / sf: a ready node of this round without a state, or stuck (C7), takes the farthest
\* it can get (its own or pulled), for any progress it may know (not below what it knew), which
\* it keeps and its record says (item 137); nothing at all: it says so
Take(i, v) ==
    LET n == nodes[i]
        above == IF n.hs THEN n.x \div J - 1 ELSE NONE
    IN /\ n.st = "up" /\ n.rdy /\ n.rd = R /\ (~n.hs \/ n.stk)
       /\ \E kt \in KTn(n) :
            LET ch == GetChoice(i, v, kt, above, TRUE) IN
            \/ /\ ch.kind \in {"own", "pull"}
               /\ EmitNodeMay(i, [RestoreNode(n, ch.c) EXCEPT !.kt = kt], [Glob EXCEPT !.top = RTop2(n, ch.c)])
            \/ /\ ch.kind = "none" /\ ~n.hs /\ ~n.stk
               /\ EmitNodeMay(i, [n EXCEPT !.stk = TRUE, !.kt = kt], Glob)

\* ov (ownfar, item 77): a node with a usable state, between two steps, moves to a farther own
\* checkpoint (within the upper bound, not below the line) for any progress it may know
OwnFarTarget(n, kt) == OwnRestore(n, kt, n.x \div J - 1, FALSE)

OwnFar(i) ==
    LET n == nodes[i] IN
    /\ n.st = "up" /\ n.rdy /\ n.rd = R /\ n.hs /\ ~n.stk /\ n.x % J = 0
    /\ \E kt \in KTn(n) :
         LET c == OwnFarTarget(n, kt) IN
         /\ c # NONE
         /\ EmitNodeMay(i, [RestoreNode(n, c) EXCEPT !.kt = kt], [Glob EXCEPT !.top = RTop2(n, c)])

\* dr: the node drops the checkpoints below this attempt's second level
DropBelow(n) == {qc \in n.sv : qc[2] < cc2}

DropSaves(i) ==
    LET n == nodes[i]
        drop == DropBelow(n)
    IN /\ n.st = "up" /\ drop # {}
       /\ EmitNodeMay(i, [n EXCEPT !.sv = @ \ drop], Glob)

\* lp (latepush): a node of the seat with a usable state pushes a checkpoint of its seat it holds
\* (not below the second level) to any non-empty subset of the storers that lack it
LatePush(i) ==
    LET n == nodes[i]
        q == n.seat
    IN /\ n.st = "up" /\ n.rdy /\ n.rd = R /\ n.hs /\ ~n.stk
       /\ \E c \in CP :
            LET b == <<q, c>>
                Tgt == {j \in Nodes \ {i} : /\ nodes[j].st = "up" /\ nodes[j].seat # q
                                            /\ Stores(j, q) /\ ~(b \in nodes[j].sv)}
            IN /\ c >= cc2 /\ b \in n.sv
               /\ \E T \in (SUBSET Tgt) \ {{}} :
                    Emit([j \in Nodes |-> IF j \in T THEN [nodes[j] EXCEPT !.sv = @ \cup {b}] ELSE nodes[j]],
                         Glob)

\* sn: node i takes the whole state of node u of its seat (with the token, group 0)
Snapshot(i, u) ==
    LET n == nodes[i]
        m == nodes[u]
    IN /\ u # i
       /\ n.st = "up" /\ n.rdy /\ n.rd = R
       /\ m.st = "up" /\ m.seat = n.seat /\ m.rdy /\ m.rd = R
       /\ m.hs /\ ~m.stk /\ (~n.hs \/ m.x \div J > n.x \div J)
       /\ EmitNodeMay(i, Node("up", n.seat, TRUE, R, m.x, IF n.seat < P THEN m.inp ELSE FALSE,
                              n.hv, Max(n.tk, m.tk), TRUE, FALSE, n.hid, n.sv, n.kt), Glob)

\* rpos: the position node j will compute from (NONE: none): with a usable state its position;
\* without one, or stuck, what it would take (waiting for a shut-down source counts)
RPos(j, v) ==
    LET m == nodes[j] IN
    IF ~m.rdy THEN NONE
    ELSE IF m.rd = R /\ (~m.hs \/ m.stk)
    THEN LET ch == GetChoice(j, v, top, IF m.hs THEN m.x \div J - 1 ELSE NONE, TRUE)
         IN IF ch.kind = "none" THEN NONE ELSE (ch.c + 1) * J
    ELSE IF m.hs THEN m.x
    ELSE NONE

\* dead_end (7.1): has the value node i waits for come to an end?
DeadEnd(i, v) ==
    LET w == nodes[i]
        g == Grp(w.seat)
        x == w.x
        s == x \div J
    IN IF x % J = 0 /\ ~w.inp
       THEN \* waiting for the input from the group before (any of its seats)
            /\ g # 0
            /\ LET M == {m \in Nodes : nodes[m].st # "gone" /\ Grp(nodes[m].seat) = g - 1}
                   Q == {m \in M : RPos(m, v) # NONE}
               IN /\ \A m \in M : nodes[m].st = "up" /\ nodes[m].rd = R
                  /\ Q # {}
                  /\ \A m \in Q : RPos(m, v) >= (s + 1) * J
       ELSE \* waiting for a sum: every node of the group is up and in this round, and on some
            \* other seat of the group every node that will compute is past x
            /\ \A b \in Nodes \ {i} : (nodes[b].st # "gone" /\ Grp(nodes[b].seat) = g)
                                         => (nodes[b].st = "up" /\ nodes[b].rd = R)
            /\ \E p2 \in GroupSeats(g) \ {w.seat} :
                 LET Q == {m \in Nodes : nodes[m].st # "gone" /\ nodes[m].seat = p2 /\ RPos(m, v) # NONE}
                 IN Q # {} /\ \A m \in Q : RPos(m, v) > x

\* st: rule A, the waiting node judges it cannot go on
Stuck(i, v) ==
    /\ Waiting(i) /\ ~nodes[i].stk
    /\ DeadEnd(i, v)
    /\ EmitNodeMay(i, [nodes[i] EXCEPT !.stk = TRUE], Glob)

\* kill: shutdown; the stale records left are now older than a kill
Kill(i) ==
    /\ nodes[i].st = "up" /\ fu < F
    /\ EmitNode(i, [nodes[i] EXCEPT !.st = "dead"],
                [Glob EXCEPT !.fu = fu + 1, !.so = 0, !.sol = 0,
                             !.stale = {[e EXCEPT !.early = TRUE] : e \in DropStale(i)}])

\* show / hide: the client hears again / stops hearing an up node itself; from a hide on it
\* keeps the node's checkpoints as they are (nbrrec)
Show(i) ==
    /\ HB > 0 /\ nodes[i].st = "up" /\ nodes[i].hid
    /\ EmitNode(i, [nodes[i] EXCEPT !.hid = FALSE], [Glob EXCEPT !.so = 0, !.sol = 0])

Hide(i) ==
    LET n == nodes[i] IN
    /\ HB > 0 /\ n.st = "up" /\ ~n.hid /\ hu < HB
    /\ EmitNode(i, [n EXCEPT !.hid = TRUE],
                [Glob EXCEPT !.hu = hu + 1, !.so = 0, !.sol = 0, !.stale = DropStale(i),
                             !.fz = fz \cup {[node |-> i, seat |-> n.seat, rdy |-> n.rdy, sv |-> n.sv]}])

\* gone: the client judges a dead node gone; the stale records older than a kill go
Gone(i) ==
    /\ nodes[i].st = "dead"
    /\ EmitNode(i, GoneNode(nodes[i].sv),
                [Glob EXCEPT !.sol = 0, !.stale = {e \in stale : ~e.early}])

\* up: restart of a dead or gone node; its checkpoints are in its storage
Up(i) ==
    /\ nodes[i].st # "up" /\ ru < RS
    /\ EmitNode(i, Node("up", i % SEATS, FALSE, -1, 0, FALSE, {}, 0, FALSE, FALSE, FALSE, nodes[i].sv, -1),
                [Glob EXCEPT !.ru = ru + 1, !.so = 0, !.sol = 0])

-----------------------------------------------------------------------------
(* The client *)

\* ask: the client asks again and gets the node's current record
Ask(e) ==
    /\ e \in stale
    /\ Emit(nodes, [Glob EXCEPT !.stale = DropStale(e.node)])

\* a token the client can get: from a last-group node it hears, or (tok0) from a group-0 node
\* that has it as an input: one that finished step d has the first d tokens, one that has the
\* input of the next step or is inside it has d + 1
TokNow ==
    \E i \in Nodes :
        LET n == nodes[i] IN
        /\ n.st = "up" /\ Seen(i)
        /\ \/ Grp(n.seat) = LAST /\ n.tk > ct
           \/ /\ Grp(n.seat) = 0 /\ n.hs /\ n.x >= J
              /\ (n.x \div J - 1) + B2N(n.x % J # 0 \/ n.inp) > ct

\* tok: the client gets the next token
Tok ==
    /\ ct < L /\ TokNow
    /\ Emit(nodes, [Glob EXCEPT !.ct = ct + 1])

\* B3: step c is not a dead end of view v, or every seat that was dead there has a new holder
Eligible(v, c, de_) ==
    \A e \in de_ : e.c = c => \A q \in e.qs : \E u \in DOMAIN v : Holds(v[u], q, c) /\ <<u, q>> \notin e.hs

\* common: the largest c such that every seat has a node in view v holding X(q, c) (-1: none)
Common(v, de_) ==
    LET C == {c \in CP : (\A q \in Seats : \E i \in DOMAIN v : Holds(v[i], q, c)) /\ Eligible(v, c, de_)}
    IN IF C = {} THEN -1 ELSE MaxOf(C)

\* ann: the client announces a newer common checkpoint of this attempt (counting the up nodes),
\* not below the floor; this attempt's second level becomes the common one before it (c4att)
Announce(v) ==
    LET c == Common(ViewUp(v), de) IN
    /\ c > cr /\ c >= cc
    /\ Emit(nodes, [Glob EXCEPT !.cc = Max(cc, cr), !.cr = c, !.cc2 = cr])

HasState(n) == n.rdy /\ (n.rd < R \/ (n.hs /\ ~n.stk))

\* keeper (keepgood, possible_moves): the node the client keeps on seat q: of those whose record
\* says usable (this round, ready, not stuck) the farthest; else a ready one, else a loading one;
\* ties by the lower id
KeeperKey(v, i) ==
    LET n == v[i] IN
    IF n.rdy /\ n.rd = R /\ ~n.stk THEN <<2, IF n.hs THEN n.x \div J - 1 ELSE -1, -i>>
    ELSE <<B2N(n.rdy), 0, -i>>

\* On(v, q) is never empty where it is used: a node in view is on its own seat there (its stale
\* record has its current seat, because fill, kill and hide drop it)
Keeper(v, q) == CHOOSE k \in On(v, q) : \A i \in On(v, q) \ {k} : LexLess(KeeperKey(v, i), KeeperKey(v, k))

\* the leaving node's check (R9): if it has a state, the keeper's record shows one farther
\* (the broken nocheck: no check)
FillCheck(v, m, k) ==
    LET n == nodes[m]
        kr == v[k]
    IN \/ ~HasState(n)
       \/ /\ HasState(kr)
          /\ LexLess(<<n.rd, n.x \div J, -m>>, <<kr.rd, kr.x \div J, -k>>)

\* the guard of fill m>p: seat p has no node in view; m (up, in view) is not its seat's keeper,
\* the keeper is up (quietk), and m's check passes
FillGuard(v, m, p) ==
    LET n == nodes[m]
        k == Keeper(v, n.seat)
    IN /\ On(v, p) = {}
       /\ n.st = "up" /\ m \in DOMAIN v
       /\ nodes[k].st = "up"
       /\ k # m
       /\ FillCheck(v, m, k)

\* fill: R9, the client assigns node m to the empty seat p (it keeps its checkpoints: c2)
Fill(v, m, p) ==
    LET n == nodes[m] IN
    /\ FillGuard(v, m, p)
    /\ EmitNode(m, Node("up", p, FALSE, n.rd, 0, FALSE, {}, 0, FALSE, FALSE, FALSE, n.sv, n.kt),
                [Glob EXCEPT !.stale = DropStale(m)])

\* a record of this round, ready, with a usable state
LiveRec(r) == r.rd = R /\ r.rdy /\ r.hs /\ ~r.stk

\* needchain (ShardSummary::needed): does the rest of the request need group g? Not when a node of
\* it (in view, usable) finished the last step; not when the next group does not need it or every
\* seat of the next group has the last step's input (or finished)
DoneG(v, g) == \E i \in DOMAIN v : LiveRec(v[i]) /\ Grp(v[i].seat) = g /\ v[i].x >= LJ
HoldQ(v, q) == \E i \in DOMAIN v : /\ LiveRec(v[i]) /\ v[i].seat = q
                                   /\ \/ v[i].x >= LJ
                                      \/ v[i].x >= (L - 1) * J /\ (v[i].x % J # 0 \/ v[i].inp)
\* every seat of group g has the last step's input (the broken needchainbad: some seat)
GroupHolds(v, g) == \A q \in GroupSeats(g) : HoldQ(v, q)
\* (IF, not \/: inside an action TLC explores both sides of a disjunction, so the recursion
\* must be cut by IF)
RECURSIVE NeedsG(_, _)
NeedsG(v, g) ==
    IF DoneG(v, g) THEN FALSE
    ELSE IF g = LAST THEN TRUE
    ELSE NeedsG(v, g + 1) /\ ~GroupHolds(v, g + 1)

\* fd (found, RememberedDeadEnds::dead_ends_seen): a node the client told holders, whose record
\* says it is stuck and that takes nothing for some progress it may know: every told step
\* farther than its state is remembered as a dead end with the holders told. Told as
\* holders_for: the farthest two steps in [max(start or its progress + 1, line), upper bound]
\* with other holders.
FoundEntries(v) ==
    LET ctop == CTopK(v)
        hif == Upper(ctop)
        Cands == {i \in DOMAIN v :
                    LET n == nodes[i]
                        r == v[i]
                    IN /\ n.st = "up" /\ r.rdy /\ r.rd = R /\ r.stk /\ n.rdy /\ n.rd = R /\ n.stk
                       /\ n.seat = r.seat /\ n.x = r.x /\ n.hs = r.hs
                       /\ \E kt \in KTn(n) : GetChoice(i, v, kt, IF n.hs THEN n.x \div J - 1 ELSE NONE, TRUE).kind = "none"}
        Dn(i) == IF v[i].hs THEN v[i].x \div J - 1 ELSE -2
        Lo(i) == Max(IF v[i].hs THEN Max(s0, Dn(i) + 1) ELSE s0, ctop - K)
        TH(i, c) == ToldHolders(v, v[i].seat, c) \ {i}
        Told(i) == {c \in Top2({c \in CP : Lo(i) <= c /\ c <= hif /\ TH(i, c) # {}}) : c > Dn(i)}
    IN UNION {{[c |-> c, q |-> v[i].seat, hs |-> {<<u, v[i].seat>> : u \in TH(i, c)}] : c \in Told(i)} : i \in Cands}

FoundDe(v) ==
    LET A == FoundEntries(v)
        Cs == {a.c : a \in A}
        NewE(c) == LET old == {e \in de : e.c = c /\ e.kind = 1}
                       As == {a \in A : a.c = c}
                   IN [c |-> c, qs |-> {a.q : a \in As} \cup (UNION {e.qs : e \in old}),
                       hs |-> (UNION {a.hs : a \in As}) \cup (UNION {e.hs : e \in old}), kind |-> 1]
    IN {e \in de : ~(e.kind = 1 /\ e.c \in Cs)} \cup {NewE(c) : c \in Cs}

Found(v) ==
    LET d == FoundDe(v) IN
    /\ d # de
    /\ Emit(nodes, [Glob EXCEPT !.de = d])

\* a node without a state that has not said it found nothing is fetching: the client trusts it
\* when there is a step to pull or it sees something the node can take (the broken cp_fetchbad:
\* a fetching node says it cannot be used)
FetchingCounts(i, r, v, ctop) == FTarget >= 0 \/ ClientSeesGet(i, r, v, ctop, NONE)

\* R10 for seat p: every node in view on it is up, in this round, and the client sees nothing it
\* has or can take; (R10') nobody in view holds a checkpoint it would take; the seat's group is
\* still needed (need, needin, needchain)
SeatBroken(v, p) ==
    LET ctop == CTopK(v)
        hi == Upper(ctop)
        Ps == On(v, p)
        RecsOk ==
            \A i \in Ps :
                LET r == v[i]
                    above == IF r.hs THEN r.x \div J - 1 ELSE NONE
                IN /\ nodes[i].st = "up"
                   /\ r.rd = R
                   /\ r.rdy => ~(\/ r.hs /\ ~r.stk
                                 \/ ~r.hs /\ ~r.stk /\ FetchingCounts(i, r, v, ctop)
                                 \/ ClientSeesGet(i, r, v, ctop, above))
        dmax == MaxOf({v[i].x \div J - 1 : i \in {i \in Ps : v[i].rd = R /\ v[i].rdy /\ v[i].hs}} \cup {-2})
        byLine == \E i \in Ps : v[i].rdy
        Reach == \E c \in (IF s0 < 0 THEN {-1} ELSE {}) \cup CP :
                    /\ s0 <= c /\ c <= hi /\ c > dmax
                    /\ ~(byLine /\ BehindC(c, ctop))
                    /\ ToldHoldersR10(v, p, c) # {}
        g == Grp(p)
        NeedHeld == g # LAST /\ \E q \in GroupSeats(g) : \E i \in On(v, q) :
                       LiveRec(v[i]) /\ v[i].x \div J - 1 >= L - 1
        NeedIn == g # LAST /\ \A q \in GroupSeats(g + 1) : \E i \in On(v, q) :
                     LiveRec(v[i]) /\ (v[i].x >= LJ \/ (v[i].x = LJ - 1 /\ v[i].inp))
    IN RecsOk /\ ~Reach /\ ~NeedHeld /\ ~NeedIn /\ NeedsG(v, g)

\* a common checkpoint below the floor (the highest second level told) is not a start: -1
\* (the broken c4attbad: a restart does not look at the floor; cp_noback: nor does the quiet rule)
StartFloor(c) == IF c < cc THEN -1 ELSE c
QuietFloor(c) == IF c < cc THEN -1 ELSE c

\* the start the client would pick from view w: the common checkpoint, -1 if below the floor
StartOf(w) == QuietFloor(Common(w, de))

\* R10: still short of tokens, none to get, some seat broken, and the quiet (dead) nodes would not
\* change the start
Go(v) ==
    /\ ct < L /\ ~TokNow
    /\ \E p \in Seats : SeatBroken(v, p)
    /\ StartOf(ViewUp(v)) = StartOf(v)

\* The Python does not add a restart that would be the second since the last fault (Z3) or
\* that would exceed RCAP rounds; it counts it. Here Start is disabled then, and these two
\* predicates say such a restart was possible (invariants NoZ3, NoRcap).
Z3Enabled == Go(View) /\ sol + 1 >= 2
RcapEnabled == Go(View) /\ sol + 1 < 2 /\ R + 1 > RCAP

\* start: R10, a new attempt from the common checkpoint (-1 if below the floor). B3: when this
\* round's start had no newer common checkpoint, the broken seats with a ready node that found
\* nothing to fetch make it a dead end with its holders. c4att: the common checkpoint and the
\* second level of the new attempt are its start; the floor rises to it.
Start(v) ==
    LET Br == {p \in Seats : SeatBroken(v, p)}
        Qs == IF s0 >= 0 /\ cr = s0
              THEN {p \in Br : \E i \in On(v, p) : v[i].rdy /\ v[i].rd = R /\ ~v[i].hs /\ v[i].stk}
              ELSE {}
        Hs == {uq \in (DOMAIN v) \X Qs : Holds(v[uq[1]], uq[2], s0)}
        old == {e \in de : e.c = s0 /\ e.kind = 0}
        de2 == IF Qs = {} THEN de
               ELSE (de \ old) \cup {[c |-> s0, qs |-> Qs \cup (UNION {e.qs : e \in old}),
                                      hs |-> Hs \cup (UNION {e.hs : e \in old}), kind |-> 0]}
        s1 == StartFloor(Common(ViewUp(v), de2))
    IN /\ Go(v) /\ sol + 1 < 2 /\ R + 1 <= RCAP
       /\ Emit(nodes, [Glob EXCEPT !.R = R + 1, !.top = s1, !.so = Min(so + 1, 2), !.sol = sol + 1,
                                   !.stale = {}, !.s0 = s1, !.cc = Max(cc, s1), !.cr = s1,
                                   !.cc2 = s1, !.de = de2])

\* replace: the client stops and a node takes its role over. The new client has only what it
\* rebuilds from the nodes: the request and its tokens (every node holds them: ct), the attempt
\* with its start, common checkpoint and second level (told to the nodes, which keep the greatest:
\* R, s0, cr, cc2), and the progress its first view shows (ckt, in Emit). It has no stale records,
\* no dead ends remembered, no floor (the highest second level the old client told), and of the
\* nodes it hears only through a neighbour it knows that they are there, not their checkpoints
\* (a directory's record carries none). It hears the nodes the old client heard (hid): where it
\* sits in the network is not modelled.
Replace ==
    /\ cru < CR
    /\ Emit(nodes, [Glob EXCEPT !.cru = cru + 1, !.so = 0, !.sol = 0, !.stale = {}, !.cc = -1,
                                !.de = {}, !.fz = {[e EXCEPT !.sv = {}] : e \in fz}])

-----------------------------------------------------------------------------

\* (the view is computed once per state; every action on its own line, so that TLC's traces name it)
Next ==
    LET v == View IN
    \/ \E i \in Nodes : In(i)
    \/ \E i \in Nodes : Sync(i)
    \/ \E i \in Nodes : Round(i)
    \/ \E i \in Nodes : Load(i)
    \/ \E i \in Nodes : Take(i, v)
    \/ \E i \in Nodes : OwnFar(i)
    \/ \E i \in Nodes : DropSaves(i)
    \/ \E i \in Nodes : LatePush(i)
    \/ \E i, u \in Nodes : Snapshot(i, u)
    \/ \E i \in Nodes : Stuck(i, v)
    \/ \E i \in Nodes : Kill(i)
    \/ \E i \in Nodes : Show(i)
    \/ \E i \in Nodes : Hide(i)
    \/ \E i \in Nodes : Gone(i)
    \/ \E i \in Nodes : Up(i)
    \/ \E e \in stale : Ask(e)
    \/ Tok
    \/ Announce(v)
    \/ Found(v)
    \/ \E m \in Nodes, p \in Seats : Fill(v, m, p)
    \/ Start(v)
    \/ Replace

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* What must not happen (the Python's zero columns). *)

Finished == ct >= L
Infeasible == Cardinality({i \in Nodes : nodes[i].st = "up"}) < SEATS

\* Z2: a state with no successor (and no pruned restart) that is neither finished nor infeasible
NoZ2 == Finished \/ Infeasible \/ Z3Enabled \/ RcapEnabled \/ ENABLED Next

\* N1: finished, and a node stays behind another node of its seat forever
StuckBehind ==
    \E i \in Nodes :
        LET n == nodes[i] IN
        /\ n.st = "up" /\ n.rdy
        /\ \E u \in Nodes : LET m == nodes[u] IN
              /\ m.st = "up" /\ m.seat = n.seat /\ m.rdy /\ m.rd = R /\ m.hs /\ ~m.stk
              /\ n.rd < R \/ m.x \div J > n.x \div J
NoN1 == ~(Finished /\ StuckBehind /\ ~Z3Enabled /\ ~RcapEnabled /\ ~ENABLED Next)

\* Z3: the client restarts twice with no fault in between; RCAP: too many rounds
NoZ3 == ~Z3Enabled
NoRcap == ~RcapEnabled

\* S2 / S2w / S2h: an assignment moves the farthest state of its seat
MovesFarthestKind(v, m) ==
    LET n == nodes[m]
        O == {u \in Nodes \ {m} : /\ nodes[u].st = "up" /\ nodes[u].seat = n.seat
                                  /\ nodes[u].rdy /\ nodes[u].rd = R /\ nodes[u].hs}
        Same == {u \in O : nodes[u].x \div J >= n.x \div J}
    IN IF ~(n.rdy /\ n.rd = R /\ n.hs /\ ~n.stk) THEN "none"
       ELSE IF Same = {} THEN (IF nodes[Keeper(v, n.seat)].st = "up" THEN "S2" ELSE "S2w")
       ELSE IF \A u \in Same : ~(n.hv \subseteq nodes[u].hv) THEN "S2h"
       ELSE "none"

FillMoves(kind) == LET v == View IN \E m \in Nodes, p \in Seats : FillGuard(v, m, p) /\ MovesFarthestKind(v, m) = kind
NoS2 == ~FillMoves("S2")
\* S2w and S2h are budget counts in the Python (non-zero in the correct rules), not checked:
NoS2w == ~FillMoves("S2w")
NoS2h == ~FillMoves("S2h")

\* CYCLE: the rank strictly increases on every transition (no event repeats a state)

\* a node's part of the sums in the rank: <<hi, lo, nh, live, sr, nr, sx, sh, ss, stk, hid>>
\* (hi / lo: its checkpoints not below / below line_, the round's second level below which nodes
\* drop them (c4att); the rest only for nodes that are not gone; nh: not heard, hid: hidden)
RankPart(nd, i, line_) ==
    LET n == nd[i]
        hi == Cardinality({qc \in n.sv : qc[2] >= line_})
        lo == Cardinality(n.sv) - hi
    IN IF n.st = "gone" THEN <<hi, lo, 0, 0, 0, 0, 0, 0, 0, 0, 0>>
       ELSE <<hi, lo, B2N(~SeenIn(nd, i)), 1, n.rd, B2N(n.rdy), 2 * n.x + B2N(n.inp), B2N(n.hs),
              B2N(n.stk), n.tk, B2N(n.hid)>>

RECURSIVE RankSum(_, _, _)
RankSum(nd, line_, k) ==
    IF k >= N THEN <<0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>>
    ELSE LET a == RankPart(nd, k, line_)
             b == RankSum(nd, line_, k + 1)
         IN [j \in 1 .. 11 |-> a[j] + b[j]]

\* the size of the remembered dead ends: seats plus holders over all entries
RECURSIVE DeSize(_)
DeSize(T) == IF T = {} THEN 0
             ELSE LET e == CHOOSE e \in T : TRUE IN Cardinality(e.qs) + Cardinality(e.hs) + DeSize(T \ {e})

\* the Python rank() of a state given by its variables: (faults, -not heard, -hidden, gone, seats
\* heard, R, sum rd, sum rdy, sum 2x+inp, sum hs, sum stk, sum tk, ct, top, cc, cr, cc2,
\* checkpoints not below cc2, -those below, all checkpoints, -stale records, dead-end size).
\* The Python split the checkpoints at the floor cc; with c4att the nodes drop below this round's
\* second level cc2 (<= cc), and a checkpoint pushed between the two stays: split at cc2, a push is
\* progress (it made NoCycle fail on p1-n3f1-cp012, every time on a LatePush; item 42)
RankOf(nd, R_, ct_, top_, fu_, ru_, hu_, cru_, stale_, cc_, cr_, cc2_, de_) ==
    LET v == RankSum(nd, cc2_, 0)
        heard == Cardinality({nd[i].seat : i \in {i \in Nodes : nd[i].st # "gone" /\ SeenIn(nd, i)}})
    IN <<fu_ + ru_ + hu_ + cru_, -v[3], -v[11], N - v[4], heard, R_, v[5], v[6], v[7], v[8], v[9], v[10],
         ct_, top_, cc_, cr_, cc2_, v[1], -v[2], v[1] + v[2], -Cardinality(stale_), DeSize(de_)>>

Rank == RankOf(nodes, R, ct, top, fu, ru, hu, cru, stale, cc, cr, cc2, de)

RankUp == LexLess(Rank, RankOf(nodes', R', ct', top', fu', ru', hu', cru', stale', cc', cr', cc2', de'))
NoCycle == [][RankUp]_vars

-----------------------------------------------------------------------------
(* Deliberately broken variants (the Python's flags of the same names). A *)
(* .cfg swaps one in for the definition it breaks ("Op <- OpBroken"); each *)
(* must be caught by some check.                                           *)

\* c4attbad: a restart does not look at the floor (StartFloor <- NoFloor);
\* cp_noback: neither does the quiet rule (also QuietFloor <- NoFloor)
NoFloor(c) == c

\* cp_fetchbad: a fetching node says in its record that it cannot be used
\* (FetchingCounts <- FetchingCountsBad)
FetchingCountsBad(i, r, v, ctop) == FALSE

\* cp_notok: checkpoints do not carry the token (G0Inp <- G0InpNoTok, CPTok <- CPTokNone)
G0InpNoTok(seat, c) == FALSE
CPTokNone(n, c) == n.tk

\* cp_dropnewer: a node drops a checkpoint when it holds a newer one of the seat, not by the
\* second level (DropBelow <- DropBelowNewer)
DropBelowNewer(n) == {qc \in n.sv : \E c2 \in CP : c2 > qc[2] /\ <<qc[1], c2>> \in n.sv}

\* cp_anysave: a node takes its own checkpoint outside [start, upper bound] too
\* (InRange <- InRangeAny)
InRangeAny(c, hi) == TRUE

\* nocheck: the leaving node does not check the assignment (FillCheck <- FillCheckNone)
FillCheckNone(v, m, k) == TRUE

\* linebad: nodes keep to the line, the client does not (BehindC <- BehindNever)
BehindNever(c, t) == FALSE

\* deadsrcbad: the lists leave out remembered dead ends, R10 and R10' still count them
\* (ToldHoldersR10 <- HoldersIn)

\* needchainbad: a group is not needed once some seat of the next group has the last step's
\* input (GroupHolds <- GroupHoldsAny)
GroupHoldsAny(v, g) == \E q \in GroupSeats(g) : HoldQ(v, q)

\* ownfarbad: item 77 without the upper bound: the farthest own checkpoint
\* (OwnFarTarget <- OwnFarTargetAny)
OwnFarTargetAny(n, kt) ==
    LET C == {c \in CP : c > n.x \div J - 1 /\ <<n.seat, c>> \in n.sv}
    IN IF C = {} THEN NONE ELSE MaxOf(C)

\* item 137, the code before it in two halves: the client does not count the progress the nodes
\* say (CTop <- CTopNoSaid); it goes by this view alone, not the farthest of the round
\* (CTopK <- CTopNoKeep); both: the code as it was
CTopNoSaid(v) == CTopSeen(v)
CTopNoKeep(v) == CTop(v)

\* replacelag: the new client takes the tokens from a node that holds them as of the last poll it
\* answered, one behind the client's, not the most any node holds (Replace <- ReplaceLagging)
ReplaceLagging ==
    /\ cru < CR
    /\ Emit(nodes, [Glob EXCEPT !.cru = cru + 1, !.ct = Max(ct - 1, 0), !.so = 0, !.sol = 0,
                                !.stale = {}, !.cc = -1, !.de = {}, !.fz = {[e EXCEPT !.sv = {}] : e \in fz}])

=============================================================================
