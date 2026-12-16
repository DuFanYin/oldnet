------------------------------ MODULE SysModel ------------------------------
(***************************************************************************)
(* The system model of the protocol, rule A with checkpoints: a faithful   *)
(* translation of the exhaustive checker runs/tla-ref/sysmodel_exhaust.py  *)
(* (the reference; its names are kept, see README.md for the mapping).    *)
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
    CP          \* the checkpoint steps (a set; {} = no checkpoints)

\* Flags (BOOLEAN), named as in the Python --flags. Alternatives of the current rules:
CONSTANTS cp_noline,     \* the rule before item 132: no kept line (saves below it are taken too)
          cp_fetchstart, \* a node without a state fetches X(q, start) only, not X(q, max(start, announced))
          cp_keepcc,     \* M45: an announced common save still counts after a restart
          cp_nofloor,    \* M48 first version: at a restart the common save goes back to the start
          cp_askable,    \* the code's pull (P1): saves are pulled only from the seat's nodes and its storers
          cp_leave,      \* the P1 fix: leaving a seat drops its saves that the node does not store
          nocheck,       \* the leaving node does not check the assignment
          checkid,       \* the leaving node only checks "the kept one has a smaller id" (draft 3)
          keeplow,       \* the kept node is the lowest id with a state, not the farthest
          nstale,        \* a node's "cannot be relied on" answer may be old (it was stuck, now usable)
          noitem2,       \* R10 does not require a ready node on every seat
          nosnap,        \* no whole-state copies between nodes of a seat
          stalefree      \* stale records survive a move of the last group's progress
\* Deliberately broken variants, used as checks (each must be caught):
CONSTANTS cp_noback,     \* the start is the seen common save even if older than the announced one
          cp_fetchbad,   \* a fetching node says in its record that it cannot be used
          cp_notok,      \* saves do not carry the token
          cp_dropnewer,  \* a node drops a save when it holds a newer one, not by the announced one
          cp_anysave     \* mid-round, a node restores from a save older than the start too

VARIABLES
    nodes,  \* nodes[i]: the node's record (the Python 13-tuple), see Node
    R,      \* the round
    ct,     \* tokens the client has
    top,    \* the last group's progress (last step it finished; -1: none)
    fu,     \* kills so far
    ru,     \* restarts so far
    hu,     \* hides so far
    so,     \* restarts of the round since the last kill/restart/hide/show (capped at 2)
    sol,    \* restarts of the round since the last fault the client knows of (kill, gone, up, hide, show)
    stale,  \* the client's stale records: a set of [node, rec, early] (early: older than some kill)
    s0,     \* this round's start (-1: from the empty state)
    cc,     \* the largest common save the client announced (the floor)
    cr      \* this round's common save (nodes without a state fetch by it)

vars == <<nodes, R, ct, top, fu, ru, hu, so, sol, stale, s0, cc, cr>>

-----------------------------------------------------------------------------
(* Constants derived as in the Python. *)

Nodes == 0 .. N - 1
SEATS == G * P
Seats == 0 .. SEATS - 1
LJ == L * J
LAST == G - 1
RCAP == F + RS + 2 * HB + 3
CPM == CP # {}

ASSUME /\ G \in Nat \ {0} /\ P \in Nat \ {0} /\ N \in Nat \ {0}
       /\ L \in Nat \ {0} /\ J \in Nat \ {0} /\ K \in Nat /\ W \in Nat
       /\ F \in Nat /\ RS \in Nat /\ S \in Nat /\ HB \in Nat
       /\ CP \subseteq 0 .. L - 1

Max(a, b) == IF a >= b THEN a ELSE b
Min(a, b) == IF a <= b THEN a ELSE b
MaxOf(T) == CHOOSE m \in T : \A y \in T : y <= m
B2N(b) == IF b THEN 1 ELSE 0
Grp(seat) == seat \div P

\* a < b lexicographically (sequences of the same length)
LexLess(a, b) == \E k \in 1 .. Len(a) : (\A j \in 1 .. k - 1 : a[j] = b[j]) /\ a[k] < b[k]

-----------------------------------------------------------------------------
(* A node: the Python tuple (ST, SEAT, RDY, RD, X, INP, HV, TK, HS, STK,  *)
(* HID, WU, SV). The 0/1 fields are BOOLEAN; the bitmaps are sets:        *)
(*   hv: the sync points y of this round it computed and still holds;     *)
(*   sv: the saves X(q, c) it stores, as pairs <<q, c>>.                  *)

Node(st, seat, rdy, rd, x, inp, hv, tk, hs, stk, hid, wu, sv) ==
    [st |-> st,   \* "up", "dead" (shut down, not yet judged gone), "gone"
     seat |-> seat,
     rdy |-> rdy, \* ready (its seat's slice is loaded)
     rd |-> rd,   \* the round it is in (-1: restarted)
     x |-> x,     \* position
     inp |-> inp, \* the input of the next step is there
     hv |-> hv,
     tk |-> tk,   \* tokens it made (last group)
     hs |-> hs,   \* has a state of this round it can compute from
     stk |-> stk, \* stuck: judged it cannot go on (said so in its record)
     hid |-> hid, \* the client does not see it
     wu |-> wu,   \* was stuck (nstale)
     sv |-> sv]

GoneNode(sv) == Node("gone", 0, FALSE, -1, 0, FALSE, {}, 0, FALSE, FALSE, FALSE, FALSE, sv)

Stores(i, q) == q = i % SEATS \/ q = (i + 1) % SEATS
Holds(n, q, c) == <<q, c>> \in n.sv

\* the step whose save a node without a state fetches: max of the start and the round's common save
FTarget(s0_, cr_) == IF cp_fetchstart THEN s0_ ELSE Max(s0_, cr_)

\* the save after step c is below the kept line (item 132): the values of step c + 1 are dropped
Behind(c, top_) == ~cp_noline /\ c < top_ - K

\* Python canon(n, R, top, s0, ru, cr): the canonical form of a node under the new globals.
Canon(n, R2, top2, s02, ru2, cr2) ==
    IF n.st = "gone"
    THEN GoneNode(IF ru2 >= RS THEN {} ELSE n.sv)   \* never restarts again: nobody can get its saves
    ELSE LET live == n.rdy /\ n.rd >= R2            \* not (not rdy or r < R)
             full == live /\ n.hs
             x1 == IF full THEN n.x ELSE 0
             lo == (top2 - K + 1) * J
         IN [n EXCEPT
               !.tk = IF Grp(n.seat) # LAST THEN 0 ELSE n.tk,
               !.x = x1,
               !.inp = full /\ n.inp /\ x1 % J = 0 /\ x1 < LJ,
               !.hv = IF ~full THEN {} ELSE IF lo > 0 THEN {y \in n.hv : y >= lo} ELSE n.hv,
               !.hs = full,
               \* fetching a save: the "stuck" of a failed fetch is kept
               !.stk = live /\ n.stk /\ (n.hs \/ (CPM /\ FTarget(s02, cr2) >= 0)),
               !.wu = live /\ nstale /\ (n.wu \/ n.stk),
               !.hid = IF n.st = "dead" THEN FALSE ELSE n.hid]

-----------------------------------------------------------------------------
(* Initial state *)

Init ==
    /\ nodes = [i \in Nodes |->
                  Canon(Node("up", i % SEATS, TRUE, 0, 0, FALSE, {}, 0, TRUE, FALSE, FALSE, FALSE, {}),
                        0, -1, -1, 0, -1)]
    /\ R = 0 /\ ct = 0 /\ top = -1 /\ fu = 0 /\ ru = 0 /\ hu = 0 /\ so = 0 /\ sol = 0
    /\ stale = {} /\ s0 = -1 /\ cc = -1 /\ cr = -1

-----------------------------------------------------------------------------
(* Emitting a successor (Python emit and mkstate).                        *)
(* g: the new globals, a record with the variables' names.                *)

Glob == [R |-> R, ct |-> ct, top |-> top, fu |-> fu, ru |-> ru, hu |-> hu, so |-> so,
         sol |-> sol, stale |-> stale, s0 |-> s0, cc |-> cc, cr |-> cr]

\* The client's stale records go when the last group's progress moves.
StaleAfter(g) == IF g.top # top /\ ~stalefree THEN {} ELSE g.stale

\* nl: the new raw nodes; every node is canonicalized under the new globals
Emit(nl, g) ==
    /\ nodes' = [j \in Nodes |-> Canon(nl[j], g.R, g.top, g.s0, g.ru, g.cr)]
    /\ R' = g.R /\ ct' = g.ct /\ top' = g.top /\ fu' = g.fu /\ ru' = g.ru /\ hu' = g.hu
    /\ so' = g.so /\ sol' = g.sol /\ s0' = g.s0 /\ cc' = g.cc /\ cr' = g.cr
    /\ stale' = StaleAfter(g)

StaleIdx == {e.node : e \in stale}

\* emit(..., may_stale=True): node i's event; besides the plain successor, one where the
\* client still has node i's previous record (the '~' side-copy)
EmitMay(i, nl, g) ==
    LET stl == StaleAfter(g)
        side == /\ S > 0 /\ Cardinality(stl) < S /\ i \notin StaleIdx
                /\ (g.top = top \/ stalefree)
                /\ Canon(nl[i], g.R, g.top, g.s0, g.ru, g.cr) # nodes[i]
    IN \/ Emit(nl, g)
       \/ /\ side
          /\ Emit(nl, [g EXCEPT !.stale = stl \cup {[node |-> i, rec |-> nodes[i], early |-> FALSE]}])

\* node i's event alone
EmitNode(i, new, g) == Emit([nodes EXCEPT ![i] = new], g)
EmitNodeMay(i, new, g) == EmitMay(i, [nodes EXCEPT ![i] = new], g)

DropStale(i) == {e \in stale : e.node # i}

-----------------------------------------------------------------------------
(* Checkpoint helpers *)

\* mid-round without a state: the latest own save of the seat, not before the start, not after the
\* last group's progress (or the step to fetch), not below the kept line (-1: none)
OwnRestore(n) ==
    LET hi == Max(Max(s0, top), FTarget(s0, cr))
        C == {c \in CP : /\ Holds(n, n.seat, c)
                         /\ cp_anysave \/ (s0 <= c /\ c <= hi)
                         /\ ~Behind(c, top)}
    IN IF C = {} THEN -1 ELSE MaxOf(C)

\* can X(q, .) be pulled from node j (record m)?
Askable(j, m, q) == ~cp_askable \/ m.seat = q \/ Stores(j, q)

Fetchable(q, c, alsoDead) ==
    \E j \in Nodes : /\ nodes[j].st = "up" \/ (alsoDead /\ nodes[j].st = "dead")
                     /\ Holds(nodes[j], q, c)
                     /\ Askable(j, nodes[j], q)

\* group 0 starting from X(q, c): did the input of step c + 1 (the token) come with the save?
G0Inp(seat, c) == seat < P /\ ~cp_notok /\ c + 1 <= top + W

\* node n starts from X(seat, c), with the save's token
RestoreNode(n, c) ==
    Node("up", n.seat, TRUE, R, (c + 1) * J, G0Inp(n.seat, c), {},
         IF Grp(n.seat) = LAST /\ ~cp_notok THEN Max(n.tk, c + 1) ELSE n.tk,
         TRUE, FALSE, n.hid, n.wu, n.sv \cup {<<n.seat, c>>})

\* a last-group node starting from X(q, c): its record says step c is done
RTop2(n, c) == IF Grp(n.seat) = LAST THEN Max(top, c) ELSE top

-----------------------------------------------------------------------------
(* Computing *)

\* the nodes that can compute now
Act == {i \in Nodes : nodes[i].st = "up" /\ nodes[i].rdy /\ nodes[i].rd = R /\ nodes[i].hs}

TokMax ==
    LET T == {nodes[i].tk : i \in {i \in Nodes : nodes[i].st = "up" /\ Grp(nodes[i].seat) = LAST}}
    IN MaxOf(T \cup {0})

\* can_input: is the input of the next step there for node i (in Act)?
CanInput(i) ==
    LET n == nodes[i]
        s == n.x \div J
    IN IF n.seat < P
       THEN s = 0 \/ (s <= top + W /\ (ct >= s \/ TokMax >= s))
       ELSE \E b \in Act : nodes[b].seat = n.seat - P /\ (s * J + J - 1) \in nodes[b].hv

\* can_sync: can node i (in Act) have the sum of its sync point x?
CanSync(i) ==
    LET x == nodes[i].x
        Same == {b \in Act : Grp(nodes[b].seat) = Grp(nodes[i].seat)}
    IN \/ \E b \in Same : x \in nodes[b].hv
       \/ {nodes[b].seat % P : b \in {b \in Same : nodes[b].x = x /\ (x % J # 0 \/ nodes[b].inp)}}
            = 0 .. P - 1

NeedsInput(i) == nodes[i].x % J = 0 /\ ~nodes[i].inp

Waiting(i) ==
    /\ i \in Act /\ nodes[i].x < LJ
    /\ IF NeedsInput(i) THEN ~CanInput(i) ELSE ~CanSync(i)

\* in: the input of the next step arrives
In(i) ==
    /\ i \in Act /\ nodes[i].x < LJ /\ NeedsInput(i) /\ CanInput(i)
    /\ EmitNodeMay(i, [nodes[i] EXCEPT !.inp = TRUE], Glob)

\* sy: a sync; at the end of a checkpoint step the node saves X(q, c) and pushes it to any
\* subset of the up nodes on other seats that store the seat
Sync(i) ==
    LET n == nodes[i]
        x2 == n.x + 1
        s == x2 \div J - 1
        ends == x2 % J = 0
        last == Grp(n.seat) = LAST
        tk2 == IF ends /\ last /\ s + 1 > n.tk THEN s + 1 ELSE n.tk
        top2 == IF ends /\ last /\ s > top THEN s ELSE top
        save == CPM /\ ends /\ s \in CP /\ s >= cc
        b == <<n.seat, s>>
        Tgt == IF ~save THEN {}
               ELSE {j \in Nodes \ {i} : /\ nodes[j].st = "up" /\ nodes[j].seat # n.seat
                                         /\ Stores(j, n.seat) /\ ~(b \in nodes[j].sv)}
        new == Node("up", n.seat, TRUE, R, x2, FALSE, n.hv \cup {n.x}, tk2, n.hs, FALSE, n.hid, n.wu,
                    IF save THEN n.sv \cup {b} ELSE n.sv)
    IN /\ i \in Act /\ n.x < LJ /\ ~NeedsInput(i) /\ CanSync(i)
       /\ \E T \in SUBSET Tgt :
            EmitMay(i, [j \in Nodes |-> IF j = i THEN new
                                       ELSE IF j \in T THEN [nodes[j] EXCEPT !.sv = @ \cup {b}]
                                       ELSE nodes[j]],
                    [Glob EXCEPT !.top = top2])

-----------------------------------------------------------------------------
(* A node's other events *)

\* rd: the node hears of the new round: from its own X(q, start), else the empty state or
\* (checkpoints, start >= 0) "fetching"
Round(i) ==
    LET n == nodes[i] IN
    /\ n.st = "up" /\ n.rd < R
    /\ IF CPM /\ s0 >= 0 /\ n.rdy /\ Holds(n, n.seat, s0) /\ ~Behind(s0, top)
       THEN EmitNodeMay(i, [RestoreNode(n, s0) EXCEPT !.wu = FALSE, !.sv = n.sv],
                        [Glob EXCEPT !.top = RTop2(n, s0)])
       ELSE EmitNodeMay(i, Node("up", n.seat, n.rdy, R, 0, FALSE, {}, n.tk, n.rdy /\ s0 < 0, FALSE,
                                n.hid, FALSE, n.sv), Glob)

\* ld: the node finishes loading its seat's slice
Load(i) ==
    LET n == nodes[i] IN
    /\ n.st = "up" /\ ~n.rdy
    /\ EmitNodeMay(i, Node("up", n.seat, TRUE, n.rd, 0, FALSE, {}, n.tk, n.hs, FALSE, n.hid, FALSE, n.sv),
                   Glob)

\* a ready node of this round without a state (checkpoints)
NoState(n) == CPM /\ n.st = "up" /\ n.rdy /\ n.rd = R /\ ~n.hs

\* rv: it starts from its own save
Restore(i) ==
    LET n == nodes[i]
        c == OwnRestore(n)
    IN /\ NoState(n) /\ c >= 0
       /\ EmitNodeMay(i, RestoreNode(n, c), [Glob EXCEPT !.top = RTop2(n, c)])

FetchSrc(i) ==
    LET f == FTarget(s0, cr)
        q == nodes[i].seat
    IN IF Behind(f, top) THEN {}
       ELSE {u \in Nodes \ {i} : nodes[u].st = "up" /\ Holds(nodes[u], q, f) /\ Askable(u, nodes[u], q)}

FetchGuard(i) ==
    /\ NoState(nodes[i]) /\ OwnRestore(nodes[i]) = -1
    /\ FTarget(s0, cr) >= 0 /\ ~nodes[i].stk

\* fe: it fetches X(q, f) from an up node that stores it (one successor whichever node gives it)
Fetch(i) ==
    LET f == FTarget(s0, cr) IN
    /\ FetchGuard(i) /\ FetchSrc(i) # {}
    /\ EmitNodeMay(i, RestoreNode(nodes[i], f), [Glob EXCEPT !.top = RTop2(nodes[i], f)])

\* sf: nothing to fetch (below the kept line, or no up or dead node stores it): stuck
StuckFetch(i) ==
    LET f == FTarget(s0, cr) IN
    /\ FetchGuard(i) /\ FetchSrc(i) = {}
    /\ Behind(f, top) \/ ~Fetchable(nodes[i].seat, f, TRUE)
    /\ EmitNodeMay(i, [nodes[i] EXCEPT !.stk = TRUE], Glob)

\* dr: the node drops the saves older than the announced common save
\* (cp_dropnewer, broken: the saves for which it holds a newer one)
DropSaves(i) ==
    LET n == nodes[i]
        drop == {qc \in n.sv : IF cp_dropnewer THEN \E c2 \in CP : c2 > qc[2] /\ Holds(n, qc[1], c2)
                               ELSE qc[2] < cc}
    IN /\ CPM /\ n.st = "up" /\ drop # {}
       /\ EmitNodeMay(i, [n EXCEPT !.sv = @ \ drop], Glob)

\* sn: node i takes the whole state of node u of its seat (with the token, checkpoints, group 0)
Snapshot(i, u) ==
    LET n == nodes[i]
        m == nodes[u]
    IN /\ ~nosnap /\ u # i
       /\ n.st = "up" /\ n.rdy /\ n.rd = R
       /\ m.st = "up" /\ m.seat = n.seat /\ m.rdy /\ m.rd = R
       /\ m.hs /\ ~m.stk /\ (~n.hs \/ m.x \div J > n.x \div J)
       /\ EmitNodeMay(i, Node("up", n.seat, TRUE, R, m.x, IF CPM /\ n.seat < P THEN m.inp ELSE FALSE,
                              n.hv, Max(n.tk, m.tk), TRUE, FALSE, n.hid, n.wu, n.sv), Glob)

\* the position node m will compute from (-1: none). Python dead_end's default pos ...
PosPlain(m) == IF m.rdy /\ m.hs /\ ~m.stk THEN m.x ELSE -1

\* ... and rpos (checkpoints: a fetching node, or one that can start from its own save, counts too)
PosCP(m) ==
    IF ~m.rdy THEN -1
    ELSE IF m.hs THEN (IF m.stk THEN -1 ELSE m.x)
    ELSE IF ~CPM \/ m.stk \/ m.rd # R THEN -1
    ELSE LET c == OwnRestore(m)
             f == FTarget(s0, cr)
             c2 == IF c = -1 /\ f >= 0 /\ ~Behind(f, top) /\ Fetchable(m.seat, f, TRUE) THEN f ELSE c
         IN IF c2 = -1 THEN -1 ELSE (c2 + 1) * J

\* dead_end (7.1): has the value node i waits for come to an end? old: a node that was stuck
\* answers its old "cannot be relied on"; useCP: positions by PosCP, else PosPlain.
DeadEnd(i, old, useCP) ==
    LET w == nodes[i]
        g == Grp(w.seat)
        x == w.x
        s == x \div J
        Pos(m) == IF useCP THEN PosCP(m) ELSE PosPlain(m)
        Counts(m) == Pos(m) # -1 /\ ~(old /\ m.wu)
    IN IF x % J = 0 /\ ~w.inp
       THEN \* waiting for the input from the seat in the group before
            /\ g # 0
            /\ LET M == {m \in Nodes : nodes[m].st # "gone" /\ nodes[m].seat = w.seat - P}
                   Q == {m \in M : Counts(nodes[m])}
               IN /\ \A m \in M : nodes[m].st = "up" /\ nodes[m].rd = R
                  /\ Q # {}
                  /\ \A m \in Q : Pos(nodes[m]) >= (s + 1) * J
       ELSE \* waiting for a sum: every node of the group is up and in this round, and on some
            \* other seat of the group every node that will compute is past x
            /\ \A b \in Nodes \ {i} : (nodes[b].st # "gone" /\ Grp(nodes[b].seat) = g)
                                         => (nodes[b].st = "up" /\ nodes[b].rd = R)
            /\ \E p2 \in (g * P .. g * P + P - 1) \ {w.seat} :
                 LET Q == {m \in Nodes : nodes[m].st # "gone" /\ nodes[m].seat = p2 /\ Counts(nodes[m])}
                 IN Q # {} /\ \A m \in Q : Pos(nodes[m]) > x

\* st: rule A, the waiting node judges it cannot go on
Stuck(i) ==
    /\ Waiting(i) /\ ~nodes[i].stk
    /\ DeadEnd(i, FALSE, CPM) \/ (nstale /\ DeadEnd(i, TRUE, FALSE))
    /\ EmitNodeMay(i, [nodes[i] EXCEPT !.stk = TRUE], Glob)

\* kill: shutdown; the stale records left are now older than a kill
Kill(i) ==
    /\ nodes[i].st = "up" /\ fu < F
    /\ EmitNode(i, [nodes[i] EXCEPT !.st = "dead"],
                [Glob EXCEPT !.fu = fu + 1, !.so = 0, !.sol = 0,
                             !.stale = {[e EXCEPT !.early = TRUE] : e \in DropStale(i)}])

\* show / hide: the client sees again / stops seeing an up node
Show(i) ==
    /\ HB > 0 /\ nodes[i].st = "up" /\ nodes[i].hid
    /\ EmitNode(i, [nodes[i] EXCEPT !.hid = FALSE], [Glob EXCEPT !.so = 0, !.sol = 0])

Hide(i) ==
    /\ HB > 0 /\ nodes[i].st = "up" /\ ~nodes[i].hid /\ hu < HB
    /\ EmitNode(i, [nodes[i] EXCEPT !.hid = TRUE],
                [Glob EXCEPT !.hu = hu + 1, !.so = 0, !.sol = 0, !.stale = DropStale(i)])

\* gone: the client judges a dead node gone; the stale records older than a kill go
Gone(i) ==
    /\ nodes[i].st = "dead"
    /\ EmitNode(i, GoneNode(nodes[i].sv),
                [Glob EXCEPT !.sol = 0, !.stale = {e \in stale : ~e.early}])

\* up: restart of a dead or gone node; its saves are in its storage
Up(i) ==
    /\ nodes[i].st # "up" /\ ru < RS
    /\ EmitNode(i, Node("up", i % SEATS, FALSE, -1, 0, FALSE, {}, 0, FALSE, FALSE, FALSE, FALSE,
                        nodes[i].sv),
                [Glob EXCEPT !.ru = ru + 1, !.so = 0, !.sol = 0])

-----------------------------------------------------------------------------
(* The client *)

\* view_of: the client's view, node -> record; not the gone or hidden ones; a stale record
\* replaces the node's own
Visible == {i \in Nodes : nodes[i].st # "gone" /\ ~nodes[i].hid}
ViewRec(i) == IF i \in StaleIdx THEN (CHOOSE e \in stale : e.node = i).rec ELSE nodes[i]

\* common: the largest c such that every seat has a seen node storing X(q, c) (-1: none)
Common ==
    LET Ok(c) == \A q \in Seats : \E i \in Visible :
                    /\ Holds(ViewRec(i), q, c)
                    /\ ~cp_leave \/ ViewRec(i).seat = q \/ Stores(i, q)
        C == {c \in CP : Ok(c)}
    IN IF C = {} THEN -1 ELSE MaxOf(C)

\* ask: the client asks again and gets the node's current record
Ask(e) ==
    /\ e \in stale
    /\ Emit(nodes, [Glob EXCEPT !.stale = DropStale(e.node)])

TokNow == \E i \in Nodes : /\ nodes[i].st = "up" /\ ~nodes[i].hid
                           /\ Grp(nodes[i].seat) = LAST /\ nodes[i].tk > ct

\* tok: the client gets the next token
Tok ==
    /\ ct < L /\ TokNow
    /\ Emit(nodes, [Glob EXCEPT !.ct = ct + 1])

\* ann: the client announces a newer common save of this round, not before the floor
Announce ==
    LET c == Common IN
    /\ CPM /\ c > cr /\ (c >= cc \/ cp_nofloor)
    /\ Emit(nodes, [Glob EXCEPT !.cc = IF cp_nofloor THEN c ELSE Max(cc, c), !.cr = c])

On(p) == {i \in Visible : ViewRec(i).seat = p}

HasState(n) == n.rdy /\ (n.rd < R \/ (n.hs /\ ~n.stk))

\* keeper: the node the client keeps on seat q: the farthest with a state (keeplow: the lowest
\* id with a state); ties by the lower id
KeeperKey(i) ==
    LET n == ViewRec(i)
        h == HasState(n)
    IN IF keeplow THEN <<B2N(h), -i>>
       ELSE IF h THEN <<1, n.rd, n.x \div J, -i>> ELSE <<0, 0, 0, -i>>

\* On(q) is never empty here: a visible node's stale record has its seat (fill, kill and hide
\* drop a node's stale record), so the Python's keeper() never returns None on this path.
Keeper(q) == CHOOSE k \in On(q) : \A i \in On(q) \ {k} : LexLess(KeeperKey(i), KeeperKey(k))

\* the guard of fill m>p: seat p has no seen node; m (up, seen) is not its seat's keeper and,
\* if it has a state, the keeper's record shows one farther (the leaving node checks, R9)
FillGuard(m, p) ==
    LET n == nodes[m]
        k == Keeper(n.seat)
        kr == ViewRec(k)
    IN /\ On(p) = {}
       /\ n.st = "up" /\ ~n.hid
       /\ k # m
       /\ \/ nocheck \/ ~HasState(n)
          \/ /\ HasState(kr)
             /\ IF checkid THEN k < m
                ELSE LexLess(<<n.rd, n.x \div J, -m>>, <<kr.rd, kr.x \div J, -k>>)

\* fill: R9, the client assigns node m to the empty seat p
Fill(m, p) ==
    LET n == nodes[m]
        q == n.seat
        sv2 == IF cp_leave /\ ~Stores(m, q) THEN {qc \in n.sv : qc[1] # q} ELSE n.sv
    IN /\ FillGuard(m, p)
       /\ EmitNode(m, Node("up", p, FALSE, n.rd, 0, FALSE, {}, 0, FALSE, FALSE, FALSE, FALSE, sv2),
                   [Glob EXCEPT !.stale = DropStale(m)])

\* R10: still short of tokens, none came, every seat has a ready node (noitem2: not needed), and
\* on some seat every seen node is up, in this round and has no usable state
SeatLost(p) ==
    \A i \in On(p) :
        LET rec == ViewRec(i) IN
        /\ nodes[i].st = "up"
        /\ rec.rd = R
        /\ ~(/\ rec.rdy /\ ~rec.stk
             /\ \/ rec.hs
                \/ /\ CPM /\ ~cp_fetchbad    \* fetching, or able to start from its own save
                   /\ \/ FTarget(s0, cr) >= 0 /\ ~Behind(FTarget(s0, cr), top)
                      \/ OwnRestore(rec) # -1)

Go ==
    /\ ct < L /\ ~TokNow
    /\ noitem2 \/ \A p \in Seats : \E i \in On(p) : ViewRec(i).rdy
    /\ \E p \in Seats : SeatLost(p)

\* The Python does not add a restart that would be the second since the last fault (Z3) or
\* that would exceed RCAP rounds; it counts it. Here Start is disabled then, and these two
\* predicates say such a restart was possible (invariants NoZ3, NoRcap).
Z3Enabled == Go /\ sol + 1 >= 2
RcapEnabled == Go /\ sol + 1 < 2 /\ R + 1 > RCAP

\* start: R10, a new round from the seen common save (-1 if older than the announced floor)
Start ==
    LET c == IF CPM THEN Common ELSE -1
        s1 == IF c < cc /\ ~cp_noback THEN -1 ELSE c
    IN /\ Go /\ ~Z3Enabled /\ ~RcapEnabled
       /\ Emit(nodes, [Glob EXCEPT !.R = R + 1, !.top = s1, !.so = Min(so + 1, 2), !.sol = sol + 1,
                                   !.stale = {}, !.s0 = s1,
                                   !.cc = IF cp_nofloor THEN s1 ELSE cc,
                                   !.cr = IF cp_keepcc THEN cc ELSE s1])

-----------------------------------------------------------------------------

Next ==
    \/ \E i \in Nodes :
          \/ In(i) \/ Sync(i)
          \/ Round(i) \/ Load(i) \/ Restore(i) \/ Fetch(i) \/ StuckFetch(i) \/ DropSaves(i)
          \/ \E u \in Nodes : Snapshot(i, u)
          \/ Stuck(i) \/ Kill(i) \/ Show(i) \/ Hide(i) \/ Gone(i) \/ Up(i)
    \/ \E e \in stale : Ask(e)
    \/ Tok
    \/ Announce
    \/ \E m \in Nodes, p \in Seats : Fill(m, p)
    \/ Start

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
MovesFarthestKind(m) ==
    LET n == nodes[m]
        O == {u \in Nodes \ {m} : /\ nodes[u].st = "up" /\ nodes[u].seat = n.seat
                                  /\ nodes[u].rdy /\ nodes[u].rd = R /\ nodes[u].hs}
        Same == {u \in O : nodes[u].x \div J >= n.x \div J}
    IN IF ~(n.rdy /\ n.rd = R /\ n.hs /\ ~n.stk) THEN "none"
       ELSE IF Same = {} THEN (IF nodes[Keeper(n.seat)].st = "up" THEN "S2" ELSE "S2w")
       ELSE IF \A u \in Same : ~(n.hv \subseteq nodes[u].hv) THEN "S2h"
       ELSE "none"

FillMoves(kind) == \E m \in Nodes, p \in Seats : FillGuard(m, p) /\ MovesFarthestKind(m) = kind
NoS2 == ~FillMoves("S2")
\* S2w and S2h are budget counts in the Python (non-zero in the correct rules), not checked:
NoS2w == ~FillMoves("S2w")
NoS2h == ~FillMoves("S2h")

\* CYCLE: the rank strictly increases on every transition (no event repeats a state)

\* a node's part of the sums in the rank: <<hi, lo, nh, live, sr, nr, sx, sh, ss, stk>>
\* (hi / lo: its saves not older / older than the announced common save cc_; the rest only for
\* nodes that are not gone)
RankPart(n, cc_) ==
    LET hi == Cardinality({qc \in n.sv : qc[2] >= cc_})
        lo == Cardinality(n.sv) - hi
    IN IF n.st = "gone" THEN <<hi, lo, 0, 0, 0, 0, 0, 0, 0, 0>>
       ELSE <<hi, lo, B2N(n.hid), 1, n.rd, B2N(n.rdy), 2 * n.x + B2N(n.inp), B2N(n.hs), B2N(n.stk), n.tk>>

RECURSIVE RankSum(_, _, _)
RankSum(nd, cc_, k) ==
    IF k >= N THEN <<0, 0, 0, 0, 0, 0, 0, 0, 0, 0>>
    ELSE LET a == RankPart(nd[k], cc_)
             b == RankSum(nd, cc_, k + 1)
         IN [j \in 1 .. 10 |-> a[j] + b[j]]

\* the Python rank() of a state given by its variables: (faults, -hidden, gone, seats seen, R,
\* sum rd, sum rdy, sum 2x+inp, sum hs, sum stk, sum tk, ct, top, cc, cr, saves not older than cc,
\* -older saves, -stale records)
RankOf(nd, R_, ct_, top_, fu_, ru_, hu_, stale_, cc_, cr_) ==
    LET v == RankSum(nd, cc_, 0)
        seen == Cardinality({nd[i].seat : i \in {i \in Nodes : nd[i].st # "gone" /\ ~nd[i].hid}})
    IN <<fu_ + ru_ + hu_, -v[3], N - v[4], seen, R_, v[5], v[6], v[7], v[8], v[9], v[10], ct_, top_,
         cc_, cr_, v[1], -v[2], -Cardinality(stale_)>>

Rank == RankOf(nodes, R, ct, top, fu, ru, hu, stale, cc, cr)

RankUp == LexLess(Rank, RankOf(nodes', R', ct', top', fu', ru', hu', stale', cc', cr'))
NoCycle == [][RankUp]_vars

=============================================================================
