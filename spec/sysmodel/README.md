# spec/sysmodel/

`SysModel.tla` is the system model of the protocol, rule A with checkpoints, translated from the
exhaustive checker `runs/tla-ref/sysmodel_exhaust.py` (the reference). The translation is checked
by counting: on every configuration below, TLC's "distinct states found" equals the Python's
`states=`.

**Which rules.** The reference is the 906-line checker: its 12-11 version (893 lines) plus item
132's kept line. It is not the current protocol. On 12-13, items 63 and 64 changed the model in
a copy (`runs/tmp/c2/sysmodel_exhaust_b6.py`, 1377 lines), and the code implements those changes.
Item 63 added `nbr`, `b3`, `hstage` and `need`. Item 64 added `c1`, `c2`, `far`, `c3`, `c4`, `c6`,
`c7`, `c8min`, `uw`, `r10` and the quiet nodes. The copy never replaced the reference, so this
translation lacks those rules. They are to be added once the checker is made current (item 42).

## What it models

A tiny abstract world with no time and no messages, only the order of events (see the Python's
docstring and `the design notes` sections 1–4 and 3.1): `G` groups of `P` seats, `N` nodes, one
conversation of `L` steps with `J` syncs per step. A value that is asked for and held is taken at
once; a value of step `s` is dropped by every node at once when the last group's progress reaches
`s + K`; group 0 may take step `s`'s input only when `s <= top + W`. Faults: at most `F`
shutdowns (`Kill`, then `Gone` when the client judges the node gone), `RS` restarts (`Up`), `HB`
times the client does not see a node that is up (`Hide`/`Show`), and the client may hold up to `S`
stale records of nodes. Checkpoints at the steps in `CP`: a node saves `X(q, c)` at the end of
step `c` and pushes it to any subset of the other seat's storers (node `i` stores seats `i mod G*P`
and `i+1 mod G*P`); the client announces the common save, nodes drop older saves, a restart starts
from the common save, nodes without a state restore their own save or fetch one, and saves below
the kept line (item 132) are not taken.

Each Python `emit(...)` site is one action. Like the Python, every successor is put in canonical
form: `Canon(n, R, top, s0, ru, cr)` is the Python `canon()`, and every action assigns
`nodes' = [j \in Nodes |-> Canon(...)]` through `Emit`/`EmitMay`.

## Python → TLA+

State (`st[:N]` and `st[N:]` in the Python):

| Python | TLA+ |
|---|---|
| node tuple `(ST, SEAT, RDY, RD, X, INP, HV, TK, HS, STK, HID, WU, SV)` | record `nodes[i]` with fields `st, seat, rdy, rd, x, inp, hv, tk, hs, stk, hid, wu, sv`, built by `Node(...)` in the tuple's order |
| `ST` = `UP`/`DEAD`/`GONE` | `"up"`/`"dead"`/`"gone"` |
| 0/1 fields `RDY, INP, HS, STK, HID, WU` | BOOLEAN |
| bitmap `HV` (bit `y`) | set of sync points `y` |
| bitmap `SV` (bit `q*L + c`) | set of pairs `<<q, c>>` |
| `gone_t(sv)` | `GoneNode(sv)` |
| `R, ct, top, fu, ru, hu, so, sol, s0, cc, cr` | variables of the same names |
| `stale`: sorted tuple of `(node, rec, early)` | set of records `[node, rec, early]` (a node appears at most once, so the sorted tuple and the set are the same thing) |
| `None` returned by `own_restore`, `rpos`, `pos` | `-1` (saves and positions are `>= 0`) |

Functions:

| Python | TLA+ |
|---|---|
| `canon`, `mkstate` | `Canon`, `Emit` |
| `emit(..., may_stale=True)` and its `'~'` side-copy | `EmitMay` (the second disjunct is the side-copy) |
| `ftarget`, `behind`, `own_restore`, `askable`, `fetchable`, `common`, `g0_inp`, `stores`, `holds` | `FTarget`, `Behind`, `OwnRestore`, `Askable`, `Fetchable`, `Common`, `G0Inp`, `Stores`, `Holds` |
| `restore`, `rtop2`, `rpos`, `drop_stale` | `RestoreNode`, `RTop2`, `PosCP`, `DropStale` |
| `dead_end(i, nodes, R, old, pos)` | `DeadEnd(i, old, useCP)` (`useCP`: `pos = rpos`; otherwise the default `pos`, `PosPlain`) |
| `can_input`, `can_sync`, `act`, `tokmax`, `waiting` | `CanInput`, `CanSync`, `Act`, `TokMax`, `Waiting` |
| `view_of`, `on[p]`, `has_state`, `keeper` | `Visible`/`ViewRec`, `On(p)`, `HasState`, `Keeper` |
| `rank` | `Rank` (`RankOf` of the variables) |

Events (Python labels → actions):

| label | action | label | action |
|---|---|---|---|
| `in` | `In(i)` | `st` | `Stuck(i)` |
| `sy`, `sy>j,k` (pushes) | `Sync(i)` (any subset of the push targets) | `kill` | `Kill(i)` |
| `rd` | `Round(i)` | `hide`, `show` | `Hide(i)`, `Show(i)` |
| `ld` | `Load(i)` | `gone` | `Gone(i)` |
| `rv` | `Restore(i)` | `up` | `Up(i)` |
| `fe<u` | `Fetch(i)` (one successor whoever gives the save) | `ask` | `Ask(e)` |
| `sf` | `StuckFetch(i)` | `tok` | `Tok` |
| `dr` | `DropSaves(i)` | `ann` | `Announce` |
| `sn<u` | `Snapshot(i, u)` | `fill m>p` | `Fill(m, p)` |
| | | `start`, `start@s` | `Start` |

Checks (the Python's columns that must be zero):

| Python | TLA+ |
|---|---|
| `Z3` (a restart that is the second since the last fault: pruned) | `Start` disabled; invariant `NoZ3 == ~Z3Enabled` |
| `RCAP` (a restart past `RCAP` rounds: pruned) | `Start` disabled; invariant `NoRcap == ~RcapEnabled` |
| `Z2` (no successors, not finished, not infeasible) | invariant `NoZ2` (`ENABLED Next` or finished or infeasible or a pruned restart) |
| `N1` (finished, a node stays behind on its seat) | invariant `NoN1` |
| `CYCLE` (rank not increasing on a transition) | action property `NoCycle == [][RankUp]_vars` |
| `S2` (an assignment moves the farthest state) | invariant `NoS2` |
| `S2w`, `S2h` | `NoS2w`, `NoS2h`, defined but not checked: they are budget counts, non-zero for the correct rules |

## Parameters and flags

`CONSTANTS G, P, N, L, J, K, W, F, RS, S, HB, CP` are the Python's `--G ... --HB` and `--CP`
(`CP` a set; `{}` is the Python without `--CP`). The Python's defaults are
`G=2 P=2 N=5 L=3 J=1 K=1 W=1 F=1 RS=0 S=0 HB=0`.

The flags are BOOLEAN constants with the Python's names. Alternatives of the current rules:
`cp_noline, cp_fetchstart, cp_keepcc, cp_nofloor, cp_askable, cp_leave, nocheck, checkid, keeplow,
nstale, noitem2, nosnap, stalefree`. Deliberately broken variants (each must be caught):
`cp_noback, cp_fetchbad, cp_notok, cp_dropnewer, cp_anysave`.

Left out:

- Rule B and every `RULE_B` branch.
- The flags `bystep`, `nohold`, `noroundwait`, `trimown`, `lorec` (all false here). `nohold` and
  `lorec` only matter to rule B, but three of them also touch rule A in the Python: `bystep` in
  `dead_end`, `noroundwait` in the restart rule, `trimown` in `canon` (and in `closure`).
- `norank` (it only switches the Python's CYCLE check off; here leave `NoCycle` out of the cfg).
- The budget counters `U, U1, U2, Um, DS, TB, Z3s` and the `UREM` histogram, with `oracle()`,
  `closure()` and `arrays()` that only serve them: no transition depends on them.
- `--max`, `--trace`, `--tag`.

## Translation decisions that are not literal

- Bitmaps are sets (`hv`: sync points, `sv`: pairs `<<q, c>>`), 0/1 fields are BOOLEAN, `None` is
  `-1`; the stale tuple (always sorted by node, one entry per node) is a set of records. All are
  one-to-one with the Python's values, so distinct states correspond.
- `fe<u` is emitted once per source `u` in the Python, with the same successor; here `Fetch(i)`
  is one action enabled when some source exists. Same states; the Python's `trans=` counts the
  duplicates, TLC's "states generated" counts differently, so transitions are not compared.
- A Z3/RCAP restart is pruned (not added, but counted) in the Python: here `Start` is disabled in
  exactly those states, and `Z3Enabled`/`RcapEnabled` say it was possible; the invariants
  `NoZ3`/`NoRcap` report it. Z2 and N1 treat a state with a pruned restart as not terminal, as the
  Python's `if not succ and not pruned` does.
- The Python's checks are counts; here they are invariants and a property, so TLC stops at the
  first one. S2 is checked as a state invariant (the guard of a `Fill` plus the Python's
  "moves the farthest" test), since the test depends only on the state and the moved node.
- CYCLE is `[][RankUp]_vars`. A stuttering step is allowed by `[A]_vars`, while the Python would
  count a successor equal to its state as a CYCLE; no action here can produce its own state (each
  changes some field: a flag set from false, a position, a seat, a round, a count), so nothing is
  lost. `RankUp` passes the primed variables to `RankOf` rather than priming `Rank` (faster in TLC).
- `Keeper(q)` is a `CHOOSE` over `On(q)`. The Python's `keeper()` can return `None`, which would
  crash at `view[k]`; it cannot happen (a visible node's stale record always has its current seat,
  because `fill`, `kill` and `hide` drop the node's stale record and `up` happens only to nodes with
  none), and TLC would report an error at the `CHOOSE` if it did.

## Remarks on the Python (reported, not changed)

- `dead_end(..., old=True)` (the `nstale` branch) uses the default `pos`, not `rpos`, even with
  checkpoints, so a fetching node does not count there; translated as is (`DeadEnd(i, TRUE, FALSE)`).
- `sbit(q, c) = 1 << (q*L + c)` assumes every checkpoint step is `< L`; the spec `ASSUME`s it.
- The `--flags` help text says `bystep`, `noroundwait`, `trimown` belong with rule B, but they
  change rule A too (see "Left out").

## Running

TLC runs inside the `oldnet` container at low priority on four pinned cores. One `.cfg` per
configuration (the first line says the Python command it matches):

```
docker exec -w $PWD oldnet ./run.sh p1-n3f1-cp01
```

`run.sh` passes `-deadlock`: legitimate end states (finished, infeasible) have no successors, and
Z2 is the invariant `NoZ2`. It also passes `-noGenerateSpecTE`: a counterexample is printed in
TLC's output, no trace module is written. The Python side, for comparison:

```
docker exec -w $PWD/runs/tla-ref oldnet nice -n 19 taskset -c 22,23,54,55 \
  python3 sysmodel_exhaust.py --rule A --P 1 --N 3 --F 1 --CP 0,1
```

## Results

Run 2026-12-16. Python: `states=` of `sysmodel_exhaust.py --rule A <args>`; TLC: "distinct
states found" with all the checks in the cfg (`NoZ2 NoN1 NoZ3 NoRcap NoS2`, `NoCycle`), 4 workers on
four logical cores (two physical) that were partly shared with the Python runs, so the TLC times are
upper bounds. The Python is single-threaded and does fewer checks per state.

| cfg | Python args (all with `--rule A`) | Python states | Python time | TLC distinct states | equal | TLC time |
|---|---|---:|---:|---:|---|---:|
| `p1-n3f1-cp01` | `--P 1 --N 3 --F 1 --CP 0,1` | 1161081 | 36 s | 1161081 | yes | 3 min 46 s |
| `A-n5f1-cp1` | `--N 5 --F 1 --CP 1` | 1007500 | 44 s | 1007500 | yes | 5 min 51 s |
| `A-n5f1-cp0` | `--N 5 --F 1 --CP 0` | 3401677 | 210 s | 3401677 | yes | 15 min 29 s |
| `A-n5f1s1-cp1` | `--N 5 --F 1 --S 1 --CP 1` | 8155411 | 848 s | 8155411 | yes | 34 min 13 s |
| `p1-n3f1s1-cp01` | `--P 1 --N 3 --F 1 --S 1 --CP 0,1` | 9749964 | 848 s | 9749964 | yes | 24 min 12 s |
| `p1-n4f2-cp1` | `--P 1 --N 4 --F 2 --CP 1` | 4001129 | 239 s | 4001129 | yes | 10 min 00 s |
| `A-n5f1j2-cp0` | `--N 5 --F 1 --J 2 --L 2 --CP 0` | 1569926 | 113 s | 1569926 | yes | 5 min 21 s |
| `A-n5f1h1-cp1` | `--N 5 --F 1 --HB 1 --CP 1` | not run (cut at 30M states on 12-10) | | not run | | |
| `p1-n3f1-cp01-noline` | `--P 1 --N 3 --F 1 --CP 0,1 --flags cp_noline` | 1158637 | 35 s | 1158637 | yes | 4 min 14 s |

The zero columns of every Python run above are 0 (Z2, N1, Z3, CYCLE, RCAP, S2), and TLC found no
violation. `A-n5f1h1-cp1` is beyond the 10M-state bound and was not run.

The broken variants: TLC stops at the first violation (breadth first, so a shortest trace).

| cfg | Python args (all with `--rule A`) | Python | TLC reports | depth | TLC time |
|---|---|---|---|---:|---:|
| `q4a-noback` | `--P 1 --N 3 --F 1 --S 1 --CP 0,1 --flags cp_noback` | Z3 = 3578 (9756146 states, 457 s) | invariant `NoZ3` | 19 | 9 min 42 s |
| `q4b-fetchbad` | `--N 5 --F 1 --CP 1 --flags cp_fetchbad` | Z3 = 4096 (1013888 states) | invariant `NoZ3` | 25 | 1 min 12 s |
| `q4c-notok` | `--P 1 --N 4 --F 2 --CP 1 --flags cp_notok` | Z2 = 492 (4013156 states) | invariant `NoZ2` | 17 | 1 min 37 s |
| `q4d-dropnewer` | `--P 1 --N 3 --F 1 --S 1 --CP 0,1 --flags cp_dropnewer` | CYCLE = 2430 in the first 20000 states (`--max 20000`); Z3 = 1174 on 12-10 (prediction file, 24M states) | action property `NoCycle`; without it, invariant `NoZ3` | 8; 15 | 1 s; 45 s |
| `q4e-anysave` | `--P 1 --N 3 --F 1 --CP 0,1 --flags cp_anysave` | Z3 = 468 (1165333 states) | invariant `NoZ3` | 18 | 1 min 05 s |

For `q4a`, the Python's first Z3 example and TLC's trace are the same 18 events in the same order
(`in sy in sy in sy in sy kill1 ann dr0 gone1 fill2>1 ld2 sf2 start@0 rd0 sf0`; the Python's has a
push in the second sync and the stale side-copy of `dr0`). For `q4d`, TLC's `NoCycle` trace is the
Python's first CYCLE example step for step
(`in0 sy0 in1 sy1 in0 sy0 dr0`): with `cp_dropnewer` node 0 drops its `X(0,0)` when it has `X(0,1)`,
which is not older than the announced common save, so the rank's count of such saves goes down.

## Properties and the refinement of Ideal (`SysProps.tla`)

`SysProps.tla` extends `SysModel` and leaves it untouched. It adds one ghost variable and states
the properties (step 3 of the plan) and the refinement of `../ideal/Ideal.tla` (step 4). Run it
with `MOD=SysProps ./run.sh <tag>`; `run.sh` puts `../ideal` on TLC's library path.

**Safety.** The model has no bits. A value is right by its name (F1) as long as it is made from
values that exist, so safety here is causal. The ghost `made` is the set of sums `<<g, y>>` whose
parts were all ready at some time (every shard of group g had a node at sync point y with its
part). `Safe` says that each of these was made:
- every sum a node holds;
- the sum each computing node's state was made from;
- every input a node took (the token of the step before, or H of the group before);
- every token a last-group node or the client holds.

**Liveness.** `Live == <>[]Feasible => <>Finished` under `WF(Next)`. Faults are bounded and
`NoCycle` makes every behaviour finite up to stuttering, so `Live` really says that no feasible
end state is short of tokens. TLC still checks it as a temporal property.

**At most one restart after the last fault, the guard, bounded:** SysModel's `NoZ3`, `NoS2`,
`NoRcap`.

**Refinement.** `I == INSTANCE Ideal WITH delivered <- ct, good <- SafeTokens`. `IdealSafe` is
`I!SafeSpec`: the client's count only grows one at a time, and every token counted was made.
`IdealLive` is `<>[]Feasible => I!Answered`.

### Results

The two correct configurations are checked with every property at once: `Safe NoZ2 NoN1 NoZ3
NoRcap NoS2` as invariants, and `NoCycle Live IdealSafe IdealLive` as properties. TLC found no
violation. The ghost adds states, because `made` remembers sums made in earlier rounds.

| cfg | base | SysModel states | with the ghost | TLC time |
|---|---|---:|---:|---:|
| `props-p1-n3f1-cp01` | `p1-n3f1-cp01` | 1161081 | 1216693 | 8 min 30 s |
| `props-A-n5f1-cp1` | `A-n5f1-cp1` | 1007500 | 1159280 | 13 min 16 s |

Each property has a broken variant that TLC must catch. The two new ones swap one definition of
SysModel in the cfg (`Op <- Other`):

| property | broken variant | cfg | TLC |
|---|---|---|---|
| `Safe` | `CanSync <- CanSyncShort`: a node takes a sum with one shard's part missing | `brk-sumshort` (MOD=SysProps) | `Safe` violated at depth 3 |
| `IdealSafe` | `TokNow <- TokNowEarly`: the client counts a token one step before it is made (`Safe` left out of the cfg) | `brk-tokearly` (MOD=SysProps) | `I!SafeSpec` violated at once |
| `Live`, `IdealLive` | `cp_notok` (saves without the token: group 0 waits for ever) | `brk-live-notok` (MOD=SysProps) | both violated, 8 min |
| `NoZ3` | `cp_noback` and the other checkpoint variants | `q4a-noback` ... | `NoZ3` violated (see above) |
| `NoS2` | `nocheck` with one stale record (H26) | `brk-guard` | `NoS2` violated at once |
| `NoRcap` | none | | |

`NoRcap` has no broken variant. A rule that broke it without first breaking `NoZ3` would need
restarts without faults, and `NoZ3` already catches those. No variant in the Python reaches
`RCAP` either.
