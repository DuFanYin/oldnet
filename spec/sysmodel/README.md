# spec/sysmodel/

`SysModel.tla` is the system model of the protocol **as the code has it** (item 42): rule A with
checkpoints and every rule the code implements. It is the exhaustive checker of record. It was
translated from the Python checker `sysmodel_exhaust.py` run with `--rule A --flags code`, and the
translation was checked once by counting: on every configuration in the first results table, TLC's
"distinct states found" equals the Python's `states=`, and TLC reports a violation exactly where
the Python counts one. The Python checker is retired (its last version is kept outside the
repository, `a local tool` at f924799 of that directory's own history); it is not
kept in step with this module.

Since then the module has item 137's fix (the code at 3296466) and two corrections found with it (a
node's progress leaves the common checkpoint out; the rank splits checkpoints at this attempt's
second level). From there on its state counts are its own; the counting check stands for the
module as it was at 66c192d.

The model of the 12-11 rules with their alternatives as flags (item 125) is in git at 711a398.

## Which rules

The Python's `--flags code` (the code at 93d0783, read place by place in item 42). Each flag is
always on here, so the module has no flags:

| flag | rule |
|---|---|
| `cp_askable` | a checkpoint is pulled by the layout only from the seat's nodes and its storers |
| `cp_leave`, `c2` | the client counts every holder that says so; leaving a seat keeps the checkpoints; the client tells a pulling node the holders it counted, and the node pulls from them too |
| `c1` | the empty state is a checkpoint `X(q, -1)` every node holds; from a start of -1 a node without a state starts from it |
| `far` | a node pulls the farthest step on the client's list within `[start, upper bound]`, not only `max(start, common)` |
| `c4`, `c4att` | the common checkpoint and the second level belong to one attempt: nodes drop below this attempt's second level `cc2`; the floor `cc` (the highest second level told) bounds a start and an announcement; a restart sets both levels to its start |
| `c7` | a stuck node (with a state) also takes a checkpoint farther than its state |
| `r10` | R10': a seat is not broken while someone in view holds a checkpoint it would take |
| `b3` | a start that was a dead end is remembered with its holders; it is not chosen again unless a new holder says it has it |
| `deadsrc` | remembered dead ends are not told in the lists and not counted by R10' |
| `found` | a node the client told holders, stuck and taking nothing, makes the told steps dead ends (`dead_ends_seen`) |
| `nbr` | a node is not judged gone while an up neighbour the client hears is there; the client hears a hidden node through such a neighbour |
| `nbrrec` | a node heard only through a neighbour keeps, in the client's view, the checkpoints of when it was last heard itself |
| `quietk` | R9 does not lend a node of a seat whose kept node is down; R10 waits while the down nodes would change the start |
| `need`, `needin`, `needchain` | R10 forces a restart only for a group the rest of the request still needs (`ShardSummary::needed`) |
| `noitem2` | R10 does not wait for a ready node on every seat |
| `keepgood` | the kept node of a seat is the farthest of those whose record says usable, else a ready one, else a loading one |
| `ownrefuse` | a node's storage may refuse its own checkpoint: not kept, not said, not pushed |
| `latepush` | a node of the seat with a usable state pushes its checkpoints to storers that lack them at any time |
| `line` | the kept line (item 132): a state after step `c` with `c < top - K` is not taken (the empty state at a round's start is exempt) |
| `ownfar` | item 77: a node with a usable state, between two steps, moves to a farther own checkpoint within the bound |
| `head` | item 93: the last group finishes a step only while every seat has an up, ready node (the output head); the head's partners are neighbours |
| `stalebound` | progress as each side knows it, with item 137's fix: a node knows the last group's progress as the farthest it has heard of in its round (field `kt`: chosen in `[max(kt, start), top]` when it hears of the round, takes a state or finds none, or moves to a farther own checkpoint; never lower within the round) and its record says it; the client's is the farthest it has heard of in the round (`ckt`, `Client::last_step`): this round's tokens, the start, the last group's records and the progress every record of the round says. Both leave the common checkpoint out (the code's `NodeRequest::top`); the kept line goes by the progress, a Get's upper bound is `max(start, progress, common)` |
| `tok0` | the client also pulls tokens from group-0 nodes, which have them as inputs |

Not in the code, so not here: `emptydead` (an item-137 candidate), `uw`/`c3`/`c3x` (writes take
time), `c6` (a whole state carries the giver's values), rule B.

## What it models

A tiny abstract world with no time and no messages, only the order of events (see
`the design notes` sections 1-4 and 3.1): `G` groups of `P` seats, `N` nodes, one conversation of
`L` steps with `J` syncs per step. A value that is asked for and held is taken at once; a value
of step `s` is dropped by every node at once when the last group's progress reaches `s + K`;
group 0 may take step `s`'s input only when `s <= top + W`. Faults: at most `F` shutdowns (`Kill`,
then `Gone` when the client judges the node gone), `RS` restarts (`Up`), `HB` times the client does
not hear a node that is up itself (`Hide`/`Show`), and the client may hold up to `S` stale records.
Checkpoints at the steps in `CP` (node `i` stores seats `i mod G*P` and `i+1 mod G*P`).

The client is a role that a node holds, and when it stops another node takes the role over
(`Replace`, at most `CR` times; `CR` is a definition, 0, so that every configuration without it is
the model as before, and a configuration sets it with `CR <- CROne`). The new client has only what
it rebuilds from the nodes: the request and its tokens (every node holds them), the attempt with
its start, common checkpoint and second level (told to the nodes, which keep the greatest), and the
progress its first view shows. It has no stale records, no dead ends remembered, no floor, and of a
node it hears only through a neighbour it knows that it is there, not its checkpoints. A take-over
is a fault like a kill: the restarts since it count from zero, and the rank counts it with the
other faults. Where the new client sits in the network, and which node takes the role, are not
modelled here (`spec/succession/` checks that).

Each Python `emit(...)` site is one action. Like the Python, every successor is put in canonical
form: `Canon` is the Python `canon()`, and every action assigns `nodes'` through `Emit`/`EmitMay`.

## Python -> TLA+

State (`st[:N]` and `st[N:]` in the Python):

| Python | TLA+ |
|---|---|
| node tuple `(ST, SEAT, RDY, RD, X, INP, HV, TK, HS, STK, HID, WU, SV, UW)` | record `nodes[i]` with fields `st, seat, rdy, rd, x, inp, hv, tk, hs, stk, hid, sv`, built by `Node(...)`; `WU` and `UW` are always 0 with the code's flags and are left out. Field `kt` (item 137) is not in the Python |
| `ST` = `UP`/`DEAD`/`GONE` | `"up"`/`"dead"`/`"gone"` |
| 0/1 fields | BOOLEAN |
| bitmap `HV` (bit `y`) | set of sync points `y` |
| bitmap `SV` (bit `q*L + c`) | set of pairs `<<q, c>>` |
| `R, ct, top, fu, ru, hu, so, sol, s0, cc, cr, cc2` | variables of the same names; `ckt` (item 137) is not in the Python |
| `stale`: sorted tuple of `(node, rec, early)` | set of records `[node, rec, early]` (one per node) |
| `de`: sorted tuple of `(c, seat bits, holder bits u*SEATS+q, kind)` | set of records `[c, qs, hs, kind]`, `qs` a set of seats, `hs` a set of pairs `<<u, q>>`; kind 0 from a start (B3), 1 from `found` |
| `fz`: sorted tuple of `(node, seat, rdy, sv, uw)` | set of records `[node, seat, rdy, sv]` |
| `sd` | left out (always `()` without `needdone`) |
| `None` | `NONE` = -2 (-1 is the empty state now) |

Functions:

| Python | TLA+ |
|---|---|
| `canon`, `mkstate` | `Canon`, `Emit` (`Emit` also keeps in `fz` only the nodes still hidden) |
| `emit(..., may_stale=True)` and its `'~'` side-copy | `EmitMay` |
| `nbr_seats`, `seen`, `view_of` | `NBRS`, `Seen`/`SeenIn`, `View`/`ViewRec` |
| `holds`, `says`, `counted`, `sourced` | `Holds` (the four agree with the code's flags) |
| `stores`, `askable`, `ftarget`, `upper`, `behind` | `Stores`, `Askable`, `FTarget`, `Upper`, `Behind` (`BehindC` where the client applies it) |
| `own_restore`, `targets`, `get_choice`, `client_sees_get` | `OwnRestore`, `Targets`, `GetChoice`, `ClientSeesGet` (the `client` argument is `cl`) |
| `remembered_dead`, `told_holders` | `RememberedDead`, `ToldHolders` (`ToldHoldersR10` where `r10=True`) |
| `eligible`, `common`, `floor_of`, `drop_below` | `Eligible`, `Common`, `cc`, `cc2` |
| `g0_inp`, `restore`, `rtop2`, `rpos`, `dead_end` | `G0Inp`, `RestoreNode` (`CPTok`), `RTop2`, `RPos`, `DeadEnd` |
| `has_state`, `keeper` | `HasState`, `KeeperKey`/`Keeper` |
| `needed` | `NeedsG` (`DoneG`, `HoldQ`, `GroupHolds`) |
| `ctop` (stalebound) and `kts` | `CTop` and `CTopK`, `KT` and `KTn` (item 137 changed them: see Which rules) |
| the `found` block | `FoundEntries`, `FoundDe`, `Found` |
| the R10 block, `start_of` | `SeatBroken`, `Go`, `StartOf`, `Start` (`StartFloor`, `QuietFloor`) |
| `rank` | `RankOf` (it splits the checkpoints at `cc2`, the Python's at `cc`: see the Results) |

Events (Python labels -> actions):

| label | action | label | action |
|---|---|---|---|
| `in` | `In(i)` | `st` | `Stuck(i, v)` |
| `sy`, `sy!` (refused), `sy>j,k` (pushes) | `Sync(i)` | `kill` | `Kill(i)` |
| `rd` | `Round(i)` | `hide`, `show` | `Hide(i)`, `Show(i)` |
| `ld` | `Load(i)` | `gone` | `Gone(i)` |
| `rv`, `fe<u`, `sf` | `Take(i, v)` | `up` | `Up(i)` |
| `ov` | `OwnFar(i)` | `ask` | `Ask(e)` |
| `dr` | `DropSaves(i)` | `tok` | `Tok` |
| `lp` | `LatePush(i)` | `ann` | `Announce(v)` |
| `sn<u` | `Snapshot(i, u)` | `fd` | `Found(v)` |
| | | `fill m>p` | `Fill(v, m, p)` |
| | | `start`, `start@s` | `Start(v)` |

Checks (the Python's columns that must be zero):

| Python | TLA+ |
|---|---|
| `Z3` (a restart that is the second since the last fault: pruned) | `Start` disabled; invariant `NoZ3 == ~Z3Enabled` |
| `RCAP` (a restart past `RCAP` rounds: pruned) | `Start` disabled; invariant `NoRcap == ~RcapEnabled` |
| `Z2` (no successors, not finished, not infeasible) | invariant `NoZ2` |
| `N1` (finished, a node stays behind on its seat) | invariant `NoN1` |
| `CYCLE` (rank not increasing on a transition) | action property `NoCycle == [][RankUp]_vars` |
| `S2` (an assignment moves the farthest state) | invariant `NoS2` (`NoS2w`, `NoS2h`: budget counts, defined, not checked) |

Not translated: the budget counts (`U, U1, U2, Um, UH, UF, LT, NR, DS, TB, Z3s`, the `UREM`
histogram) with `oracle()`, `generous()`, `closure()`, `arrays()`, `arrays_c()` that only serve
them; no transition depends on them. The question they answered (how often a restart was not
needed) is answered by the simulation matrix's restart and reassignment counts.

## Translation decisions that are not literal

- With the code's flags fixed, several Python functions collapse: `holds`, `says`, `counted` and
  `sourced` are all `Holds`; `floor_of` is `cc` and `drop_below` is `cc2`; `upper(s0, t,
  ftarget(s0, cr))` is `max(s0, t, cr)`; `WU`, `UW` and `sd` are constant and left out.
- `get_choice` walks the targets from the farthest and returns at the first that decides; here the
  farthest deciding target is taken (`MaxOf(D)`), which is the same.
- The Python loops over the progress values a node may know (`kts`) and emits each distinct
  outcome once; here `\E kt \in KTn(n)`, and since item 137 the node keeps its choice in `kt`.
  `fe<u` is emitted once per source with the same successor; here one successor. Same states; the
  transition counts differ and are not compared.
- A Z3/RCAP restart is pruned in the Python: here `Start` is disabled in exactly those states, and
  `Z3Enabled`/`RcapEnabled` say it was possible. Z2 and N1 treat such a state as not terminal.
- `Next` computes the view once per state (`LET v == View`) and lists every action on its own line,
  so that a counterexample names each event and its node.
- Recursion is cut by `IF`, not by `\/`: inside an action TLC explores both sides of a disjunction.
- CYCLE is `[][RankUp]_vars`: a stuttering step is allowed, while the Python would count a
  successor equal to its state; no action produces its own state (each changes a field), so
  nothing is lost.
- `Keeper(v, q)` is a `CHOOSE` over `On(v, q)`, never empty where it is used.

## Remarks on the Python (reported, not changed)

- Two ways into the empty state differ: a node that hears of a round from -1 starts at `x = 0`
  without the input, while `restore(n, -1)` (taking the empty state as a checkpoint) gives a
  group-0 node the input at once. Translated as is.
- `told_holders(view, q, -1)` counts every node in view as a holder of the empty state, whatever
  its seat.

## Running

TLC runs inside the `oldnet` container at low priority, pinned to the CPUs in `TLC_CPUS` with one
worker per CPU. The default, `4-7,36-39` (4 cores and their hyperthreads), is in the container as it
usually is (`0-7,32-39`). With the container widened to `0-23,32-55` there are two lanes of 16 CPUs
(8 cores and their hyperthreads), lane A `8-15,40-47` and lane B `16-23,48-55`, and two runs can go
at once, one per lane. Measured on the 12-11 model (`p1-n3f1-cp01`, 1161081 states): 4 workers on
2 cores 2 min 14 s, 8 on 8 cores 42 s, 16 on 16 cores 26 s, 32 on 16 cores with their hyperthreads
21 s; for several runs two lanes do more than one wide run. TLC writes a checkpoint every 30 min, but
it resumes from one (`-recover`) only with the workers, `-seed` and `-fp` it was written with (a file
per worker), so a long run cannot be widened later: give it every idle CPU when it starts.

```
docker exec -w $PWD oldnet ./run.sh p1-n3f1-cp01
docker exec -w $PWD -e TLC_CPUS=16-23,48-55 oldnet ./run.sh p1-n4f2-cp1 -continue
docker exec -w $PWD -e TLC_CPUS=8-15,40-47 -e MOD=SysProps oldnet ./run.sh props-p1-n3f1r1-cp1
```

`run.sh` passes `-deadlock` (legitimate end states have no successors; Z2 is the invariant `NoZ2`)
and `-noGenerateSpecTE` (a counterexample is printed in TLC's output). Extra options go to TLC:
`-continue` reports every state that breaks an invariant and goes on, so the state count is
complete even where the rules have stall states. A counterexample names each event and its node
(`Sync(0)`, `Kill(3)`, `Tok`, ...).

## Results

Run 2026-12-16 and 17. Each `.cfg`'s first line gives its Python arguments (always `--rule A --flags
code`).

**With item 137's fix** (the module as it is; 12-16 23:10 to 12-17; every check in each cfg; the
runs, their predictions and outputs in `runs/tmp/t42/tla/f137/`):

| cfg | states | before the fix (66c192d) | TLC time |
|---|---:|---|---:|
| `p1-n2f0l2-cp0` | 178 | 151, none | 2 s (4 workers on 2 cores, beside both lanes) |
| `p1-n3f1l2-cp0` | 40692 | 34698, none | 13 s (the same) |
| `p1-n3f1j2l2-cp0` | 112479 | 101388, none | 34 s (the same) |
| `p1-n3f1h1-cp1` | 501263 | 403597, `NoZ2` in 4 states | 34 s (lane A) |
| `p1-n3f1s1-cp1` | 552872 | 508331, `NoZ2` in 4 states | 42 s (lane A) |
| `p1-n3f1r1-cp1` | 3112997 | 710926, none | 4 min 27 s (lane A) |
| `p1-n3f1-cp01` | 3273813 | 2713004, `NoZ2` in 20 states | 4 min 02 s (lane A) |
| `A-n5f1-cp1` | 16784221 | 9994333, none | 60 min 06 s (lane B) |
| `p1-n4f2-cp1` | 23715904 | 13092556, `NoZ2` in 28 states | 47 min 56 s (lane A) |
| `p1-n3f1-cp012` | 26841150 | 21227548, `NoZ2` in 140 states, `NoCycle` on 15105 transitions | 33 min 58 s (lane B) |

No check fails in any world. Every stall state of the rules before the fix is gone (196 in five
worlds), so they were all item 137's, the 28 of the four-node world too (the `emptydead`
candidate had removed none of them). The worlds are larger because a node's progress is now part
of its state (`kt`) and its lower bound is the start, not `max(start, common)`; most where a node
restarts. `NoCycle` holds in `p1-n3f1-cp012` since the rank splits at `cc2` (below).

**The translation check** (the module at 66c192d, before item 137). Python: `states=` and its zero columns (single-threaded, eight runs at
once on four cores with their hyperthreads). TLC: "distinct states found" with every check in the
cfg (`NoZ2 NoN1 NoZ3 NoRcap NoS2`, `NoCycle`), run with `-continue`; workers and cores as said.

| cfg | Python states | Python violations | Python time | TLC states | TLC violations | TLC time |
|---|---:|---|---:|---:|---|---:|
| `p1-n2f0l2-cp0` | 151 | none | 0 s | 151 | none | 0 s (lane A, 16 workers) |
| `p1-n3f1l2-cp0` | 34698 | none | 2 s | 34698 | none | 3 s (lane A, 16 workers) |
| `p1-n3f1j2l2-cp0` | 101388 | none | 7 s | 101388 | none | 6 s (lane A, 16 workers) |
| `p1-n3f1h1-cp1` | 403597 | Z2 = 4 | 31 s | 403597 | `NoZ2` in 4 states | 23 s (lane A, 16 workers) |
| `p1-n3f1s1-cp1` | 508331 | Z2 = 4 | 29 s | 508331 | `NoZ2` in 4 states | 32 s (lane A, 16 workers) |
| `p1-n3f1r1-cp1` | 710926 | none | 48 s | 710926 | none | 46 s (lane B, 16 workers) |
| `p1-n3f1-cp01` | 2713004 | Z2 = 20 | 156 s | 2713004 | `NoZ2` in 20 states | 2 min 45 s (lane A, 16 workers, lane B busy) |
| `A-n5f1-cp1` | 9994333 | none | 913 s | 9994333 | none | 31 min 33 s (lane B, 16 workers, lane A busy) |
| `p1-n4f2-cp1` | 13092556 | Z2 = 28 | 1005 s | 13092556 | `NoZ2` in 28 states | 16 min 46 s (lane A, 16 workers, lane B busy) |

Every count is equal, and TLC reports a violation exactly where the Python counts one: in every
run the Python's `N1`, `Z3`, `CYCLE`, `RCAP` and `S2` are 0, and TLC reports nothing but `NoZ2`, in
as many states as the Python's `Z2`. The worlds cover two seats a group (`A-`), two kills, a stale
record (`s1`), a hidden node (`h1`), a restart (`r1`), two syncs a step (`j2`).

**The stall states (Z2) were real:** the code's rules before item 137 stall in four of these worlds. The shortest
counterexamples found are kept in `runs/tmp/t42/tla/` (`z2-p1-n3f1-cp01.txt`, 18 states, and an
earlier 17-state one without event names; `z2-p1-n4f2-cp1.txt`, 20 states; `trace.py` prints one
line per state). They were item 137's matter: in each a last-stage node that alone had done a step
went, a stateless node that had heard of the step refused the empty state by its kept line, and
the client, which had not, counted the empty state as takeable. (With 16 workers TLC's search is
only roughly breadth first, so "shortest" is up to a state or so.)

**Three checkpoint steps** (`p1-n3f1-cp012`, no Python count; the world of the floor variants
below). Before item 137: 21227548 states (24 min 43 s, lane B, 16 workers, lane A busy; about 7
min 20 s without `NoCycle` and its printed traces), `NoZ2` in 140 states, and the action property
`NoCycle` violated on 15105 transitions. Every one of them was a `LatePush`. In the shortest (26
states, `runs/tmp/t42/tla/cycle-p1-n3f1-cp012.txt`), after a restart from the empty state the floor
`cc` stays 1 while this attempt's second level `cc2` is -1, and a node pushes its checkpoint of step
0 to a storer that lacks it. The rank counted checkpoints below `cc` as going backwards (`-lo`), but
with `c4att` nodes drop only below `cc2`, so the push is not undone: a fault of the rank (the
Python's is the same; it never ran this world), not a state that repeats. The rank now splits at
`cc2`, where nodes drop (`RankOf`), and with item 137's fix `NoCycle` holds on every transition of
the world's 26841150 states.

**Properties** (`SysProps.tla`):

| cfg | world | result | states (with the ghost) | TLC time |
|---|---|---|---:|---:|
| `props-p1-n3f1r1-cp1` | `p1-n3f1r1-cp1` | every property holds: `Safe`, the checks, `NoCycle`, `IdealSafe`, `Live`, `IdealLive` (before item 137: the same, 928415 states, 2 min 42 s) | 3840566 | 30 min 51 s (8 workers) |
| `props-p1-n3f1-cp01` | `p1-n3f1-cp01` | every property holds, `Live` and `IdealLive` too (before item 137: violated at a stall state, as they must be where Z2 is; 1801801 states seen) | 3519984 | 26 min 25 s (8 workers) |
| `safety-p1-n3f1-cp01` | `p1-n3f1-cp01` | the safety part over every state (`SpecP`: `Safe`, the checks with `NoZ2` now, `NoCycle`, `IdealSafe`): all hold | 3519984 | 4 min 31 s (lane B) |
| `props-A-n5f1-cp1` | `A-n5f1-cp1` | every property holds, `Live` and `IdealLive` too (the final temporal check 1 min 40 s; depth 64) | 19642266 | 2 h 03 min (18 workers) |
| `client-safety-p1-n3f1-cp01` | `p1-n3f1-cp01` with one take-over (`CR <- CROne`) | the safety part (`SpecP`): `Safe`, the checks, `NoCycle`, `IdealSafe`: all hold | 8304923 | 27 min 30 s (8 workers) |
| `client-props-p1-n3f1-cp01` | the same | every property holds, `Live` and `IdealLive` too | 8304923 | 1 h 08 min (8 workers) |

With `CR` at its default 0 the model is the one before the take-over was added: `p1-n3f1-cp01` has
3273813 states, as above. The take-over's first run found the rank written without it (`NoCycle`
violated in 62 states: a take-over clears `cc` and the rank fell); a take-over is now a fault in
the rank's first term, and `NoCycle` holds.

**Deliberately broken variants.** Each swaps one definition in its cfg (`Op <- Broken`, the broken
definitions are at the end of `SysModel.tla` and `SysProps.tla`) and must be caught. All were run
again on the module with item 137's fix and the rank at `cc2` (12-17), every check in: no world has
stall states for the correct rules any more, so `NoZ2` is back in `brk-dropnewer` and
`brk-linebad`, and `NoCycle` in `brk-c4attbad` and `brk-noback` (they ran with `-continue` and
without it before). "Same states" means the variant's state count equals the correct rules' in
that world: it changes nothing reachable there.

| variant (Python flag) | swap | cfg (world) | TLC |
|---|---|---|---|
| `sumshort` | `CanSync <- CanSyncShort` | `brk-sumshort` (`A-n5f1-cp1`, MOD=SysProps) | `Safe` violated, 3-state trace |
| `tokearly` | `TokNow <- TokNowEarly` | `brk-tokearly` (`p1-n3f1-cp01`, MOD=SysProps) | `IdealSafe` violated, 6-state trace |
| `cp_notok`, liveness | `G0Inp <- G0InpNoTok`, `CPTok <- CPTokNone` | `brk-live-notok` (`p1-n3f1r1-cp1`, MOD=SysProps) | `Live` and `IdealLive` violated (1 min 05 s) |
| `cp_notok` | the same | `brk-notok` (`p1-n3f1r1-cp1`) | `NoZ2` violated, 17-state trace |
| `nocheck` (the guard) | `FillCheck <- FillCheckNone` | `brk-guard` (`p1-n3f1s1-cp1`) | `NoS2` violated, 6-state trace |
| `cp_dropnewer` | `DropBelow <- DropBelowNewer` | `brk-dropnewer` (`p1-n3f1-cp01`) | `NoCycle` violated, 10-state trace |
| `cp_anysave` | `InRange <- InRangeAny` | `brk-anysave` (`p1-n3f1r1-cp1`) | `NoZ3` violated, 20-state trace |
| `ownfarbad` | `OwnFarTarget <- OwnFarTargetAny` | `brk-ownfarbad` (`p1-n3f1r1-cp1`) | `NoZ3` violated, 20-state trace |
| `deadsrcbad` | `ToldHoldersR10 <- HoldersIn` | `brk-deadsrcbad` (`p1-n3f1j2l2-cp0`) | `NoZ2` violated, 16-state trace (before item 137, in `p1-n3f1r1-cp1`: 689174 states, nothing) |
| `linebad` | `BehindC <- BehindNever` | `brk-linebad` (`p1-n3f1-cp01`) | `NoZ2` violated, 16-state trace (before item 137 the correct rules had 20 stall states here and it was told only by its 125; not caught in `p1-n3f1r1-cp1` and `p1-n3f1j2l2-cp0`, the same states) |
| `cp_fetchbad` | `FetchingCounts <- FetchingCountsBad` | `brk-fetchbad` (`p1-n3f1j2l2-cp0`) | **not caught**: the same states (112479); before item 137 also the same in `p1-n3f1r1-cp1` and `p1-n3f1-cp01`, and nothing in `A-n5f1-cp1`'s first 3.3M states (stopped) |
| `c4attbad` | `StartFloor <- NoFloor` | `brk-c4attbad` (`p1-n3f1-cp012`) | **not caught**: 26844006 states, 2856 more than the correct rules', none failing a check, `NoCycle` included (34 min 42 s, lane B). Before item 137, without `NoCycle`: not caught, the same states, in `p1-n3f1-cp012` and `p1-n3f1-cp01` |
| `cp_noback` | `StartFloor <- NoFloor`, `QuietFloor <- NoFloor` | `brk-noback` (`p1-n3f1-cp012`) | **not caught**: 26844006 states, the same as `brk-c4attbad`'s, none failing a check (35 min 05 s, lane B). Before item 137, without `NoCycle`: not caught, the same states, in `p1-n3f1-cp012` and `p1-n3f1-cp01` |
| (the take-over) | `Replace <- ReplaceLagging`: the new client's tokens from a node one poll behind | `brk-replacelag` (`p1-n3f1-cp01` with one take-over, MOD=SysProps) | `IdealSafe` violated, 8-state trace (4 s) |
| `needchainbad` | `GroupHolds <- GroupHoldsAny` | `brk-needchainbad` (`A-n5f1-cp1`) | `NoZ2` violated, 27-state trace, after 3005626 states (9 min 23 s, 12 workers); before item 137 stopped after one minute, not decided |
| item 137, the code before it | `CTop <- CTopNoSaid`, `CTopK <- CTopNoKeep` | `brk-137old` (`p1-n3f1-cp01`) | `NoZ2` violated, 16-state trace (13 s) |
| item 137, the nodes' progress not counted | `CTop <- CTopNoSaid` | `brk-137nosaid` (`p1-n3f1-cp01`), `-n4f2` (`p1-n4f2-cp1`), `-h1` (`p1-n3f1h1-cp1`), `-s1` (`p1-n3f1s1-cp1`) | **not caught**: the same states in all four (3273813, 23715904, 501263, 552872) |
| item 137, not kept through the round | `CTopK <- CTopNoKeep` | `brk-137nokeep` (`p1-n3f1-cp01`), `-n4f2` (`p1-n4f2-cp1`) | **not caught**: other states (3472398, 24964394), none a stall |

Why some variants change nothing in the small worlds:
- `c4attbad` and `cp_noback` only differ from the rules when, at a restart, the common checkpoint is
  below the floor (the highest second level told). Before item 137 no reachable state had that,
  with two checkpoint steps (`p1-n3f1-cp01`) or three (`p1-n3f1-cp012`). With the fix both reach
  2856 states the rules do not in `p1-n3f1-cp012` (the same count for both: the quiet rule's
  floor seems to add nothing to `noback` there), and none of them fails a check: a start below the floor is not a stall or
  a cycle there. What harm the floor prevents in the code is not established in the model; a
  world with two kills and three checkpoint steps would be the next to try (large).
- `cp_fetchbad` only differs when a node without a state that has not given up is in view, there is
  a step to pull (`max(start, common) >= 0`), and the client sees nothing it can take. Why the
  three worlds never reach a state where this changes the client's decision is not established.
- Item 137's two halves: either alone mends every world here. Keeping the farthest of the round is
  enough because a node the client does not hear itself is heard through a neighbour, and the
  model has no time: a last-stage step is in the client's view before its node can go, so the
  client never misses a progress a node knows. The nodes' said progress closes a window the code
  has and the model does not: a last-stage node that does a step and goes between two of the
  client's polls, its record having reached a peer (inferred, not traced; the protocol tests cover
  it: case (a) of the kept-line test in `tests/protocol/client.cpp`, where only the node's own
  record says the step). Without the keeping the states differ but none stalls: a node
  that refuses is up and says its progress.
