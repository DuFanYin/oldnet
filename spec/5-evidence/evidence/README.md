# spec/5-evidence/evidence/

`Evidence.tla` checks how datagrams become what a node may believe of another: the layer every other model stands on. One node (the observer) and one other (the peer). A first cut.

## The model

- A datagram carries its sender's stamp, which only grows (the peer's: its life first, then its count), and the latest stamp of the receiver's that the sender heard: the echo. The peer says of itself what it has done, which only grows within a life and begins again in the next.
- What the observer holds of the peer is written by hearing alone, and stands with the echo of the datagram that carried it. Of what it hears, the later stands (by life, then echo, then the peer's stamp), whatever order the datagrams come in.
- The observer asks; with no answer it asks again, twice as long after each time, up to a longest wait. An ask is answered by a datagram that echoes it or a later stamp. Asked and not answered for the timeout `F`, the peer is taken as absent.
- Time is the observer's clock. A datagram is on its way `D` ticks at most, or it is late (a fault); one may be lost (no fault: the asks said again are there for that). What is due is done at its time: the clock does not go past the time an ask is to be said again.

Whose each piece of state is:

| state | whose |
|---|---|
| `up`, `life`, `done`, `there`, `back` | the world's (the two paths apart: one may be cut and not the other) |
| `seen`, `count` | the peer's |
| `now`, `sent` | the observer's clock |
| `said`, `echo` | the observer's record of the peer |
| `asked`, `latest`, `tries` | the observer's asking of the peer: the earliest ask not answered, the latest ask, how many times it was said again |

## Properties

The two contracts of this layer (`../../README.md`), in parts:

| property | what it says |
|---|---|
| `SaidTrue` | what the observer holds of the peer, the peer said: in that life it had done as much |
| `NotEarlier` | ... no earlier than the observer sent the stamp it echoes |
| `LaterStands` | a later statement stands, never an earlier one again |
| `NoFalseAbsence` | the peer is taken as absent only when something befell it or the path since the observer asked (it was down or in another life, a path was cut, a datagram was late); datagrams lost, as many as `LOSSES`, do not make it absent |

## Results

TLC with 16 workers.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/lost` | no fault but a datagram lost | 5,338,115 | 12 s |
| `worlds/faults` | a datagram lost, one late, a path cut one way, the peer in its next life | 41,903,339 | 1 min 21 s |
| `worlds/doubling` | a datagram lost, and a timeout long enough for the wait to grow: 1, 2, then its longest, 3 (in the two worlds above the first wait is the longest already) | 13,374,270 | 1 min 8 s |

| broken configuration | swapped in | result |
|---|---|---|
| `by-arrival` | `Hears <- HearsByArrival`: what came last stands | `LaterStands` violated |
| `says-more-than-done` | `PeerHears <- PeerSaysMore`: the peer says it has done more than it has | `SaidTrue` violated |
| `echo-ahead` | `PeerHears <- PeerEchoesAhead`: the peer echoes a stamp later than any it heard | `NotEarlier` violated |
| `not-said-when-due` | `Tick <- TickNotHeld`: the clock goes past the time an ask is due | `NoFalseAbsence` violated: one datagram lost, and the peer is taken as absent |
| `longest-is-timeout` | `Longest <- LongestIsTimeout`: the longest wait is the timeout itself | `NoFalseAbsence` violated: asked at 2 and again 1, 2 and 4 ticks apart, two datagrams lost, the next ask would be at 8, and at 9 the peer is taken as absent |

One rule has no property that needs it: an ask is answered only by a datagram that echoes it or a later stamp, and the asking ends only when the latest ask is answered. With "any datagram of the peer's answers" in its place all four properties hold. What it keeps is the other half of `AbsentByAsking` (an ask lost is not covered by a later answer, so a peer that is gone is taken as absent in the end), which this cut does not state.

Writing the model found two things:

- With nothing that makes the observer ask again when the ask is due, one datagram lost makes the peer absent. The model has it as: the clock does not go past the time an ask is due (`Tick`). For the code this is the constraint that what is due is seen at its time, whatever else comes in.
- The longest wait before an ask is said again is `Longest`, (F - 2 D) / (LOSSES + 1), so that with `LOSSES` datagrams lost in a row one ask is still answered within the timeout, however far the doubling has gone. With the timeout itself as the longest wait (what the code has) the same holds only while the timeout is many times the first interval.

## Not in this cut

- a peer that stops for good, and any liveness: `up` is never changed and the clock ends at `T`, so neither "one that is gone is taken as absent in the end" nor "one taken as absent by mistake is heard again" is stated; nor is it that every node is asked by someone (an ask with nothing unanswered is the observer's choice here). `echo` and `Fresh` are written and defined for that half and read by no property yet;
- a datagram that carries only part of what a node says (each part stands with the echo of the datagram that carried it);
- losses in a row: `LOSSES` bounds the datagrams lost in the whole behaviour, and once something befell the peer or the path (`hard`) any absence in that asking counts as founded;
- a peer that speaks first, with no echo (a hint, not evidence);
- the observer's own restart; several peers and "every node is fresh or absent";
- absences taken back when one of them is refuted;
- `HeardAgain` (a peer taken as absent that is up and within reach is asked again and heard), which needs a clock without an end.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 5-evidence/evidence/worlds/lost
```
