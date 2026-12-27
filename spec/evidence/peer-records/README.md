# spec/evidence/peer-records/

`PeerRecords.tla` checks how datagrams become what a node may believe of another: the layer every other model stands on. One node (the observer) and one other (the peer). A first cut.

## The model

- A datagram carries its sender's stamp, which only grows (the peer's: its incarnation first, then its count), and the latest stamp of the receiver's that the sender heard: the echo. The peer says of itself what it has done, which only grows within an incarnation and begins again in the next.
- What the observer holds of the peer is written by hearing alone, and stands with the echo of the datagram that carried it. Of what it hears, the later stands (by incarnation, then echo, then the peer's stamp), whatever order the datagrams come in.
- The observer asks; with no answer it asks again, twice as long after each time, up to a longest wait. An ask is answered by a datagram that echoes it or a later stamp. Asked and not answered for the timeout `FailureTimeout`, the peer is taken as failed.
- The observer goes round: it asks the peer at least once every `RoundTicks`, whatever came of the ask before (answered, or not and the peer taken as failed). That the peer is taken as failed comes of asking, and so does the end of it.
- Time is the observer's clock. A datagram is on its way `MaxTransit` ticks at most, or it is late (a fault); one may be lost (no fault: the asks said again are there for that). What is due is done at its time: the clock does not go past the time an ask is due.

Whose each piece of state is:

| state | whose |
|---|---|
| `is_up`, `incarnation`, `steps_done`, `to_peer_open`, `to_observer_open` | the world's (the two paths apart: one may be cut and not the other) |
| `latest_stamp_heard`, `datagram_count` | the peer's |
| `now`, `sent_this_tick` | the observer's clock |
| `peer_record` | the observer's record of the peer |
| `earliest_unanswered`, `latest_ask`, `retries` | the observer's asking of the peer: the earliest ask not answered, the latest ask, how many times it was said again |

## Properties

The two contracts of this layer (`../../README.md`), in parts:

| property | what it says |
|---|---|
| `RecordIsTrue` | what the observer holds of the peer, the peer said: in that incarnation it had done as much |
| `RecordNoOlderThanEcho` | ... no earlier than the observer sent the stamp it echoes |
| `LaterRecordStands` | a later statement stands, never an earlier one again |
| `NoFalseFailure` | the peer is taken as failed only when something befell it or the path since the observer asked (it was down or in another incarnation, a path was cut, a datagram was late); datagrams lost, as many as `MaxLosses`, are no cause of it |
| `StoppedIsFailed` | a peer that stopped is taken as failed within `RoundTicks` + `FailureTimeout` + 1, unless it starts again first |
| `HeardAgain` | a peer taken as failed that is up and within reach is heard again within (`MaxLosses` + 1) `RoundTicks` + 2 `MaxTransit`, unless it goes out of reach first |

The last two are of what comes in the end, and take for granted (`Fairness`) that the clock goes on, that an ask that is due is sent, and that a datagram neither lost nor cut off comes; not that a peer starts again or a path is whole again. The clock ends at `LastTick`, so each is said of what comes about with that long of the clock left, and says how long it takes at most, with no datagram late.

## Results

TLC with 16 workers.

| world | what it is | distinct states | time |
|---|---|---|---|
| `worlds/1-lost` | no fault but a datagram lost | 5,338,115 | 13 s |
| `worlds/1-lost-1-late-1-cut-1-restart` | a datagram lost, one late, a path cut one way, the peer in its next incarnation | 41,912,987 | 50 s |
| `worlds/long-timeout-1-lost` | a datagram lost, and a timeout long enough for the wait to grow: 1, 2, then its longest, 3 (in all the others the first wait is the longest already) | 13,374,270 | 30 s |
| `worlds/1-stop-1-restart-1-lost` | the peer stops, and may start again in its next incarnation; a datagram lost; the last two properties | 5,011,793 | 1 min 19 s |
| `worlds/1-cut-1-lost` | a path cut one way for a while, so that a peer that is up is taken as failed; a datagram lost; the last two properties | 4,075,202 | 1 min 3 s |

In the first three there is no round (`RoundTicks` = `LastTick`): an ask with nothing unanswered is the observer's choice, so what holds in them holds whenever it asks.

| broken configuration | swapped in | result |
|---|---|---|
| `last-received-record-wins` | `StandingRecord <- LastReceivedRecordWins`: what came last stands | `LaterRecordStands` violated |
| `says-more-than-done` | `SaysStepsDone <- SaysMoreThanDone`: the peer says it has done more than it has | `RecordIsTrue` violated |
| `echoes-unheard-stamp` | `EchoedStamp <- EchoesUnheardStamp`: the peer echoes a stamp later than any it heard | `RecordNoOlderThanEcho` violated |
| `due-ask-not-repeated` | `HoldsClock <- ClockNeverHeld`: the clock goes past the time an ask is due | `NoFalseFailure` violated: one datagram lost, and the peer is taken as failed |
| `longest-wait-is-timeout` | `LongestRetryWait <- LongestWaitIsTimeout`: the longest wait is the timeout itself | `NoFalseFailure` violated: asked at 2 and again 1, 2 and 4 ticks apart, two datagrams lost, the next ask would be at 8, and at 9 the peer is taken as failed |
| `round-skips-answering-peer` | `AskIsDue <- RoundSkipsAnswered`: the round leaves out a peer that answered the last ask | `StoppedIsFailed` violated: the peer answers, stops, and is never asked again |
| `round-skips-failed-peer` | `AskIsDue <- RoundSkipsFailed`: the round leaves out a peer taken as failed | `HeardAgain` violated: the path is whole again and the peer is never asked |
| `any-datagram-answers` | `AnswersUpTo <- AnyDatagramAnswers`: any datagram of the peer's ends the asking | `StoppedIsFailed` violated: an answer said before the peer stopped comes after a later ask and ends the asking, and the peer is taken as failed a tick later than it may be |

The last three fail no other property: on the world `1-stop-1-restart-1-lost`, with the property each is to fail left out, all the others hold.

What the rule that `any-datagram-answers` breaks is for (an ask is answered only by a datagram that echoes it or a later stamp, and the asking ends only when the latest ask is answered) is how soon a peer that stopped is taken as failed, not whether it is: without it that comes later, for the round asks again.

Writing the model found two things:

- With nothing that makes the observer ask again when the ask is due, with one datagram lost the peer is taken as failed. The model has it as: the clock does not go past the time an ask is due (`ClockTicks`). For the code this is the constraint that what is due is seen at its time, whatever else comes in.
- The longest wait before an ask is said again is `LongestRetryWait`, (FailureTimeout - 2 MaxTransit) / (MaxLosses + 1), so that with `MaxLosses` datagrams lost in a row one ask is still answered within the timeout, however far the doubling has gone. With the timeout itself as the longest wait (what the code has) the same holds only while the timeout is many times the first interval.

## Not in this cut

- who goes round: here the one observer does. That what one node hears comes to all is `../node-liveness/`'s;
- the last two properties with a datagram late, or from a moment later than the clock leaves room for;
- a datagram that carries only part of what a node says (each part stands with the echo of the datagram that carried it);
- losses in a row: `MaxLosses` bounds the datagrams lost in the whole behaviour, and once something befell the peer or the path (`had_fault`) the peer may be taken as failed in that asking;
- a peer that speaks first, with no echo (a hint, not evidence);
- the observer's own restart; several peers and "every node is fresh or taken as failed";
- nodes taken as failed at once, and all taken back when one of them is heard.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh evidence/peer-records/worlds/1-lost
```
