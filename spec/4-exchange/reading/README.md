# spec/4-exchange/reading/

`Reading.tla` checks how a node gives a value that is in its storage, and how the asker goes by what it says meanwhile. `../taking` checks whom the asker asks and when it moves on, with the value in the givers' memory; what a read adds is that it takes time, more than any number of asks and answers.

## The model

One asker, one value of `PIECES` pieces, and nodes that hold it in their storages from the start. Every node answers (`Taking` has those that do not).

- **Pieces.** Each is a datagram by itself, with no words; asks and answers are datagrams of their own. At most `LOSSES` of them all are lost, each by itself: the words and not the piece after them, or the piece and not the words. The asker asks again as often as it likes, for the pieces it lacks; a node sends the first `WINDOW` of them on an ask, right after its answer, and so a lost one again right after the next answer.
- **The read.** A node has room for one thing read for others at a time (`room`): the value, or something another asked for, of which up to `Q` wait before the value (`before`), and others go on asking for ever. A read ends, after any time (`Read`), or fails, at most `BREAKS` times (`ReadFails`): the node then lacks the value and says so. The asker's ask is kept till the value is read (`place`; that places are bounded is `../places`'), and what is read goes to whoever has an ask kept.
- **Four answers.** The node lacks the value; it holds it, and so much is before it; it holds it, and what goes out next is **being read** still, the value or what is before it; it is **sending** it.
- **Kept.** What was read stays in memory, its last piece sent, until the asker's next ask would have come (`Over`).
- A node may come to withhold the value (`Withhold`, at most `WH`): it reads it and says it is sending it, and nothing gets through.

The asker's rule is `Taking`'s, with what a read adds. Of two answers that say the value is held, between which the node gave no piece and said no less before the value, the second moves the node to the end of the turn (`Idle`). But:

| rule | why |
|---|---|
| an answer that says "being read" is not compared, and none is compared with it | a read brings no byte while it lasts and ends by itself; the uplink has nothing of it to send until then |
| two answers are compared when the asker is to ask again, not as it hears the second (`AtNextAsk`, `Due`); and moving on is asking the next, one act (`Ask`) | what followed the first may be lost, and is sent again after the second: by the next ask it has come. One datagram lost moves no node that gives. Were moving on and asking the next two acts, a late word of the node left would make it one that gives again in between, each time: `Taken` failed so on `n2-withholds`, 36 states, before this was put right |
| a piece the node gave counts, though the same came of another node first | it says what the node does, not what the asker lacked |
| the comparison begins anew when the asker comes to a node from another | what the node said before may be long ago: it may have let the value go since, and have others before it |

That two answers compared are far enough apart for the uplink to have sent something is `Taking`'s premise, taken here as it is there. So is, beside it, that the next ask is late enough for what a node sends right after its answer to have come (`Late`).

## Properties

| property | what it says |
|---|---|
| `Taken` | a value that a node goes on holding in its storage, and gives, is taken, however long the reads |
| `NoNeedlessMove` | the asker never moves to the end of the turn a node that would give it the value, but where two datagrams were lost since the first of the two answers it compares |

## Results

TLC with 8 workers on 4 cores.

Every world checks `TypeOK`, `NoNeedlessMove` and `Taken`.

| world | what it is | distinct states | time |
|---|---|---:|---:|
| `worlds/n2-three` | two nodes, a value of three pieces, one sent on an ask; nothing of others before it, no fault | 42,268 | 3 s |
| `worlds/n2-loss` | two nodes, a value of two pieces, one thing of others before it at a time; one datagram lost | 3,738,048 | 2 min 57 s |
| `worlds/n2-withholds` | one node comes to withhold the value: it reads it, says it is sending it, and nothing comes | 3,699,246 | 3 min 31 s |
| `worlds/n2-breaks` | one read fails, and one datagram is lost | 6,166,752 | 5 min 28 s |
| `worlds/n2-withholds-loss` | `n2-withholds` with nothing of others before the value, and one datagram lost | 180,597 | 8 s |
| `worlds/n1-losses` | one node; one thing of others before the value at a time; two datagrams lost | 15,898 | 1 s |
| `worlds/n2-losses` | two nodes, nothing of others before the value; two datagrams lost | 508,440 | 20 s |
| `worlds/n2-queued-losses` | two nodes, one thing of others before the value at a time, two datagrams lost; a value of one piece (2 workers) | 12,612,696 | 25 min 47 s |

With two datagrams lost a node that gives may be moved on from (checked apart, on two nodes with one thing of others before the value: 16 states): a piece after each of two answers; or a piece and the ask for it, so that the value is let go from the node's memory and is to be read again, behind what others asked for. It costs an ask of another node: `Taken` holds. Those two nodes with that and two datagrams lost all at once are checked whole with a value of one piece (`n2-queued-losses`); with two pieces they were not, 13 million states and more, none against a property, when it was stopped. What two pieces add, a piece after each of two answers, is `n2-losses`'s, with nothing before the value.

Each broken variant, in `broken/ReadingBroken.tla`, swapped in by a configuration of `broken/`, fails the property its configuration names:

| configuration | swapped in | result |
|---|---|---|
| `reading-not-said` | a node says "sending" while it still reads | `NoNeedlessMove` violated, 8 states |
| `reading-not-said-read-for-nobody` | the same, and what is read for an asker that moved on is let go of | `Taken` violated, 40 states |
| `giving-is-one-word` | one word for reading and for sending, which the asker takes for going on | `Taken` violated, 17 states |
| `let-go-once-sent` | what was read is let go of as it is sent | `NoNeedlessMove` violated, 19 states |
| `let-go-once-sent-withholds` | the same, on `n2-withholds` | `Taken` violated, 20 states |
| `compares-as-it-hears` | the asker compares two answers as it hears the second, on `n2-loss` | `NoNeedlessMove` violated, 14 states: one piece lost after the first answer, and it is not sent again yet |
| `counts-only-new` | a piece another sent first is not counted as given, on `n2-three` | `NoNeedlessMove` violated, 19 states |
| `compares-with-long-ago` | a node come back to is compared with what it said in the turn before | `NoNeedlessMove` violated, 26 states |

## Rules with no variant

That the asker asks for the pieces it lacks alone, and that what a node reads for others is bounded, cost bytes and memory when broken, which nothing here counts.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh 4-exchange/reading/worlds/n2-loss
```
