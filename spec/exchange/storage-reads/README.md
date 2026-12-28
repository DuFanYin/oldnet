# spec/exchange/storage-reads/

`StorageReads.tla` checks how a node provides a value that is in its storage, and how the fetcher goes by what it says meanwhile. `../fetch` checks whom the fetcher asks and when it switches, with the value in the providers' memory; what a read adds is that it takes time, more than any number of asks and answers.

## The model

One fetcher, one value of `PieceCount` pieces, and nodes that hold it in their storages from the start. Every node answers (`Fetch` has those that do not).

- **Pieces.** Each is a datagram by itself, with no words; asks and answers are datagrams of their own. At most `MaxLosses` of them all are lost, each by itself: the words and not the piece after them, or the piece and not the words. The fetcher asks again as often as it likes, for the pieces it lacks; a node sends the first `WindowPieces` of them on an ask, right after its answer, and so a lost one again right after the next answer.
- **The read.** A node has room for one thing read for others at a time (`read_room`): the value, or something another asked for, of which up to `MaxOthersAhead` wait before the value (`others_ahead`), and others go on asking for ever. A read ends, after any time (`EndRead`), or fails, at most `MaxFailedReads` times (`ReadFails`): the node then does not hold the value and says so. The fetcher's ask is kept till the value is read (`is_ask_kept`; that places are bounded is `../ask-places`'), and what is read goes to whoever has an ask kept.
- **Four answers.** The node does not hold the value; it holds it, and so much is before it; it holds it, and what goes out next is **being read** still, the value or what is before it; it is **sending** it.
- **Kept.** What was read stays in memory, its last piece sent, until the fetcher's next ask would have come (`NoLongerNeeded`).
- A node may come to withhold the value (`Withhold`, at most `MaxWithholds`): it reads it and says it is sending it, and nothing gets through.

The fetcher's rule is `Fetch`'s, with what a read adds. Of two answers that say the value is held, between which the node provided no piece and said no less before the value, the second moves the node to the end of the round (`NoProgress`). But:

| rule | why |
|---|---|
| an answer that says "being read" is not compared, and none is compared with it | a read brings no byte while it lasts and ends by itself; the uplink has nothing of it to send until then |
| two answers are compared when the fetcher is to ask again, not as it hears the second (`ComparesAtNextAsk`, `ComparisonDue`); and switching is asking the next, one act (`Ask`) | what followed the first may be lost, and is sent again after the second: by the next ask it has come. One datagram lost moves no node that provides. Were switching and asking the next two acts, a late word of the node switched from would make it one that provides again in between, each time: `Fetched` failed so on `2-nodes-1-withholds`, 36 states, before this was put right |
| a piece the node provided counts, though the same came of another node first | it says what the node does, not what the fetcher lacked |
| the comparison begins anew when the fetcher comes to a node from another | what the node said before may be long ago: it may have dropped the value since, and have others before it |

That two answers compared are far enough apart for the uplink to have sent something is `Fetch`'s premise, taken here as it is there. So is, beside it, that the next ask is late enough for what a node sends right after its answer to have come (`NextAskIsLateEnough`).

## Properties

| property | what it says |
|---|---|
| `Fetched` | a value that a node goes on holding in its storage, and provides, is taken, however long the reads |
| `NoNeedlessSwitch` | the fetcher never moves to the end of the round a node that would provide it the value, but where two datagrams were lost since the first of the two answers it compares |

## Results

TLC with 8 workers on 4 cores.

Every world checks `TypeOK`, `NoNeedlessSwitch` and `Fetched`.

| world | what it is | distinct states | time |
|---|---|---:|---:|
| `worlds/2-nodes-3-pieces` | two nodes, a value of three pieces, one sent on an ask; nothing of others before it, no fault | 42,268 | 3 s |
| `worlds/2-nodes-1-lost` | two nodes, a value of two pieces, one thing of others before it at a time; one datagram lost | 3,738,048 | 2 min 57 s |
| `worlds/2-nodes-1-withholds` | one node comes to withhold the value: it reads it, says it is sending it, and nothing comes | 3,699,246 | 3 min 31 s |
| `worlds/2-nodes-1-failed-read-1-lost` | one read fails, and one datagram is lost | 6,166,752 | 5 min 28 s |
| `worlds/2-nodes-1-withholds-1-lost` | `2-nodes-1-withholds` with nothing of others before the value, and one datagram lost | 180,597 | 8 s |
| `worlds/1-node-2-lost` | one node; one thing of others before the value at a time; two datagrams lost | 15,898 | 1 s |
| `worlds/2-nodes-2-lost` | two nodes, nothing of others before the value; two datagrams lost | 508,440 | 20 s |
| `worlds/2-nodes-1-ahead-2-lost` | two nodes, one thing of others before the value at a time, two datagrams lost; a value of one piece (2 workers) | 12,612,696 | 25 min 47 s |

With two datagrams lost a node that provides may be switched from (checked apart, on two nodes with one thing of others before the value: 16 states): a piece after each of two answers; or a piece and the ask for it, so that the value is dropped from the node's memory and is to be read again, behind what others asked for. It costs an ask of another node: `Fetched` holds. Those two nodes with that and two datagrams lost all at once are checked whole with a value of one piece (`2-nodes-1-ahead-2-lost`); with two pieces they were not, 13 million states and more, none against a property, when it was stopped. What two pieces add, a piece after each of two answers, is `2-nodes-2-lost`'s, with nothing before the value.

Each broken variant, in `broken/StorageReadsBroken.tla`, swapped in by a configuration of `broken/`, fails the property its configuration names:

| configuration | swapped in | result |
|---|---|---|
| `reading-not-said` | a node says "sending" while it still reads | `NoNeedlessSwitch` violated, 8 states |
| `reading-not-said-sent-to-current-only` | the same, and what is read for a fetcher that switched is dropped | `Fetched` violated, 40 states |
| `says-reading-while-sending` | one word for reading and for sending, which the fetcher takes for going on | `Fetched` violated, 17 states |
| `drops-read-once-sent` | what was read is dropped as it is sent | `NoNeedlessSwitch` violated, 19 states |
| `drops-read-once-sent-1-withholds` | the same, on `2-nodes-1-withholds` | `Fetched` violated, 20 states |
| `compares-as-it-hears` | the fetcher compares two answers as it hears the second, on `2-nodes-1-lost` | `NoNeedlessSwitch` violated, 14 states: one piece lost after the first answer, and it is not sent again yet |
| `counts-only-missing-pieces` | a piece another sent first is not counted as given, on `2-nodes-3-pieces` | `NoNeedlessSwitch` violated, 19 states |
| `compares-across-stays` | a node come back to is compared with what it said in the round before | `NoNeedlessSwitch` violated, 26 states |

## Rules with no variant

That the fetcher asks for the pieces it lacks alone, and that what a node reads for others is bounded, cost bytes and memory when broken, which nothing here counts.

## Running

```
docker exec -w $PWD oldnet env TLC_CPUS=0-7,32-39 spec/run.sh exchange/storage-reads/worlds/2-nodes-1-lost
```
