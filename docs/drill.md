# The drill

`swarm-drill` (`swarm/drill/`) runs the protocol cores of a whole run in one process: every node's `Core` (`swarm/core/`), a client, a made-up network, made-up compute and virtual time. One thread, one queue of events ordered by time; every random draw comes from the seed, so the same seed gives the same run, event for event. A run of 1024 nodes with half of them killed takes a minute or two of real time, so the rules of the distributed layer can be tried on hundreds of seeds and on faults no test bench can make.

What is real in it: the rules (every line of `swarm/core/` is what the node processes will run). What is made up: the network (links with a delay and a rate, access switches and a core switch, TCP that holds messages while a pair cannot reach each other and resets after 20 s, UDP that drops them), and the model (a sequence's state is a hash; a step's partial sums, hidden state and token are hashes of what went in, so any node computing a seat's step gives the same bits, and the tokens do not depend on timing).

## One run

```bash
docker exec swarm ./build/swarm-drill --spares 64 --requests 2 --n-gen 16 --seconds 1200 --settle 90 \
    --redundancy --seed 1 --fault killrand:0.50@20
```

224 seats (14 groups of 16), two nodes each, and `--spares` idle nodes: 512 nodes with 64, 1024 with 576. Faults (`--fault`, any number):

| fault | what |
|---|---|
| `kill:N@T` | node N's power off at T seconds: its packets vanish |
| `reset:N@T` | the same, its peers' connections reset at once |
| `killrand:F@T` | a fraction F of the nodes, picked by the seed |
| `stop:N@T1-T2` | node N stopped (its kernel still takes messages), then running again |
| `cut:N@T1-T2` | node N's link down |
| `flap:N@T1-T2/P` | node N's link down for P seconds, up for P seconds, and so on |
| `leaf:L@T1-T2`, `core@T1-T2` | an access switch, the core switch down |
| `part:A-B@T1-T2` | nodes A..B on a side of their own (the client is on the other) |
| `sever:A-B\|C-D@T1-T2` | nodes A..B and C..D cannot reach each other, both reach everyone else |

A run passes when every request got its tokens; no core logged `WRONG`; the members of a seat that ended a sequence at its end did so with the same state, bit for bit (a member that hears of the end while behind, having been cut off, has no end state: it is counted apart as `ends behind`, and in a run without faults there is none); and, after the faults, every seat has one primary that is up and knows it, its members agree with it, the primaries that send to it know it, every node's storage record is what its storage holds and every node has it (`--redundancy`: and every seat has its copies again).

The line `drill: this seed: ...` gives the time, the longest pause between two tokens, and what the cores did to recover (counted from their logs: `takes over`, `claims:`, `computed again`, `keeps its seat`, ...). A run that did not finish says where each sequence waits: the owner's word of it, then the seats that are behind, each with what its primary has, what it is doing, and what the seat before it keeps for it. `--verbose` prints every core's log with the virtual time. `--twice` runs the seed again and compares every event; `--other-seed S` runs another seed and compares the tokens.

`--suite faults` and `--suite net` run the single faults and the network's faults against one run without faults.

## The matrix

```bash
docker exec swarm python3 -m lab.drill --list                       # the scenarios
docker exec swarm python3 -m lab.drill                              # all of them, 8 seeds, 512 nodes
docker exec swarm python3 -m lab.drill --nodes 1024 --seeds 100 --jobs 16 kill-50 half-60s
```

`lab/drill.py` runs scenarios by seeds, several runs at a time, and prints one row for each scenario: runs passed, the longest pause (median and worst over the seeds), how often a sequence was computed again from its start, seats claimed, seats kept by the node that had their state. A run also has to give the tokens of the run without faults. Every run's output is kept in `runs/drill/<stamp>/`, and a run that fails is listed with its command line, which reproduces it exactly.

## What the numbers mean

- **Longest pause**: the longest time between two tokens of a request (a run that did not finish: until its end). Without faults it is the time of the first token of the second request.
- **Computed again**: the owner started a sequence again from its start, in a new round. This happens when no node has a seat's state any more (the seat was claimed), once for a loss, however many seats were lost in it.
- **Claimed**: a seat none of whose members was doing it was taken by a node that read its share (150 beats and more, and longer when the share is copied over the network first). The pause after a mass loss is mostly this.
- **Kept**: two nodes were both a seat's primary (two sides of a partition; a node taken for gone that was not), and the one with more of the sequences' state kept the seat.

## Known limits, as the drill shows them

- `sever`: when two sets of nodes cannot reach each other while every other node reaches both, no node is gone as far as anyone can tell, and no seat changes hands; a pass that has to cross between the two sets waits until they reach each other again. The pause is the fault's length plus about 2.5 s; nothing is computed again.
- After a partition longer than a share takes to read, the side without the client has claimed seats whose members were all on the other side; when it heals those claims are undone (the members kept the state), and the nodes that claimed go back to idle with the share in their storage.
- A seat that changes its primary in the middle of a prompt piece costs a round: a prompt piece's partial sums are too big to keep, so a primary that was not the seat's when they were sent cannot have them, and the sequence is computed again. In the seconds after a partition heals, while the seats with two primaries are settled, a round the owner starts can be cut short this way more than once (`computed again` several times within a few seconds); each costs what was computed of it.
- After a mass loss the pause is the time to copy and read shares: the seats are found and claimed within seconds, and the round starts when the last of them has read its share. With half of 512 nodes killed about a third of the claimed seats have no node storing them left without a seat, and are copied over the network first, sharing the links.
