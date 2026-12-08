# Survival results

What swarm does under faults ([survival.md](../survival.md) is how it works). Every run below is bit for bit: the tokens are those of the same layout without faults, the members of each seat that reach the end of a sequence end with the same state, one node was primary of each (seat, generation), and a node that came back after it was declared dead was fenced. `lab.suite` runs them again (2026-12-09; about 10 minutes for the node processes, 15 for the emulated nodes):

```bash
docker exec swarm uv run -m lab.suite                  # basics, faults, chaos (node processes)
docker exec -u root swarm uv run -m lab.suite net      # 32 emulated nodes
```

Pauses are the longest time between two tokens, wall clock. These runs check what the nodes do, not how fast a device would do it: node processes run at the host's speed, and the emulated nodes too (time dilation 1, no memory bandwidth caps, no CPU padding). A beat is 100 ms. Nodes load their shares from the model's files on a RAM disk (2-4 s a load).

## Node processes

8 processes in the container: 2 split groups of 2 seats, 2 copies of each; 12 processes for 3 copies. 64 tokens, the fault 2 s after the client starts (`configs/scenarios/faults/`).

| fault | longest pause | what happened |
|---|---|---|
| a primary dies while decoding (last group, group 0, the owner) | 0.26-0.40 s | detection about 0.28 s, the vote 0-1 ms, the rest computing again |
| a primary dies during a prompt | 0.09 s between tokens | the new primary finds a prompt piece's partial sum not kept: the sequence is computed again once |
| a copy dies | 0.09 s | the primary drops it |
| two primaries of one group, one after the other | 0.56 s | two takeovers |
| both members of a seat (L2), seat 0 included | 6.5 s | waiting 2 s, the vote 1 ms, loading the share 2.0-2.4 s, the sequence computed again |
| a node cut off, or stopped for 2 s, and back | 0.85-0.94 s | detection about 0.86 s: a stopped process's kernel still accepts connections, so the probe waits its whole 0.5 s; the old primary is fenced when back |
| a node stopped for 0.2 s | 0.26 s | no change: slow is not dead |
| two of three copies die | 0.34 s | a node storing the seat is donated, loads it, takes the snapshots and joins |
| a primary off its group's access switch (two switches, told to the nodes) | 0.37 s | after the takeover the seat goes back, between two steps, to the copy on the group's switch |

Without faults (a pipeline, split layers, split layers with 2 copies, 3 copies with stored shares and requests two at a time): bit for bit, no change of any entry.

## Faults at random

12 processes (2 groups of 2 seats, 3 copies, 2 stored shares), a fault about every 4 s from 2 s to 60 s (a cut healed after 1-4 s, a stop of 0.1-2.5 s, at most 2 kills of different seats), 40 requests two at a time (`configs/scenarios/chaos/`). At the end every seat must have min(target, live nodes / seats) members alive and be stored on min(copies x stored shares, live nodes) live nodes.

| seed | requests bit for bit | what happened | longest pause |
|---|---|---|---|
| 1 | 40 of 40; redundancy back | 1 takeover, 1 sequence computed again, 12 copies dropped, 11 nodes fenced, 12 joined again, 9 shares stored again | 0.68 s |
| 2 | 40 of 40; redundancy back | 2 takeovers, 10 copies dropped, 10 fenced, 11 joined again, 10 shares stored again | 2.1 s |

The watchdog never fired in these runs. Run again later the same day, seed 1 paused 15 s once: seat 2's primary dropped a copy that was cut off and was cut off itself 2.4 s later; its last copy took over alone, and two sequences in flight made no progress until the owner's watchdog computed them again after 100 beats (every request still bit for bit). The same faults paused 0.68 s before, so it depends on timing; finding why the takeover did not go on is the next fix of the protocol. Two faults of the protocol these runs found are fixed: an idle node could agree to join two seats at once (it took one seat's snapshots into the other's share and stayed joining); the end of a sequence could be lost when the next seat's primary died just then (the new primary never freed the sequence).

## 32 emulated nodes

Four access switches of 8 nodes each; split layers over 4 (16 seats), 2 copies, 2 stored shares; CCD 0 and 1, 1.9 GiB per node (`configs/scenarios/net/`).

| fault | longest pause | what happened |
|---|---|---|
| none | 158 ms/token | every seat stays at generation 1 |
| an access switch cut off for 5 s (tree) | 1.08 s | the copies of 8 seats take over in parallel (detection about 0.85 s, the vote about 9 ms); the 8 nodes cut off cannot reach a majority and change nothing; back, all 8 are fenced, return idle as their second incarnation, and 4 join seats again |
| the tree's core switch down for 2 s | 3.4 s | the four access switches cut off from each other: no proposal gets a majority, nothing changes while the core is down. Right after it is back, 11 primaries drop their copy and the copies are fenced and join again (below) |
| the 8 nodes of one access switch killed (tree) | 0.27 s | 8 primaries each drop their dead copy (detection about 0.35 s, the vote about 9 ms) |
| a spine switch down (leaf-spine) | none (0.20 s) | the access switches next to it move to the other spine at once: no suspicion, no change |
| a ring's link down | 1.7 s | 1 s of convergence and TCP's retransmission; 7 proposals fail, no change that was not needed |

After the core comes back, a primary that had suspected its copy throughout probes it once more: a probe that started while the network was still down times out just after it is back, and the vote right after gets a majority from the primary's own side. The copy was unreachable while the primary could reach a majority, so dropping it is safe (every check passes), but not needed: the copy is back a moment later and has to load its share again. Before 2026-12-09 the same run changed nothing, by timing: the primaries were also busy replacing their voters, whose grace had run out because the nodes had finished loading at very different times; now they load in 2-4 s and together. A proposal that follows a partition should probe again once it has a majority; that is the next change to the control plane.

## Not measured yet

- Pauses and speed at a device's speed (time dilation, bandwidth caps, CPU padding), with copies against without.
- The final layout: 224 seats of Milk-V Duo 256M nodes, 512 to 1024 nodes, a fraction of them killed at once.
