# spec/

TLA+ specifications of the protocol.

## Layout

- `ideal/Ideal.tla`: the top-level specification. It says only what the requester of a request may observe: its tokens, in order, each equal to the reference token, and (given a world that stays feasible) all of them. Every specification of the protocol is to refine it.
- `integrated/Integrated.tla`: the protocol, one request as a graph of named values, with faults, the client's two decisions (assign, recompute) and the window of kept values, in one model with no exceptions (no time and no messages, only the order of events). It checks safety, liveness under a feasible world and the refinement of `Ideal`, and each rule has a broken variant that is caught ([integrated/README.md](integrated/README.md)).
- `succession/Succession.tla`: which node holds the client's role. A node takes the role over when it no longer hears a client and none before it in the request's order holds it, and a client yields to one before it; with a network that cuts and heals, and nodes that stop, there is in the end one client exactly, once the world stays feasible (a client node and a full set of compute nodes up). Each rule has a broken variant that is caught.
- `toy/PullOne.tla`: a toy to try the tools on.

## Tools

The tools run on the JVM inside the `oldnet` container (installed by hand, not in the Dockerfile yet):

- Java: `openjdk-21-jre-headless` (apt).
- TLC and SANY: `/opt/tla/tla2tools.jar` (latest release of tlaplus/tlaplus).
- Apalache: `/opt/apalache-0.63.0/bin/apalache-mc`.

TLC runs at low priority on pinned cores, so that it does not disturb timing runs:

```
docker exec -w $PWD oldnet nice -n 19 taskset -c 22,23,54,55 \
  java -Xmx16g -XX:+UseParallelGC -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers 4 -metadir /tmp/tlc-meta -config X.cfg X.tla
```

## The toy

`toy/PullOne.tla`: one value is pulled over a link that may lose messages; `Safe` (a held copy equals the made value) holds, `Gets` (the taker eventually holds it) holds under strong fairness of delivery; `PullOneBroken.cfg` lets the taker make up a value and TLC reports the violation of `Safe`.
