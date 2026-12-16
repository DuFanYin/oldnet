# spec/

TLA+ specifications of the protocol (work in progress, branch `b-algorithm`).

## Layout

- `ideal/Ideal.tla`: the top-level specification. It says only what the client of a request may observe: its tokens, in order, each equal to the reference token, and (given a world that stays feasible) all of them. Every specification of the protocol is to refine it.
- `sysmodel/`: the current protocol at the abstraction of the exhaustive checker (no time and no messages, only the order of events), translated from that checker so that both explore the same states. `sysmodel/SysProps.tla` adds the properties (safety, liveness under a feasible world) and the refinement of `Ideal`, each with a broken variant that is caught.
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
