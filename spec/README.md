# spec/

TLA+ specifications of the protocol.

## Layout

Three models:

- `ideal/Ideal.tla`: the top-level specification. It says only what the requester of a request may observe: its tokens, in order, each equal to the reference token, and (given a world that stays feasible) all of them. Every specification of the protocol is to refine it.
- `integrated/Integrated.tla`: the protocol, one request as a graph of named values, with faults, the coordinator's two decisions (assign, recompute) and retention, in one model with no exceptions (no time and no messages, only the order of events). It checks safety, liveness under a feasible world and the refinement of `Ideal`, and each rule has a broken variant that is caught ([integrated/README.md](integrated/README.md)).
- `succession/Succession.tla`: which node holds the coordinator's role. A node takes the role over when it no longer hears a coordinator and none before it in the request's order holds it, and a coordinator steps down for one before it; with a network that cuts and heals, and nodes that stop, there is in the end one coordinator exactly, once the world stays feasible (a coordinator node and a full set of compute nodes up). Each rule has a broken variant that is caught ([succession/README.md](succession/README.md)).

Around a model, by kind:

- `<model>/worlds/`: the configurations the model must pass, one world each. A world is named for its shape (`g2n3`: two stages, three nodes; `g1p2n3`: one stage of two shards) and for what it changes (`g2n3-wipe`: one storage wipe); `-live` checks liveness in the same world.
- `<model>/broken/`: the model's broken variants, in one module that extends it (`IntegratedBroken.tla`, `SuccessionBroken.tla`), and a configuration for each, named for the variant it swaps in (`Op <- Other`) on a world. Each must be caught.

What checks the code against `Integrated`, in `conformance/` ([conformance/README.md](conformance/README.md)):

- `code.tsv`: where each name of `Integrated.tla` is in the code (`tests/spec_names.py` checks it);
- `Trace.tla`, `TraceGen.tla` and `trace.py`: a run's trace, checked against `Integrated`.

## Tools

The tools run on the JVM inside the `oldnet` container (installed by hand, not in the Dockerfile yet):

- Java: `openjdk-21-jre-headless` (apt).
- TLC and SANY: `/opt/tla/tla2tools.jar` (latest release of tlaplus/tlaplus).

`run.sh` runs TLC on one configuration, at low priority on pinned cores, so that it does not disturb timing runs:

```
docker exec -w $PWD oldnet spec/run.sh integrated/worlds/g2n3
```

It takes the configuration's path from this directory, checks a world on the model and a broken one on the model's broken variants, and pins TLC to the CPUs in `TLC_CPUS` (a `taskset` list; default `8-15,40-47`, one whole CCD; the container must have them), with one worker a CPU. Deadlock checking is off: a state where nothing more happens is legitimate (a finished request, a held role with the faults spent).
