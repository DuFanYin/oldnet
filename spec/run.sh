#!/bin/bash
# Run TLC on one configuration: [TLC_CPUS=<list>] spec/run.sh <layer>/<model>/<worlds|broken>/<name>[.cfg] [more TLC
# options] (the path from this directory). Run it inside the oldnet container, e.g.
#   docker exec -w $PWD oldnet spec/run.sh 2-decisions/keep/worlds/g2n3-quiet
# A world is checked on the model (<model>/<Model>.tla); a broken one on the model's broken variants
# (<model>/broken/<Model>Broken.tla, which extends the model), one of which the configuration swaps in.
# TLC runs at low priority, pinned to the CPUs in TLC_CPUS (a taskset list), with one worker per CPU. The
# default, 8-15,40-47, is 8 cores and their hyperthreads; the container must have them. Deadlock checking is
# off: a state where nothing more happens is legitimate (a request finished, every shard with a node and the faults spent).
# The model's directory, 1-observed/ideal/ (for the refinement of Ideal) and common/ (what several models share)
# are on the library path. A counterexample is printed in the output.
set -e
cd "$(dirname "$0")"
spec=$PWD
cfg=${1%.cfg}; shift
kind=$(basename "$(dirname "$cfg")")
dir=$(dirname "$(dirname "$cfg")")
model=$(basename "$dir")
name=$(basename "$cfg")
case $kind in
  worlds) module=${model^} ;;
  broken) module=${model^}Broken ;;
  *) echo "run.sh: $cfg is not <layer>/<model>/worlds/<name> or <layer>/<model>/broken/<name>" >&2; exit 2 ;;
esac
[[ -f $spec/$dir/${model^}.tla ]] || { echo "run.sh: no model $dir/${model^}.tla" >&2; exit 2; }
cd "$(dirname "$cfg")"
[[ $kind == worlds ]] && cd ..
cpus=${TLC_CPUS:-8-15,40-47}
workers=0
IFS=, read -ra parts <<< "$cpus"
for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then workers=$((workers + ${p#*-} - ${p%-*} + 1)); else workers=$((workers + 1)); fi
done
exec nice -n 19 taskset -c "$cpus" \
  java -Xmx8g -XX:+UseParallelGC -DTLA-Library="$spec/$dir:$spec/1-observed/ideal:$spec/common" \
  -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers "$workers" -deadlock -noGenerateSpecTE -metadir "/tmp/tlc-$model-$kind-$name" \
  -config "$spec/$cfg.cfg" "$@" "$module.tla"
