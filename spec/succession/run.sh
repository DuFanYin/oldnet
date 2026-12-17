#!/bin/bash
# Run TLC on one configuration: [TLC_CPUS=<list>] ./run.sh <tag> [more TLC options] (<tag>.cfg in this directory).
# Run it inside the oldnet container, e.g.
#   docker exec -w $PWD oldnet ./run.sh s-n4
# TLC runs at low priority, pinned to the CPUs in TLC_CPUS (a taskset list), with one worker per CPU; the
# module is tiny, so two CPUs are plenty. Deadlock checking is off: a state where nothing more happens is
# legitimate (the role is held, the faults are spent).
set -e
cd "$(dirname "$0")"
tag=$1; shift
mod=${MOD:-Succession}
cpus=${TLC_CPUS:-0,1}
workers=0
IFS=, read -ra parts <<< "$cpus"
for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then workers=$((workers + ${p#*-} - ${p%-*} + 1)); else workers=$((workers + 1)); fi
done
exec nice -n 19 taskset -c "$cpus" \
  java -Xmx16g -XX:+UseParallelGC -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers "$workers" -deadlock -noGenerateSpecTE -metadir /tmp/tlc-succession-$tag -config $tag.cfg "$@" $mod.tla
