#!/bin/bash
# Run TLC on one configuration: [TLC_CPUS=<list>] ./run.sh <tag> [more TLC options] (<tag>.cfg in this
# directory). Run it inside the oldnet container, e.g.
#   docker exec -w $PWD oldnet ./run.sh i-g2n3
# TLC runs at low priority, pinned to the CPUs in TLC_CPUS (a taskset list), with one worker per CPU.
# The default, 8-15,40-47, is 8 cores and their hyperthreads; the container must have them. Deadlock
# checking is off: a finished request has no successors. ../ideal is on the library path for the
# refinement of Ideal. A counterexample is printed in the output.
set -e
cd "$(dirname "$0")"
tag=$1; shift
cpus=${TLC_CPUS:-8-15,40-47}
workers=0
IFS=, read -ra parts <<< "$cpus"
for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then workers=$((workers + ${p#*-} - ${p%-*} + 1)); else workers=$((workers + 1)); fi
done
exec nice -n 19 taskset -c "$cpus" \
  java -Xmx16g -XX:+UseParallelGC -DTLA-Library=../ideal -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers "$workers" -deadlock -noGenerateSpecTE -metadir /tmp/tlc-integrated-$tag -config $tag.cfg "$@" Integrated.tla
