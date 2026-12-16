#!/bin/bash
# Run TLC on one configuration: [MOD=SysProps] [TLC_CPUS=<list>] ./run.sh <tag> [more TLC options]
# (<tag>.cfg in this directory). Run it inside the oldnet container, e.g.
#   docker exec -w $PWD oldnet ./run.sh p1-n3f1-cp01
# TLC runs at low priority, pinned to the CPUs in TLC_CPUS (a taskset list such as 8-15,40-47),
# with one worker per CPU. The default, 4-7,36-39 (4 cores and their hyperthreads), is in the
# container as it usually is (0-7,32-39). With the container widened to 0-23,32-55 there are two
# lanes of 8 cores and their hyperthreads, A 8-15,40-47 and B 16-23,48-55: two runs at once.
# Deadlock checking is off: legitimate end states have no successors; Z2 is the invariant NoZ2.
# A counterexample is printed in the output (no trace module is written).
set -e
cd "$(dirname "$0")"
tag=$1; shift
mod=${MOD:-SysModel}   # the module to check: SysModel, or SysProps for the properties
cpus=${TLC_CPUS:-4-7,36-39}
workers=0
IFS=, read -ra parts <<< "$cpus"
for p in "${parts[@]}"; do
  if [[ $p == *-* ]]; then workers=$((workers + ${p#*-} - ${p%-*} + 1)); else workers=$((workers + 1)); fi
done
exec nice -n 19 taskset -c "$cpus" \
  java -Xmx16g -XX:+UseParallelGC -DTLA-Library=../ideal -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers "$workers" -deadlock -noGenerateSpecTE -metadir /tmp/tlc-sysmodel-$tag -config $tag.cfg "$@" $mod.tla
