#!/bin/bash
# Run TLC on one configuration: [MOD=SysProps] ./run.sh <tag> [more TLC options]
# (<tag>.cfg in this directory). Run it inside the oldnet container, e.g.
#   docker exec -w $PWD oldnet ./run.sh p1-n3f1-cp01
# TLC runs at low priority on four pinned cores so that it does not disturb timing runs.
# Deadlock checking is off: legitimate end states have no successors; Z2 is the invariant NoZ2.
# A counterexample is printed in the output (no trace module is written).
set -e
cd "$(dirname "$0")"
tag=$1; shift
mod=${MOD:-SysModel}   # the module to check: SysModel, or SysProps for the properties
exec nice -n 19 taskset -c ${TLC_CPUS:-6,7,38,39} \
  java -Xmx16g -XX:+UseParallelGC -DTLA-Library=../ideal -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers 4 -deadlock -noGenerateSpecTE -metadir /tmp/tlc-sysmodel-$tag -config $tag.cfg "$@" $mod.tla
