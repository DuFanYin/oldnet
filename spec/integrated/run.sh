#!/bin/bash
# Run TLC on one configuration: ./run.sh <tag> [more TLC options] (<tag>.cfg in this directory).
# Run it inside the oldnet container: docker exec -w $PWD oldnet ./run.sh <tag>
# Low priority on four pinned cores, so that it does not disturb timing runs; ../ideal is on the
# library path for the refinement of Ideal.
set -e
cd "$(dirname "$0")"
tag=$1; shift
exec nice -n 19 taskset -c ${TLC_CPUS:-6,7,38,39} \
  java -Xmx16g -XX:+UseParallelGC -DTLA-Library=../ideal -cp /opt/tla/tla2tools.jar tlc2.TLC \
  -workers 4 -deadlock -noGenerateSpecTE -metadir /tmp/tlc-integrated-$tag -config $tag.cfg "$@" Integrated.tla
