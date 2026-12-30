#!/bin/bash
# tests/work_counts.sh <simulate> <out dir>
#
# The runs on which the protocol's work is counted for what a simulation charges a core for an input of each kind
# (InputInstructions): one for the small layouts, whose numbers are in simulator/model/fake_model.h, and one for each
# profile, whose numbers are its work_* lines. Each is a request without a fault, with the host's performance counters,
# and each must charge what it counts: every kind of input of which a hundred came, and a piece sent, within a tenth
# (--charged-within). A piece of weights or tables comes in neither, so nothing here holds what one is charged.
#
#   small   3 stages of 3 shards, two nodes a shard and four more, three shards in each storage (22 nodes)
#   20x16   simulator/profiles/qwen4-20x16.txt, two nodes a shard and one more, 32 shards in each storage (641 nodes)
#
# To count again, once the protocol does more or less on an input: take the numbers that the failed run's line gives
# after "(ProtocolWork):" (message, tick, call, piece_in, bulk_out, noted), put them where that run's numbers are, and
# run this again, because what is charged moves the work a little.
#
# Each line written is a run: "ok" or "FAILED" with what is wrong, then what it counted. It ends with 1 if a run
# failed, with 2 if it could not run. The runs go at once; the larger takes about five minutes. Run from anywhere.
ulimit -c 0
set -u
if [ $# -ne 2 ]; then
	echo "usage: tests/work_counts.sh <simulate> <out dir>" >&2
	exit 2
fi
B=$(realpath "$1")
O=$(realpath -m "$2")
cd "$(dirname "$0")/.." || exit 2
[ -x "$B" ] || { echo "work_counts.sh: $B: not a program" >&2; exit 2; }
rm -rf "${O:?}"
mkdir -p "$O"

WITHIN="--charged-within 10"
job() {		# job <name> <arguments>: one run, its output and how it ended
	echo "$1" >> "$O/runs"
	# shellcheck disable=SC2086
	{ "$B" $2 $WITHIN > "$O/$1.txt" 2>&1; echo $? > "$O/$1.rc"; } &
}
job small "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3 --n-gen 40"
job 20x16 "--stages 20 --shards-per-stage 16 --replication 2 --extra-nodes 1 --shards-per-node 32 --profile simulator/profiles/qwen4-20x16.txt --prompt 7 --n-gen 9"
wait

while read -r n; do
	f=$O/$n.txt
	rc=$(cat "$O/$n.rc" 2>/dev/null)
	last=$(tail -n 1 "$f" 2>/dev/null)
	why=
	if [[ $last != "simulation-result: "* ]]; then why="did not end with its result"
	elif grep -q PROBLEM "$f"; then why=$(grep PROBLEM "$f" | sed 's/^ *PROBLEM: *//' | paste -sd ';')
	elif [[ $last != "simulation-result: ok=1 "* ]]; then why="not ok"
	elif [ "$rc" != 0 ]; then why="ended with ${rc:-nothing}"
	fi
	counted=$(grep -m 1 -oE '\(ProtocolWork\): [^;]*' "$f")
	if [ -z "$why" ]; then
		echo "ok      $n  ${counted#(ProtocolWork): }"
	else
		echo "FAILED  $n: $why; counted ${counted#(ProtocolWork): }"
	fi
done < "$O/runs" | tee "$O/summary"
grep -q '^FAILED' "$O/summary" && exit 1
echo "$(wc -l < "$O/runs") runs charge what they count"
