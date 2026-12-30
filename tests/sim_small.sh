#!/bin/bash
# tests/sim_small.sh [-P N] [--switches] [--base DIR] <simulate> <out dir> [simulate options]...
#
# The simulation's runs on small layouts, each judged by what it wrote: one to three minutes. On three stages of three
# shards (22 nodes): requests without a fault, four with known faults and every node's log (one of them on 19 nodes,
# down to the fewest a request can end with), random faults from 260 seeds, twenty of them with every optimization off
# and twenty with a snapshot of the KV cache after every fourth step, twenty more with such snapshots in ranges of 64 KB
# (several a snapshot, where the others have one), and the scenarios with their predictions (all but
# the one on the target layout, which tests/sim_outputs.sh runs). On two and three stages of one shard: a request each.
# Random faults from twenty seeds each on four stages of one shard, two of four, and two of two with five nodes a shard.
# On two stages of one shard with 40 and 64 nodes a shard, more than a node looks at for a value: a request each, half
# of the nodes killed and one wiped, or one wiped.
#
#   a request       its program ends with 0, its last line says ok=1, and no line says PROBLEM
#   random faults   0 of the seeds with a problem
#   scenarios       0 not as predicted; every scenario of simulator/scenarios/suite.cpp is in one of the groups run.
#
# The options after <out dir> go to every run (--set kept_asks=0: the runs with an optimization switched off).
# --switches runs it all with the defaults, with each optimization switched off alone, and with all of them off: the
# protocol's core must end every request with the reference's tokens whatever is switched off, only later.
#
# Every run writes its events (<out dir>/<run>.events), so that what is asked of a run afterwards is answered of its
# record (experiments/record). Then how fast the recoveries went, of these records: each part of one over the time it
# was due to take, over all the runs (experiments/record/parts.py); with --base DIR (another batch's <out dir>), beside
# that one's. A part that is due an average fails no run; the batch fails if the runs' median of one is over what was
# due (a line NOT AS DUE).
#
# Each line written is a run: "ok", or "FAILED" with what is wrong. It ends with 1 if a run failed or a part was not as
# due, with 2 if it could not run. N runs at once (6 unless given). Run from anywhere.
ulimit -c 0
set -u
export UV_NO_SYNC=1  # (the Python's environment is used as it is: tests/check.sh)

# the optimizations' switches (protocol/base/settings.h: each on by default, 0 switches it off)
SWITCHES="kept_asks allreduce_slices parity snapshot_every"

OFF=
for s in $SWITCHES; do OFF="$OFF --set $s=0"; done

P=6
switches=0
BASE=
while [ $# -gt 0 ]; do
	case "$1" in
	-P) P=$2; shift 2 ;;
	--switches) switches=1; shift ;;
	--base) BASE=$(realpath "$2") || exit 2; shift 2 ;;
	*) break ;;
	esac
done
if [ $# -lt 2 ]; then
	echo "usage: tests/sim_small.sh [-P N] [--switches] [--base DIR] <simulate> <out dir> [simulate options]..." >&2
	exit 2
fi
B=$(realpath "$1")
O=$(realpath -m "$2")
shift 2
EXTRA="$*"
cd "$(dirname "$0")/.." || exit 2
[ -x "$B" ] || { echo "sim_small.sh: $B: not a program" >&2; exit 2; }

# the scenarios' groups: the first letters of their names in the source, but the target layout's (q)
GROUPS_=$(grep -oE '\{ "[a-z][a-z0-9]* ' simulator/scenarios/suite.cpp | cut -c4 | sort -u | grep -v q | tr '\n' ' ')
[ -n "$GROUPS_" ] || { echo "sim_small.sh: no scenarios found in simulator/scenarios/suite.cpp" >&2; exit 2; }

S="--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3"
C="--shards-per-stage 1 --replication 2 --extra-nodes 2 --shards-per-node 2 --n-gen 4 --start 1"	# one shard a stage: a chain

# batch <dir> <options> [<base's dir>]: every run with these options, into <dir>; returns how many failed
batch() {
	local o=$1 opts=$2 failed=0 n f rc last why
	rm -rf "${o:?}"
	mkdir -p "$o"
	job() {		# job <name> <kind> <arguments>: one program, its output and how it ended
		echo "$1 $2" >> "$o/runs"
		echo "$B $3 --events $o/$1.events $opts > $o/$1.txt 2>&1; echo \$? > $o/$1.rc" >> "$o/jobs"
	}
	# the longest first: more nodes a shard than a node looks at for a value (Holders::max_candidates_looked_at)
	local wide="--stages 2 --shards-per-stage 1 --extra-nodes 0 --start 1 --shard-mb 64 --verbose" odd
	odd=$(seq 7 2 79 | grep -vx 11 | paste -sd,)
	job wide-half-gone request "$wide --replication 40 --shards-per-node 1 --n-gen 30 --seconds 300 --fault kill:$odd@2 --fault wipe:11@6-8"
	job wide-half-gone-2 request "$wide --replication 40 --shards-per-node 2 --n-gen 30 --seconds 300 --fault kill:$odd@2 --fault wipe:11@6-8"
	job wide-wiped-81 request "$wide --replication 64 --shards-per-node 1 --n-gen 20 --seconds 100 --fault wipe:81@3-5"
	job wide-wiped-101 request "$wide --replication 64 --shards-per-node 1 --n-gen 20 --seconds 100 --fault wipe:101@3-5"
	for f in $(seq 1 20 101); do
		job "hard-$f" random "--random 20 --first $f --hard --each"
	done
	for f in $(seq 3000 20 3080); do
		job "plain-$f" random "--random 20 --first $f --each"
	done
	# ... on other layouts: two requests through a chain of four shards, four shards summing at once, five nodes a shard;
	# with every optimization off; and with snapshots taken
	job four-stages random "--random 20 --first 4000 --stages 4 --shards-per-stage 1 --requests 2 --every 5 --each"
	job four-shards random "--random 20 --first 5000 --stages 2 --shards-per-stage 4 --each"
	job five-nodes random "--random 20 --first 6000 --stages 2 --shards-per-stage 2 --replication 5 --extra-nodes 2 --each"
	job all-off random "--random 20 --first 7000 --hard --each$OFF"
	job snapshots random "--random 20 --first 8000 --hard --each --set snapshot_every=4"
	job snapshot-ranges random "--random 20 --first 9000 --hard --each --set snapshot_every=4 --set range_kb=64"
	for g in $GROUPS_; do
		job "scenarios-$g" scenarios "--suite --only $g"
	done
	job start1 request "$S --n-gen 6 --start 1"
	job start10 request "$S --n-gen 6 --start 10"
	job prompt40 request "$S --n-gen 4 --start 10 --prompt 40"
	job nofault request "$S --n-gen 40 --verbose"
	# a node restarted: left behind its shard's other node
	job behind request "$S --n-gen 40 --fault restart:4@10-11 --seconds 300 --verbose"
	# ... and then the fewest nodes a request can end with (19 nodes: two a shard and one more): a node of every other
	# shard killed, then node 18; ten are left, one a shard and the node left behind beside its shard's other
	job edge request "--stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 1 --shards-per-node 3 --n-gen 60 --fault restart:4@10-11 --fault kill:9-12,14-17@30 --fault kill:18@45 --seconds 300 --verbose"
	job shard-lost request "$S --n-gen 40 --fault kill:4@10 --fault kill:13@10 --verbose"
	job cut request "$S --n-gen 40 --fault cut:0-8,13@10-36 --verbose"
	job chain2 request "--stages 2 $C"
	job chain3 request "--stages 3 $C"
	tr '\n' '\0' < "$o/jobs" | xargs -0 -P "$P" -I{} bash -c '{}'

	local scenarios=0
	while read -r n kind; do
		f=$o/$n.txt
		rc=$(cat "$o/$n.rc" 2>/dev/null)
		last=$(tail -n 1 "$f" 2>/dev/null)
		why=
		case $kind in
		request)
			if [[ $last != "simulation-result: "* ]]; then why="did not end with its result"
			elif [[ $last != "simulation-result: ok=1 "* ]]; then why="not ok: $(grep -m 1 PROBLEM "$f" | sed 's/^ *//')"
			elif grep -q PROBLEM "$f"; then why="a problem: $(grep -m 1 PROBLEM "$f" | sed 's/^ *//')"
			elif [ "$rc" != 0 ]; then why="ended with ${rc:-nothing}"
			fi
			last=$(grep -oE 'first=[0-9.]+ total=[0-9.]+ pause=[0-9.]+' <<< "$last") ;;
		random)
			last=$(grep -m 1 -oE '^random faults, seeds [0-9]+ - [0-9]+: [0-9]+ of [0-9]+ with a problem' "$f")
			if [ -z "$last" ]; then why="did not end with its count"
			elif [[ $last != *": 0 of "* ]]; then why="seeds with a problem"
			elif [ "$rc" != 0 ]; then why="ended with ${rc:-nothing}"
			fi ;;
		scenarios)
			if [[ ! $last =~ ^([0-9]+)\ scenarios,\ ([0-9]+)\ not\ as\ predicted$ ]]; then why="did not end with its count"
			else
				scenarios=$((scenarios + BASH_REMATCH[1]))
				if [ "${BASH_REMATCH[1]}" = 0 ]; then why="no scenario run"
				elif [ "${BASH_REMATCH[2]}" != 0 ]; then why="$(grep -E ' MISSED' "$f" | sed -E 's/ +MISSED:/:/' | paste -sd ';')"
				elif [ "$rc" != 0 ]; then why="ended with ${rc:-nothing}"
				fi
			fi ;;
		esac
		if [ -z "$why" ]; then
			echo "ok      $n  $last"
		else
			echo "FAILED  $n: $why"
			failed=$((failed + 1))
		fi
	done < "$o/runs" > "$o/summary"
	cat "$o/summary"
	# shellcheck disable=SC2086
	uv run -m experiments.record.parts -P "$P" "$o" ${3:-} | tee "$o/pace"
	local not_as_due
	not_as_due=$(grep -c '^NOT AS DUE' "$o/pace")
	echo "$(wc -l < "$o/runs") runs ($scenarios scenarios), $failed failed, $not_as_due parts not as due${opts:+, with $opts}" |
		tee -a "$o/summary"
	return $((failed + not_as_due))
}

if [ $switches = 0 ]; then
	batch "$O" "$EXTRA" "$BASE"
	[ $? = 0 ]
	exit
fi

failed=0
label() { echo "== $1"; }
label "the defaults"
batch "$O/default" "$EXTRA" "${BASE:+$BASE/default}" || failed=1
for s in $SWITCHES; do
	label "$s off"
	batch "$O/$s" "--set $s=0 $EXTRA" "${BASE:+$BASE/$s}" || failed=1
done
label "all off"
batch "$O/all" "${OFF# } $EXTRA" "${BASE:+$BASE/all}" || failed=1
[ $failed = 0 ] && echo "every setting: nothing failed" || echo "FAILED: see above"
exit $failed
