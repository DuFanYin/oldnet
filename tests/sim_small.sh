#!/bin/bash
# tests/sim_small.sh [-P N] [--switches] [--base DIR] <simulate> <out dir> [simulate options]...
#
# The simulation's runs on small layouts, each judged by what it wrote: one to three minutes. On three stages of three
# shards (22 nodes): requests without a fault, four with known faults and every node's log (one of them on 19 nodes,
# down to the fewest a request can end with), random faults from 240 seeds, twenty of them with every optimization off,
# and the scenarios with their predictions (all but the one on the target layout, which tests/sim_outputs.sh runs). On two
# and three stages of one shard: a request each. Random faults from twenty seeds each on four stages of one shard, two of
# four, and two of two with five nodes a shard. On two stages of one shard with 40 and 64 nodes a shard, more than a node
# looks at for a value: a request each, half of the nodes killed and one wiped, or one wiped.
#
#   a request       its program ends with 0, its last line says ok=1, and no line says PROBLEM
#   random faults   0 of the seeds with a problem
#   scenarios       0 not as predicted; every scenario of simulator/scenarios/suite.cpp is in one of the groups run.
#                   The runs that miss by what the protocol is known to owe alone (suite.cpp, Scenario::owed) are not
#                   failures: they are said on the group's line and counted on the last
#
# The options after <out dir> go to every run (--set asks_kept=0: the runs with an optimization switched off).
# --switches runs it all with the defaults, with each optimization switched off alone, and with all of them off: the
# protocol's core must end every request with the reference's tokens whatever is switched off, only later.
#
# Then how fast the recoveries went: each part of one over the time it was to take of the run's facts (simulator/oracle/
# pace.h: a run with one too slow has a problem), over all the runs: how many, the median, nine in ten, the most and where;
# and, said only, the pieces that came once more from a node an ask had gone from, over what they may come to (copies);
# with --base DIR (another batch's <out dir>), beside that one's. <out dir>/<run>.pace has each.
#
# Each line written is a run: "ok", or "FAILED" with what is wrong. It ends with 1 if a run failed, with 2 if it could
# not run. N runs at once (6 unless given). Run from anywhere.
ulimit -c 0
set -u

# the optimizations' switches (protocol/base/settings.h: each 1 by default, 0 switches it off)
SWITCHES="asks_kept allreduce_slices parity"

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

S="--stages 3 --P 3 --replication 2 --spares 4 --store 3"
C="--P 1 --replication 2 --spares 2 --store 2 --n-gen 4 --start 1"	# one shard a stage: a chain

# pace <dir> [<base's dir>]: the table of the parts of the recoveries, a line a part
PARTS="found pulled loaded caught-up stepped walked refilled core-walk core-recovery copies"
of_pace() {	# of_pace <dir> <part>: how many, the median, nine in ten, the most, and the most's run
	awk -v part="$2" '$1 == part { f = FILENAME; sub(/.*\//, "", f); sub(/\.pace$/, "", f); print $2, f, $9, $10, $5 }' "$1"/*.pace 2>/dev/null |
		sort -n | awk '{ v[NR] = $1; at = "at " $5 " s of " $2 ", " $3 " " $4 }
		END { if (NR) printf "%6d %7.3f %7.3f %7.3f|%s", NR, v[int((NR + 1) / 2)], v[int((9 * NR + 9) / 10)], v[NR], at; else printf "%6d %7s %7s %7s|", 0, "-", "-", "-" }'
}
pace() {
	local p mine base
	printf '%-13s %6s %7s %7s %7s' "times due" runs median "9 in 10" most
	[ -n "${2:-}" ] && printf '   the base: %6s %7s %7s %7s' runs median "9 in 10" most
	echo "   the most"
	for p in $PARTS; do
		mine=$(of_pace "$1" "$p")
		printf '%-13s %s' "$p" "${mine%%|*}"
		if [ -n "${2:-}" ]; then
			base=$(of_pace "$2" "$p")
			printf '             %s' "${base%%|*}"
		fi
		echo "   ${mine#*|}"
	done
}

# batch <dir> <options> [<base's dir>]: every run with these options, into <dir>; returns how many failed
batch() {
	local o=$1 opts=$2 failed=0 n f rc last why
	rm -rf "${o:?}"
	mkdir -p "$o"
	job() {		# job <name> <kind> <arguments>: one program, its output and how it ended
		echo "$1 $2" >> "$o/runs"
		echo "$B $3 --pace $o/$1.pace $opts > $o/$1.txt 2>&1; echo \$? > $o/$1.rc" >> "$o/jobs"
	}
	# the longest first: more nodes a shard than a node looks at for a value (Holders::near_most)
	local wide="--stages 2 --P 1 --spares 0 --start 1 --shard-mb 64 --verbose" odd
	odd=$(seq 7 2 79 | grep -vx 11 | paste -sd,)
	job wide-half-gone request "$wide --replication 40 --store 1 --n-gen 30 --seconds 300 --fault kill:$odd@2 --fault wipe:11@6-8"
	job wide-half-gone-2 request "$wide --replication 40 --store 2 --n-gen 30 --seconds 300 --fault kill:$odd@2 --fault wipe:11@6-8"
	job wide-wiped-81 request "$wide --replication 64 --store 1 --n-gen 20 --seconds 100 --fault wipe:81@3-5"
	job wide-wiped-101 request "$wide --replication 64 --store 1 --n-gen 20 --seconds 100 --fault wipe:101@3-5"
	for f in $(seq 1 20 101); do
		job "hard-$f" random "--random 20 --first $f --hard --each"
	done
	for f in $(seq 3000 20 3080); do
		job "plain-$f" random "--random 20 --first $f --each"
	done
	# ... on other layouts: two requests through a chain of four shards, four shards summing at once, five nodes a shard;
	# and with every optimization off
	job four-stages random "--random 20 --first 4000 --stages 4 --P 1 --requests 2 --every 5 --each"
	job four-shards random "--random 20 --first 5000 --stages 2 --P 4 --each"
	job five-nodes random "--random 20 --first 6000 --stages 2 --P 2 --replication 5 --spares 2 --each"
	job all-off random "--random 20 --first 7000 --hard --each$OFF"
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
	job edge request "--stages 3 --P 3 --replication 2 --spares 1 --store 3 --n-gen 60 --fault restart:4@10-11 --fault kill:9-12,14-17@30 --fault kill:18@45 --seconds 300 --verbose"
	job shard-lost request "$S --n-gen 40 --fault kill:4@10 --fault kill:13@10 --verbose"
	job cut request "$S --n-gen 40 --fault cut:0-8,13@10-36 --verbose"
	job chain2 request "--stages 2 $C"
	job chain3 request "--stages 3 $C"
	tr '\n' '\0' < "$o/jobs" | xargs -0 -P "$P" -I{} bash -c '{}'

	local scenarios=0 owed=0 owes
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
				owes=$(grep -m 1 -E '^owed: [0-9]+ runs ' "$f")
				if [ -n "$owes" ]; then
					last="$last; $owes"
					owes=${owes#owed: }
					owed=$((owed + ${owes%% *}))
				fi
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
	pace "$o" "${3:-}" | tee "$o/pace"
	[ $owed = 0 ] && owes= || owes=", $owed runs of the scenarios owed"
	echo "$(wc -l < "$o/runs") runs ($scenarios scenarios), $failed failed$owes${opts:+, with $opts}" | tee -a "$o/summary"
	return $failed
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
