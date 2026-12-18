#!/bin/bash
# tests/check.sh [--model] [--local] [-P N] <name> [<base dir>]: the whole check of a change, run inside the
# container from anywhere (it works from the repository's root). Output under runs/check/<name>/; one line a
# step on stdout; exit 0 only if every step passed.
#   build     build/ made again from empty: it must build with no warning
#   ctest     the unit tests and the simulation's scenarios
#   sims      the simulation's 13 standard outputs (tests/sim_outputs.sh, N at once, 6 unless given), into
#             runs/check/<name>/sim/: with <base dir> (another check's sim/, or sim_outputs.sh's out dir), each
#             must be the same as the base's, byte for byte (jobs names the binary: not compared)
#   layers    each #include along the C++'s layers: the model and the protocol apart, a node and a client
#             apart, the model's, the protocol's and the simulator's files each on those below it (tests/layers.py)
#   specnames the spec's names and the code's: spec/integrated/code.tsv says where each name of Integrated.tla is in
#             the code, and each symbol it gives is defined there (tests/spec_names.py)
#   ruff      the Python's lint
#   pytests   the Python's unit tests
#   emucheck  the emulator's check of a topology's config
#   --model:  model_check, the model against llama.cpp's reference outputs, bit for bit (a few minutes)
#   --local:  four runs of the runtime's processes on this host (local-a to -d), each giving the
#             reference's tokens; local-a's nodes with the least memory one chunk in flight fits (--node-mem
#             fits:1), each taking that from the plan and stage 0 keeping to it; in local-d shard 0's nodes
#             die and so do those that would go to it holding the tables, so a node without them goes, and a
#             node's log must say it read the tables' rows from the nodes that hold them (11 nodes, 6 killed: the
#             five that live on are one a shard and one for the client's role, which a node takes on; so one request:
#             two requests' orders put their clients on two devices, and five nodes are then one short)
ulimit -c 0
set -u
model=0 local=0 P=6 args=()
while [ $# -gt 0 ]; do
	case $1 in
	--model) model=1 ;;
	--local) local=1 ;;
	-P) P=$2; shift ;;
	-*) echo "check.sh: unknown option $1" >&2; exit 2 ;;
	*) args+=("$1") ;;
	esac
	shift
done
if [ ${#args[@]} -lt 1 ] || [ ${#args[@]} -gt 2 ]; then
	echo "usage: tests/check.sh [--model] [--local] [-P N] <name> [<base dir>]" >&2
	exit 2
fi
name=${args[0]}
base=
if [ ${#args[@]} -eq 2 ]; then
	base=$(realpath "${args[1]}") || exit 2
	[ -d "$base" ] || { echo "check.sh: $base: no such directory" >&2; exit 2; }
fi
cd "$(dirname "$0")/.." || exit 2
O=runs/check/$name
rm -rf "${O:?}"
mkdir -p "$O"

failed=0
# step name, PASS or FAIL, what was seen
say() {
	printf '%-9s %s %s\n' "$1" "$2" "$3" | tee -a "$O/summary"
	[ "$2" = PASS ] || failed=1
}
# step name, its exit code, its output
by_rc() {
	if [ "$2" -eq 0 ]; then
		say "$1" PASS ""
	else
		say "$1" FAIL "exit $2 ($3)"
	fi
}

# build: from an empty build/, no warning (the compiler's or CMake's)
rm -rf build
{ cmake -S . -B build && cmake --build build -j16; } > "$O/build.out" 2>&1
rc=$?
warnings=$(grep -ci warning "$O/build.out")
built=0
if [ $rc -ne 0 ]; then
	say build FAIL "exit $rc ($O/build.out)"
elif [ "$warnings" -ne 0 ]; then
	built=1
	say build FAIL "$warnings lines with a warning ($O/build.out)"
else
	built=1
	say build PASS "0 warnings"
fi

if [ $built -eq 1 ]; then
	(cd build && ctest --output-on-failure) > "$O/ctest.out" 2>&1
	rc=$?
	if [ $rc -eq 0 ]; then
		say ctest PASS "$(grep -E 'tests passed' "$O/ctest.out")"
	else
		say ctest FAIL "exit $rc ($O/ctest.out)"
	fi

	tests/sim_outputs.sh -P "$P" build/simulate "$O/sim" > "$O/sim.out" 2>&1
	outs=$(cd "$O/sim" && ls -- *.txt 2>/dev/null | tr '\n' ' ')
	n=$(echo "$outs" | wc -w)
	if [ ! -f "$O/sim/done" ] || [ "$n" -ne 13 ]; then
		say sims FAIL "$n outputs, not 13 ($O/sim)"
	elif [ -z "$base" ]; then
		say sims PASS "13 outputs made, no base to compare with"
	else
		differ=
		for f in $(cd "$base" && ls -- *.txt 2>/dev/null) $outs; do
			cmp -s "$base/$f" "$O/sim/$f" || differ="$differ $f"
		done
		differ=$(echo "$differ" | tr ' ' '\n' | sort -u | tr '\n' ' ')
		if [ -z "${differ// /}" ]; then
			say sims PASS "13 outputs the same as $base"
		else
			say sims FAIL "not the same as $base:$differ"
		fi
	fi
else
	say ctest FAIL "not built"
	say sims FAIL "not built"
fi

uv run python tests/layers.py > "$O/layers.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say layers PASS "$(tail -1 "$O/layers.out" | sed 's/^layers: //')"
else
	say layers FAIL "exit $rc ($O/layers.out)"
fi

uv run python tests/spec_names.py > "$O/specnames.out" 2>&1
rc=$?
by_rc specnames $rc "$O/specnames.out"

uv run --group lint ruff check > "$O/ruff.out" 2>&1
rc=$?
by_rc ruff $rc "$O/ruff.out"

uv run -m unittest discover -p 'test_*.py' > "$O/pytests.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say pytests PASS "$(grep -E '^Ran ' "$O/pytests.out")"
else
	say pytests FAIL "exit $rc ($O/pytests.out)"
fi

uv run -m emulator check emulator/topologies/tree32.toml > "$O/emucheck.out" 2>&1
rc=$?
by_rc emucheck $rc "$O/emucheck.out"

if [ $model -eq 1 ]; then
	if [ $built -eq 1 ]; then
		uv run -m experiments.model_check > "$O/model_check.out" 2>&1
		rc=$?
		by_rc model $rc "$O/model_check.out"
	else
		say model FAIL "not built"
	fi
fi

# local_run <step> <says> <prompts> <run's arguments>: a run of the prompts (a request each) passes when it exits 0
# and says PASS: every request got the reference's tokens; and when `says` is not empty, a node's log says it (what
# the run is there to show)
local_run() {
	local step=$1 says=$2 prompts=$3
	shift 3
	if [ $built -ne 1 ]; then
		say "$step" FAIL "not built"
		return
	fi
	uv run -m experiments.run --stages 2 --P 2 $prompts --n-gen 32 "$@" > "$O/$step.out" 2>&1
	local rc=$?
	local dir
	dir=$(sed -n 's/^PASS: \([^ ]*\).*/\1/p' "$O/$step.out" | head -1)
	if [ $rc -ne 0 ] || [ -z "$dir" ]; then
		say "$step" FAIL "exit $rc ($O/$step.out)"
	elif [ -n "$says" ] && ! grep -q -F "$says" "$dir"/node*.log; then
		say "$step" FAIL "no node's log says: $says ($dir)"
	else
		say "$step" PASS "$(grep -m1 '^PASS' "$O/$step.out")"
	fi
}
if [ $local -eq 1 ]; then
	two="--prompt p0 --prompt long0:150"
	local_run local-a "" "$two" --replicas 2 --node-mem fits:1
	local_run local-b "" "$two" --replicas 2 --fault kill:1@2 --fault restart:1@6 --fault stop:5@3-5
	local_run local-c "" "$two" --nodes 9 --fault kill:1@2 --storage-mbs 200
	local_run local-d "the tables' rows read from the nodes that hold them" "--prompt p0" --nodes 11 --store 2 \
		--fault kill:0@2 --fault kill:4@2 --fault kill:8@2 --fault kill:5@2 --fault kill:9@2 --fault kill:7@2
fi

exit $failed
