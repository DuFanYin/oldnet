#!/bin/bash
# tests/check.sh [--quick] [--model] [--local] [-P N] <name> [<base dir>]: the whole check of a change, run inside the
# container from anywhere (it works from the repository's root). Output under runs/check/<name>/; one line a
# step on stdout; exit 0 only if every step passed.
#   --quick:  a change's check in a few minutes, between whole ones: build/ built on as it is (not from empty), ctest,
#             the simulation's small runs in place of its standard outputs (small: tests/sim_small.sh into
#             runs/check/<name>/small/, each run meeting its own verdict; with <base dir>, another quick check's
#             small/ or sim_small.sh's out dir, each output the same as the base's, byte for byte; after its line, how
#             fast the recoveries went, part by part, beside the base's), work, layers, scale, units, shape,
#             numbers, pytests, ruff, format and types. No mutants, no tidy, no sanitizers, no emulator's
#   build     build/ made again from empty: it must build with no warning
#   ctest     the unit tests and the simulation's scenarios
#   sims      the simulation's 14 standard outputs (tests/sim_outputs.sh, N at once, 6 unless given), into
#             runs/check/<name>/sim/: each meeting its own verdict (a random set none with a problem, the suite every
#             scenario as predicted, a run ok with no problem); with <base dir> (another check's sim/, or
#             sim_outputs.sh's out dir), each the same as the base's, byte for byte (jobs names the binary: not compared)
#   work      what a simulation charges a core for an input of each kind is what the protocol's work on one counts
#             to, within a tenth, on the layouts whose numbers they are (tests/work_counts.sh, into
#             runs/check/<name>/work/; about five minutes, beside the steps after the build)
#   mutants   the checks catch a protocol broken on purpose (tests/mutations/): the simulator built with
#             broken_protocol.patch; the suite's two requesters of one number (u12) must not be as predicted, and the
#             oracle must say that a request stands still; and with nothing lost, that a node is idle with all its
#             next step takes. The protocol's unit tests built with broken_resources.patch: the test of what a
#             downlink is asked for at once, the one of what a datagram has room for, and the two of what is read for
#             others class by class, must fail. The same tests and the simulator built with
#             broken_snapshot_log.patch, the tests with broken_snapshot_partial_sums.patch: the test of each half of
#             what a node waits for before it installs a snapshot must fail, and where a node is sent to a stage
#             whose log it has a part of (the suite's s9) the oracle must say that a KV cache includes a step its log
#             is not whole through.
#             The simulator built with broken_storage_order.patch, broken_extra_copies.patch and
#             broken_first_class.patch, each by itself: where a shard's nodes are wiped, the oracle must say that they
#             loaded, or pulled, its weights too slowly
#   tidy      the C++'s static checks (.clang-tidy, and tests/.clang-tidy for the tests), by clang-tidy over every
#             source file: none reports (a few minutes)
#   tsan      the runtime's unit tests built with ThreadSanitizer (-DSANITIZE=thread, in runs/check/<name>/tsan): they
#             pass, and no data race is reported among a node's threads
#   asan      every part's unit tests built with AddressSanitizer and UndefinedBehaviorSanitizer (-DSANITIZE=address,
#             in runs/check/<name>/asan): they pass, and neither reports
#   layers    each #include along the C++'s layers: the model and the protocol apart, the model's, the protocol's
#             and the simulator's files each on those below it; and each import along the Python's packages
#             (tests/layers.py)
#   macros    each macro of the C++ listed with its reason, one of three, and none besides (tests/macros.py,
#             tests/macros.tsv); in the quick check too
#   scale     each use of the number of nodes in the protocol, and each walk of a table with an entry a node, listed
#             with when it runs, none in a message's, a question's or a tick's work but those listed as owed
#             (tests/scale_bounds.py, tests/scale_bounds.tsv, tests/scale_tables.tsv)
#   units     who touches whose fields in the protocol, by clang's syntax tree, against the table of its units: each
#             unit's fields written by its own functions, what a function touches of another unit in its unit's reads
#             or writes, no bundle of references, what a decision does that nothing takes back in its one place; what
#             today's code owes the table listed there, a list that only shrinks (tests/units.py, tests/units.tsv)
#   shape     how the protocol's code is written, in six numbers (functions of many parameters, long, deeply nested,
#             or that only hand a call on; callbacks; the class Node's members), each made of what shape.out lists:
#             said, never judged, so always a PASS (tests/shape.py)
#   numbers   the model's code: every module of it runs and prints each number its write-up cites as cited
#             (tests/cited_numbers.py; a few seconds, on build/'s programs)
#   ruff      the Python's lint
#   format    the Python laid out as ruff format lays it out, and the C++ as clang-format 21.1.8 does (.clang-format;
#             uvx fetches that version at its first use, into its own cache: the container has no clang-format)
#   types     the types of the Python's packages, by mypy (pyproject.toml)
#   pytests   the Python's unit tests
# The Python runs in the environment as it is (.venv, made once by `uv sync` with every group's tools): no step
# syncs it, so the working trees that share one .venv can be checked at once, and each step finds the repository's
# packages in this tree, from the directory it runs in.
#   emucheck  the emulator's check of its reference config (emulator/cluster/config.py, wan32())
#   emu       the emulator's standard outputs (tests/emulator_outputs.py: its layouts, what it does to the kernel
#             bringing configs up and down, launch's command lines, its command line's output, experiments.run's
#             placement and plans), into runs/check/<name>/emu/: with <base dir>, each the same as the emu/ beside
#             it, byte for byte
#   --model:  model_check, the model against llama.cpp's reference outputs, bit for bit (a few minutes)
#   --local:  five runs of the runtime's processes on this host (local-a to -e), each giving the
#             reference's tokens; local-a's nodes with the least memory the plan fits (--node-mem fits); in local-d
#             shard 0's nodes die and so do those that would go to it holding the tables, so a node without them goes, and a
#             node's log must say it read the tables' rows from the nodes that hold them (11 nodes, 6 killed: the
#             five that live on are one a shard and one more; one request);
#             in local-e, with a snapshot of the KV cache after every eighth step, both of shard 0's nodes die, and a
#             node's log must say it made its KV cache from a snapshot: the one node to spare, which stores shard 0
#             too and pulled its snapshots from the two;
#             and local-wrong: the nodes built with broken_sums.patch, and that run must fail, its tokens not the
#             reference's
ulimit -c 0
set -u
export UV_NO_SYNC=1
quick=0 model=0 local=0 P=6 args=()
while [ $# -gt 0 ]; do
	case $1 in
	--quick) quick=1 ;;
	--model) model=1 ;;
	--local) local=1 ;;
	-P) P=$2; shift ;;
	-*) echo "check.sh: unknown option $1" >&2; exit 2 ;;
	*) args+=("$1") ;;
	esac
	shift
done
if [ ${#args[@]} -lt 1 ] || [ ${#args[@]} -gt 2 ]; then
	echo "usage: tests/check.sh [--quick] [--model] [--local] [-P N] <name> [<base dir>]" >&2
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

# build: from an empty build/ (--quick: on as it is), no warning (the compiler's or CMake's)
[ $quick -eq 1 ] || rm -rf build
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
	tests/work_counts.sh build/simulate "$O/work" > "$O/work.out" 2>&1 &
	work_pid=$!
	(cd build && ctest --output-on-failure) > "$O/ctest.out" 2>&1
	rc=$?
	if [ $rc -eq 0 ]; then
		say ctest PASS "$(grep -E 'tests passed' "$O/ctest.out")"
	else
		say ctest FAIL "exit $rc ($O/ctest.out)"
	fi

	if [ $quick -eq 1 ]; then
		# the small runs, each judged by what it wrote (sim_small.sh's last line counts them); against the base's, the
		# outputs alone (jobs names the binary; runs, summary and the exit codes follow from the outputs)
		tests/sim_small.sh -P "$P" ${base:+--base "$base"} build/simulate "$O/small" > "$O/small.out" 2>&1
		rc=$?
		differ=
		if [ -n "$base" ]; then
			for f in $({ ls -- "$base"; ls -- "$O/small"; } 2>/dev/null | grep '\.txt$' | sort -u); do
				cmp -s "$base/$f" "$O/small/$f" || differ="$differ $f"
			done
		fi
		if [ $rc -ne 0 ]; then
			say small FAIL "$(tail -n 1 "$O/small.out") ($O/small.out)"
		elif [ -z "$base" ]; then
			say small PASS "$(tail -n 1 "$O/small.out"), no base to compare with"
		elif [ -z "$differ" ]; then
			say small PASS "$(tail -n 1 "$O/small.out"), the same as $base"
		else
			say small FAIL "not the same as $base:$differ"
		fi
		sed 's/^/          /' "$O/small/pace" | tee -a "$O/summary"
	else
	tests/sim_outputs.sh -P "$P" build/simulate "$O/sim" > "$O/sim.out" 2>&1
	outs=$(cd "$O/sim" && ls -- *.txt 2>/dev/null | tr '\n' ' ')
	n=$(echo "$outs" | wc -w)
	# each output's own verdict: a random set none with a problem, the suite every scenario as predicted, a run ok
	# and no problem (its protocol's cost within the limit it is given)
	unmet=
	for f in $outs; do
		case $f in
		suite.txt) grep -qE '^[0-9]+ scenarios, 0 not as predicted' "$O/sim/$f" ;;
		v[0-9].txt | n[0-9]*.txt | context.txt) grep -q '^simulation-result: ok=1 ' "$O/sim/$f" && ! grep -q '^ *PROBLEM:' "$O/sim/$f" ;;
		*) grep -qE '^random faults, seeds .*: 0 of [0-9]+ with a problem' "$O/sim/$f" ;;
		esac || unmet="$unmet $f"
	done
	if [ ! -f "$O/sim/done" ] || [ "$n" -ne 14 ]; then
		say sims FAIL "$n outputs, not 14 ($O/sim)"
	elif [ -n "$unmet" ]; then
		say sims FAIL "their own verdicts not met:$unmet"
	elif [ -z "$base" ]; then
		say sims PASS "14 outputs made, no base to compare with"
	else
		differ=
		for f in $(cd "$base" && ls -- *.txt 2>/dev/null) $outs; do
			cmp -s <(grep -v '^protocol-cost' "$base/$f") <(grep -v '^protocol-cost' "$O/sim/$f") || differ="$differ $f"
		done
		differ=$(echo "$differ" | tr ' ' '\n' | sort -u | tr '\n' ' ')
		if [ -z "${differ// /}" ]; then
			say sims PASS "14 outputs the same as $base"
		else
			say sims FAIL "not the same as $base:$differ"
		fi
	fi
	fi
else
	say ctest FAIL "not built"
	say "$([ $quick -eq 1 ] && echo small || echo sims)" FAIL "not built"
fi

# mutant <name> <patch> <program>...: the source as checked (the working tree's files, tracked and new ones not
# ignored; third_party/ linked) under $O/<name>/src with the patch applied, those programs built in $O/<name>/build;
# $O/<name>/bin is build/ with those programs the mutant's. False when the patch does not apply or they do not build
mutant() {
	local name=$1 patch=$2
	shift 2
	local d=$O/$name f
	mkdir -p "$d/src" "$d/bin"
	git ls-files -z -co --exclude-standard | tar --null -T - --ignore-failed-read -cf - 2>/dev/null | tar -xf - -C "$d/src" &&
		ln -s "$PWD/third_party" "$d/src/third_party" &&
		patch -p1 -d "$d/src" < "$patch" > "$d/patch.out" 2>&1 &&
		{ cmake -S "$d/src" -B "$d/build" && cmake --build "$d/build" -j16 --target "$@"; } > "$d/build.out" 2>&1 ||
		return 1
	for f in build/*; do
		[ -f "$f" ] && [ -x "$f" ] && ln -s "$PWD/$f" "$d/bin/"
	done
	for f in "$@"; do
		ln -sf "$PWD/$d/build/$f" "$d/bin/$f"
	done
}

# most_times_due <events> <part>: of a run's parts of this kind (its `part` events), whether the one that took longest
# over its due time took more than 1.05 times it (over) or not (as-due); none: the run has no such part. Within 5% a
# measured time counts as the one that was due
most_times_due() {
	awk -v name="name=\"$2\"" '$3 == "part" && $4 == name {
			split($5, took, "="); split($6, due, "="); found = 1
			if (due[2] > 0 && took[2] / due[2] > most) most = took[2] / due[2]
		}
		END { print(!found ? "none" : (most > 1.05 ? "over" : "as-due")) }' "$1"
}

if [ $quick -eq 1 ]; then
	:
elif [ $built -ne 1 ]; then
	say mutants FAIL "not built"
elif ! mutant mutant-protocol tests/mutations/broken_protocol.patch simulate; then
	say mutants FAIL "the mutant not built ($O/mutant-protocol)"
else
	# the suite's cluster (simulator/scenarios/suite.cpp): shard 4 is nodes 4 and 13
	missed=
	broken() {	# broken <name> <what the oracle must say> <options>: a run of it, which must end with that problem
		if "$O/mutant-protocol/bin/simulate" --stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3 --n-gen 40 "${@:3}" > "$O/mutant-$1.out" 2>&1 ||
			! grep -q "$2" "$O/mutant-$1.out"; then
			missed="$missed $1"
		fi
	}
	"$O/mutant-protocol/bin/simulate" --suite --only u12 > "$O/mutant-ties.out" 2>&1
	grep -q "1 scenarios, 1 not as predicted" "$O/mutant-ties.out" && grep -q ": it stands still" "$O/mutant-ties.out" || missed="$missed ties"
	broken idle "a node idle with its next step's inputs"
	if ! mutant mutant-resources tests/mutations/broken_resources.patch protocol-tests; then
		missed="$missed resources-not-built"
	else
		"$O/mutant-resources/bin/protocol-tests" > "$O/mutant-resources.out" 2>&1
		for t in node_backfills_its_log_with_the_provider_slots_its_weights_leave roster_as_many_as_fit reads_for_peers_a_full_quota_does_not_block_another_priority \
			reads_for_peers_holds_a_value_for_each_priority_apart; do
			grep -q "^FAILED $t\$" "$O/mutant-resources.out" || missed="$missed $t"
		done
	fi
	# a snapshot installed where the log is not whole: each half of what it waits for broken apart
	if ! mutant mutant-snapshot-log tests/mutations/broken_snapshot_log.patch protocol-tests simulate; then
		missed="$missed snapshot-log-not-built"
	else
		"$O/mutant-snapshot-log/bin/protocol-tests" > "$O/mutant-snapshot-log.out" 2>&1
		grep -q "^FAILED lane_installs_no_snapshot_past_the_shared_values_of_its_log\$" "$O/mutant-snapshot-log.out" ||
			missed="$missed lane_installs_no_snapshot_past_the_shared_values_of_its_log"
		"$O/mutant-snapshot-log/bin/simulate" --suite --only s9 > "$O/mutant-snapshot-stage.out" 2>&1
		grep -q "1 scenarios, 1 not as predicted" "$O/mutant-snapshot-stage.out" &&
			grep -q "its KV cache includes step" "$O/mutant-snapshot-stage.out" || missed="$missed snapshot-stage"
	fi
	if ! mutant mutant-snapshot-partial-sums tests/mutations/broken_snapshot_partial_sums.patch protocol-tests; then
		missed="$missed snapshot-partial-sums-not-built"
	else
		"$O/mutant-snapshot-partial-sums/bin/protocol-tests" > "$O/mutant-snapshot-partial-sums.out" 2>&1
		grep -q "^FAILED lane_installs_no_snapshot_past_its_partial_sums_of_the_handoff\$" "$O/mutant-snapshot-partial-sums.out" ||
			missed="$missed lane_installs_no_snapshot_past_its_partial_sums_of_the_handoff"
	fi
	# four of a shard's nodes wiped at once, and two others left with its weights
	left_with_two="--stages 2 --shards-per-stage 2 --replication 4 --extra-nodes 0 --shards-per-node 2 --n-gen 40 --fault kill:2,6,10,3,7,11@10 --fault wipe:1,5,9,13@12-13"
	# what is less urgent served before what is more: the part of the recovery that it holds up takes more than was
	# due, as the same run whole does not. No run fails for it, since what the part is due is an average
	# (simulator/oracle/recovery_part.h); the two runs' records tell it
	while read -r name part options; do
		if ! mutant "mutant-$name" "tests/mutations/broken_$name.patch" simulate; then
			missed="$missed $name-not-built"
			continue
		fi
		# shellcheck disable=SC2086
		build/simulate $options --events "$O/whole-$name.events" > "$O/whole-$name.out" 2>&1
		# shellcheck disable=SC2086
		"$O/mutant-$name/bin/simulate" $options --events "$O/mutant-$name.events" > "$O/mutant-$name.out" 2>&1
		[ "$(most_times_due "$O/whole-$name.events" "$part")" = as-due ] &&
			[ "$(most_times_due "$O/mutant-$name.events" "$part")" = over ] || missed="$missed $name"
	done <<- END
		storage_order loaded --stages 3 --shards-per-stage 3 --replication 2 --extra-nodes 4 --shards-per-node 3 --n-gen 40 --storage-mbs 4 --fault wipe:4,13@10-11
		extra_copies pulled $left_with_two
		first_class pulled $left_with_two
	END
	# an unanswered ask repeated a failure timeout later, then two, and no sooner once its node is heard: the oracle
	# must name a value that a node stopped asking for. Other asks soon take the value's place (the next node of the
	# round, another holder), so few runs have a wait long enough to be seen: of 120 seeds 21, of these 40 five. The
	# program as it is has none in them (the small runs hard-1 and hard-21)
	if ! mutant mutant-backoff tests/mutations/broken_backoff.patch simulate; then
		missed="$missed backoff-not-built"
	else
		"$O/mutant-backoff/bin/simulate" --random 40 --first 1 --each --hard > "$O/mutant-backoff.out" 2>&1
		grep -q "PROBLEM: .* has asked node [0-9]* for nothing in " "$O/mutant-backoff.out" || missed="$missed backoff"
	fi
	if [ -z "$missed" ]; then
		say mutants PASS "a request of a number another has too never done, a step not begun, a link down asked past its places, a datagram filled past its room, what is read for others with one room or one copy for every class, a snapshot installed past the log, a load or a first copy behind what is less urgent, and a silent node asked too seldom, told"
	else
		say mutants FAIL "not reported:$missed ($O/mutant-*.out)"
	fi
fi

# sanitized <which> <dir> <program>...: those programs built with a sanitizer (the top CMakeLists.txt's SANITIZE) in
# $O/<dir>; false when they do not build
sanitized() {
	local which=$1 dir=$O/$2
	shift 2
	{ cmake -S . -B "$dir" -DSANITIZE="$which" && cmake --build "$dir" -j16 --target "$@"; } > "$dir.build.out" 2>&1
}

if [ $quick -eq 1 ]; then
	:
elif [ $built -ne 1 ]; then
	say tidy FAIL "not built"
	say tsan FAIL "not built"
	say asan FAIL "not built"
else
	# every source file of the C++, by the command it is compiled with (build/compile_commands.json)
	run-clang-tidy-21 -p build -quiet -j 16 \
		"^$PWD/(common|device|model|protocol|planning|simulator|runtime|experiments|formulas|tests)/.*\.cpp\$" \
		> "$O/tidy.out" 2>&1
	rc=$?
	reports=$(grep -cE ' (warning|error): ' "$O/tidy.out")
	if [ $rc -eq 0 ] && [ "$reports" -eq 0 ]; then
		say tidy PASS "$(grep -c '^\[' "$O/tidy.out") files, 0 reports"
	else
		say tidy FAIL "exit $rc, $reports reports ($O/tidy.out)"
	fi

	# ThreadSanitizer needs the address space laid out its way; where it is not, it starts the program again with the
	# randomization off, which the container's sandbox refuses. So the tests are started until the layout suits it
	if ! sanitized thread tsan runtime-tests; then
		say tsan FAIL "not built ($O/tsan.build.out)"
	else
		for _ in $(seq 100); do
			"$O/tsan/runtime-tests" > "$O/tsan.out" 2>&1
			rc=$?
			grep -q 'unable to disable ASLR' "$O/tsan.out" || break
		done
		if [ $rc -eq 0 ]; then
			say tsan PASS "$(tail -n 1 "$O/tsan.out"), no data race"
		else
			say tsan FAIL "exit $rc, $(grep -c 'WARNING: ThreadSanitizer' "$O/tsan.out") reports ($O/tsan.out)"
		fi
	fi

	if ! sanitized address asan protocol-tests model-tests planning-tests runtime-tests simulator-tests common-tests; then
		say asan FAIL "not built ($O/asan.build.out)"
	else
		(cd "$O/asan" && ctest -R 'tests$' -j 6 --output-on-failure) > "$O/asan.out" 2>&1
		rc=$?
		if [ $rc -eq 0 ]; then
			say asan PASS "$(grep -E 'tests passed' "$O/asan.out")"
		else
			say asan FAIL "exit $rc ($O/asan.out)"
		fi
	fi
fi

if [ $built -eq 1 ]; then
	wait $work_pid
	rc=$?
	if [ $rc -eq 0 ]; then
		say work PASS "$(tail -n 1 "$O/work.out")"
	else
		say work FAIL "$(grep -m 1 '^FAILED' "$O/work.out" || echo "exit $rc") ($O/work.out)"
	fi
else
	say work FAIL "not built"
fi

uv run python tests/layers.py > "$O/layers.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say layers PASS "$(tail -1 "$O/layers.out" | sed 's/^layers: //')"
else
	say layers FAIL "exit $rc ($O/layers.out)"
fi

uv run -m tests.macros > "$O/macros.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say macros PASS "$(tail -1 "$O/macros.out" | sed 's/^macros: //')"
else
	say macros FAIL "exit $rc ($O/macros.out)"
fi

uv run python tests/scale_bounds.py > "$O/scale.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say scale PASS "$(tail -1 "$O/scale.out" | sed 's/^scale_bounds: //')"
else
	say scale FAIL "exit $rc ($O/scale.out)"
fi

uv run python tests/units.py > "$O/units.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say units PASS "$(tail -1 "$O/units.out" | sed 's/^units: //')"
else
	say units FAIL "exit $rc: $(tail -1 "$O/units.out" | sed 's/^units: //') ($O/units.out)"
fi

# shape: said and not judged, a PASS even when the numbers could not be read
numbers=$(uv run python tests/shape.py --list "$O/shape.out" 2> "$O/shape.err")
rc=$?
if [ $rc -eq 0 ]; then
	say shape PASS "${numbers#shape: } ($O/shape.out)"
else
	say shape PASS "not read: exit $rc ($O/shape.err)"
fi

if [ $built -eq 1 ]; then
	uv run python tests/cited_numbers.py > "$O/numbers.out" 2>&1
	rc=$?
	if [ $rc -eq 0 ]; then
		say numbers PASS "$(tail -1 "$O/numbers.out" | sed 's/^cited_numbers: //')"
	else
		say numbers FAIL "exit $rc ($O/numbers.out)"
	fi
else
	say numbers FAIL "not built"
fi

# the Python's unit tests: a few seconds, and what they test (the plans' budgets, the formulas, the runs' tools)
# changes with the C++'s numbers, so the quick check runs them too
uv run -m unittest discover -p 'test_*.py' > "$O/pytests.out" 2>&1
rc=$?
if [ $rc -eq 0 ]; then
	say pytests PASS "$(grep -E '^Ran ' "$O/pytests.out")"
else
	say pytests FAIL "exit $rc ($O/pytests.out)"
fi

uv run ruff check > "$O/ruff.out" 2>&1
rc=$?
by_rc ruff $rc "$O/ruff.out"

uv run ruff format --check > "$O/format.out" 2>&1
rc=$?
git ls-files -co --exclude-standard '*.cpp' '*.h' |
	xargs uvx clang-format@21.1.8 --dry-run -Werror >> "$O/format.out" 2>&1 || rc=1
by_rc format $rc "$O/format.out"

uv run mypy > "$O/types.out" 2>&1
rc=$?
by_rc types $rc "$O/types.out"

if [ $quick -eq 0 ]; then
uv run -m emulator check > "$O/emucheck.out" 2>&1
rc=$?
by_rc emucheck $rc "$O/emucheck.out"

# the emulator's standard outputs, against the base check's (the emu/ beside its sim/) when there is one
uv run python tests/emulator_outputs.py "$O/emu" > "$O/emu.out" 2>&1
rc=$?
ebase=${base:+$(dirname "$base")/emu}
if [ $rc -ne 0 ]; then
	say emu FAIL "exit $rc ($O/emu.out)"
elif [ -z "$ebase" ] || [ ! -d "$ebase" ]; then
	say emu PASS "$(cat "$O/emu.out"), no base to compare with"
elif diff -r "$ebase" "$O/emu" > "$O/emu.diff" 2>&1; then
	say emu PASS "$(cat "$O/emu.out"), the same as $ebase"
else
	say emu FAIL "not the same as $ebase: $(grep -c '^diff\|^Only' "$O/emu.diff") files ($O/emu.diff)"
fi
fi

if [ $model -eq 1 ]; then
	if [ $built -eq 1 ]; then
		uv run -m experiments.llama.model_check > "$O/model_check.out" 2>&1
		rc=$?
		by_rc model $rc "$O/model_check.out"
	else
		say model FAIL "not built"
	fi
fi

# local_run <step> <says> <prompts> <run's arguments>: a run of the prompts (a request each) passes when it exits 0
# and says PASS: every request got the reference's tokens; and when `says` is not empty, a node's log has that event
# (its kind, and values it carries: common/line.py), what the run is there to show
local_run() {
	local step=$1 says=$2 prompts=$3
	shift 3
	if [ $built -ne 1 ]; then
		say "$step" FAIL "not built"
		return
	fi
	uv run -m experiments.run --stages 2 --shards-per-stage 2 $prompts --n-gen 32 "$@" > "$O/$step.out" 2>&1
	local rc=$?
	local dir
	dir=$(sed -n 's/^PASS: \([^ ]*\).*/\1/p' "$O/$step.out" | head -1)
	if [ $rc -ne 0 ] || [ -z "$dir" ]; then
		say "$step" FAIL "exit $rc ($O/$step.out)"
	elif [ -n "$says" ] && ! uv run -m common.line $says "$dir"/node*.log; then
		say "$step" FAIL "no node's log has the event: $says ($dir)"
	else
		say "$step" PASS "$(grep -m1 '^PASS' "$O/$step.out")"
	fi
}
if [ $local -eq 1 ]; then
	two="--prompt p0 --prompt long0:150"
	local_run local-a "" "$two" --replication 2 --node-mem fits
	local_run local-b "" "$two" --replication 2 --fault kill:1@2 --fault restart:1@6 --fault stop:5@3-5
	local_run local-c "" "$two" --nodes 9 --fault kill:1@2 --storage-mbs 200
	# local-d moves a node to shard 0, which it pulls of the one node left that holds it: a shard of 2 x 2 is 5 GB, which
	# a device's 20 Mbit would take half an hour to bring. Its links here are nearly the fastest whose sockets' buffers
	# fit the device's OS image's 4 MiB (what a link carries in two ticks, planning/sockets.h: 743 Mbit of 11 nodes);
	# the weights come at some 16 MB/s, by what is asked at a time, and the run takes six minutes
	local_run local-d "loaded rows=remote" "--prompt p0" --nodes 11 --shards-per-node 2 \
		--up-mbit 700 --down-mbit 700 \
		--fault kill:0@2 --fault kill:4@2 --fault kill:8@2 --fault kill:5@2 --fault kill:9@2 --fault kill:7@2
	# local-e: nodes 0, 1, 4 and 5 store shards 0 and 1, nodes 2 and 3 the last stage's two. With 0 and 4 gone, node 5
	# alone has another node on its shard, so it goes to shard 0. A token takes some 0.2 s at local-d's links: at 6 s
	# node 5 has long pulled the snapshot of step 7, and the 64 tokens are not all out
	local_run local-e "installed" "--prompt p0" --nodes 6 --shards-per-node 2 --n-gen 64 --set snapshot_every=8 \
		--up-mbit 700 --down-mbit 700 --fault kill:0@6 --fault kill:4@6
	if [ $built -ne 1 ]; then
		say local-wrong FAIL "not built"
	elif ! mutant mutant-sums tests/mutations/broken_sums.patch compute-node; then
		say local-wrong FAIL "the mutant not built ($O/mutant-sums)"
	else
		uv run -m experiments.run --bin "$PWD/$O/mutant-sums/bin" --stages 2 --shards-per-stage 2 --prompt p0 --n-gen 32 \
			> "$O/local-wrong.out" 2>&1
		rc=$?
		# its requester's tokens against what the run said they were to be, by the run's own record
		dir=$(sed -n 's/^FAIL: \([^ ]*\).*/\1/p' "$O/local-wrong.out" | head -1)
		if [ $rc -eq 0 ] || [ -z "$dir" ] || [ ! -s "$dir/requester0.log" ]; then
			say local-wrong FAIL "not a run with an answer of its own (exit $rc, $O/local-wrong.out)"
		else
			answers=$(uv run -m experiments.record.verdict "$dir" | grep -E '^  answers ')
			if [[ $answers == *" broken "* ]]; then
				say local-wrong PASS "broken sums caught: $(sed -E 's/^ *answers +broken +[0-9]+ +//' <<< "$answers")"
			else
				say local-wrong FAIL "broken sums not caught: no token is another ($dir: ${answers:-no verdict})"
			fi
		fi
	fi
fi

exit $failed
