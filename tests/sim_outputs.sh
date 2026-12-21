#!/bin/bash
# tests/sim_outputs.sh [-P N] <simulate> <out dir>: the simulation's 14 standard outputs, the runs whose output
# must not change in a change that keeps the protocol's behaviour (byte for byte): the suite, seven random sets,
# three runs with every node's log, a request to the end of the context (2048 positions, the checkpoints and the
# values kept as by default), two on the target layout with the model's profile (641 nodes, a quarter of them killed at
# random; 961, half). The last three also count the protocol's own work: past 10% of a device's core on average, or
# an input's work grown a quarter from the first eighth of the tokens to the last, they fail (its lines, protocol-cost
# ..., are the host's, not the run's: compared without them). N runs at once (6 unless given); the two large ones take
# the longest.
# <out dir>/jobs is the commands run (it names the binary, so it is not one of the outputs); <out dir>/done
# is made when all have ended. Run from anywhere: it works from the repository's root.
ulimit -c 0
set -u
P=6
if [ "${1:-}" = -P ]; then
	P=$2
	shift 2
fi
if [ $# -ne 2 ]; then
	echo "usage: tests/sim_outputs.sh [-P N] <simulate> <out dir>" >&2
	exit 2
fi
B=$(realpath "$1")
O=$(realpath -m "$2")
cd "$(dirname "$0")/.." || exit 2
[ -x "$B" ] || { echo "sim_outputs.sh: $B: not a program" >&2; exit 2; }
rm -rf "${O:?}"
mkdir -p "$O"
cat > "$O/jobs" <<JOBS
$B --suite > $O/suite.txt 2>&1
$B --random 100 --first 1 --hard --oneway --each > $O/hard.txt 2>&1
$B --random 50 --first 1000 --long --oneway --set checkpoint_every=8 --each > $O/long.txt 2>&1
$B --random 50 --first 3000 --deleg --oneway --each > $O/deleg.txt 2>&1
$B --random 50 --first 4000 --csever --oneway --each > $O/csever.txt 2>&1
$B --random 50 --first 2000 --prefill --requests 3 --oneway --each > $O/prefill.txt 2>&1
$B --random 50 --first 1 --hard --oneway --allreduces 6 --each > $O/ar6.txt 2>&1
$B --random 50 --first 5000 --chunks --oneway --allreduces 6 --each > $O/chunks.txt 2>&1
$B --stages 3 --P 3 --replication 2 --spares 4 --n-gen 40 --fault kill:4@10 --fault kill:13@10 --verbose > $O/v1.txt 2>&1
$B --stages 3 --P 3 --replication 2 --spares 4 --prompt 64 --n-gen 24 --requests 2 --loss 0.02 --fault restart:5@3-8 --fault cut:0-2@4-6 --set checkpoint_every=8 --verbose > $O/v2.txt 2>&1
$B --stages 3 --P 3 --replication 2 --spares 4 --n-gen 40 --fault cut:c@4 --fault stop:7@6-9 --verbose > $O/v3.txt 2>&1
$B --stages 3 --P 3 --replication 2 --spares 4 --prompt 64 --n-gen 1984 --protocol-cost 10 > $O/context.txt 2>&1
$B --stages 20 --P 16 --replication 2 --spares 1 --store 5 --profile simulator/profiles/qwen4-20x16.txt --n-gen 16 --prompt 7 --loss 0.001 --fault killrand:0.25@30 --seed 1 --protocol-cost 10 > $O/n641-25.txt 2>&1
$B --stages 20 --P 16 --replication 3 --spares 1 --store 5 --profile simulator/profiles/qwen4-20x16.txt --n-gen 16 --prompt 7 --loss 0.001 --fault killrand:0.5@30 --seed 2 --protocol-cost 10 > $O/n961-50.txt 2>&1
JOBS
tr '\n' '\0' < "$O/jobs" | xargs -0 -P "$P" -I{} bash -c '{}'
touch "$O/done"
