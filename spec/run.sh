#!/bin/bash
# Run TLC, and hold what comes of it against expected.tsv. Inside the oldnet container, e.g.
#   docker exec -w $PWD oldnet spec/run.sh decisions/log-replay/worlds/2-stages-3-nodes-1-misjudged
#
#   run.sh <layer>/<model>/<kind>/<name> [TLC options]            one configuration, with TLC's output
#   run.sh --fast                                                 every configuration that takes a few seconds, several
#                                                                 at once: a minute or two in all
#   run.sh --all                                                  every configuration there is: hours
#   run.sh --within <seconds>                                     those that take no longer by expected.tsv
#   run.sh --changed                                              runs nothing: tells which lines of expected.tsv were
#                                                                 checked on another text of their model or
#                                                                 configuration than today's
#
# A path after any of the four keeps it to what is under it. The first three take, before the path, --changed: only what
# --changed tells; and --write: what came out goes into the table.
#
# A configuration is of one of four kinds. In worlds/ the model holds. In broken/ a rule is another, and in premises/ a
# premise does not hold: a property must fail. In apart/ is what a README says beside its tables: that a state comes
# about, or that a change of a rule holds. A world is checked on the model (<model>/<Model>.tla), the others on the
# module that extends it with what they swap in (<model>/broken/<Model>Broken.tla). The model's directory,
# observed/ideal/ (for the refinement of Ideal) and common/ (what several models share) are on the library path.
# Deadlock checking is off: a state where nothing more happens is legitimate (a request finished, every shard with a
# node and the faults spent).
#
# A run comes out as its line has it if it ends the same: "holds", with as many distinct states, or with the property
# named violated (of a property of Ideal's TLC tells the module alone: "Ideal"). A line may say that its configuration
# was not run to the end: then it is stopped after as long as it was, and told as unfinished, which is no pass. Of a
# world the actions that were never taken are named too: what never happens is not checked.
# Exits 0 if all came out as their lines have it, 1 if one did not, 3 if there is no line for it, 4 if nothing is wrong
# but something is unfinished.
#
# TLC runs at low priority on the CPUs in TLC_CPUS (a taskset list; by default 8-15,40-47: 8 cores and their
# hyperthreads, which the container must have), a worker each; where several run at once, two CPUs a run. TLC_HEAP is
# its heap.
set -eo pipefail
export LC_ALL=C  # the number of a text stands on the order of its modules: the same whatever the locale
cd "$(dirname "$0")"
spec=$PWD
table=$spec/expected.tsv
fast=5  # seconds
cpus=()
IFS=, read -ra ranges <<< "${TLC_CPUS:-8-15,40-47}"
for r in "${ranges[@]}"; do cpus+=($(seq "${r%-*}" "${r#*-}")); done

# <configuration>: sets what it is of
resolve() {
  cfg=${1%.cfg}
  local kind model
  kind=$(basename "$(dirname "$cfg")") dir=$(dirname "$(dirname "$cfg")")
  model=$(basename "$spec/$dir"/*.tla .tla)
  case $kind in
    worlds) module=$model home=$spec/$dir ;;
    broken | premises | apart) module=${model}Broken home=$spec/$dir/broken ;;
    *) echo "run.sh: $cfg is not <layer>/<model>/<worlds, broken, premises or apart>/<name>" >&2; exit 2 ;;
  esac
  [[ -f $spec/$cfg.cfg && -f $home/$module.tla ]] ||
    { echo "run.sh: no $cfg.cfg, or no $module.tla for it" >&2; exit 2; }
  library=$spec/$dir:$spec/observed/ideal:$spec/common
}

# The files of the modules that <module> stands on, itself among them
modules() {
  local place file name
  for place in "$home" ${library//:/ }; do
    file=$place/$1.tla
    [[ -f $file ]] || continue
    echo "$file"
    for name in $(sed -nE 's/^EXTENDS//p; s/.*INSTANCE +([A-Za-z]+).*/\1/p' "$file" | tr -d ,); do modules "$name"; done
    return
  done
}

# What is checked, as a number: the configuration and its modules, their comments left out
text() {
  { echo "$spec/$cfg.cfg"; modules "$module" | awk -F/ '{print $NF, $0}' | sort -u | cut -d' ' -f2; } | xargs cat |
    perl -0pe 's/\(\*.*?\*\)//gs; s/\\\*.*//g; s/[ \t]+$//mg; s/\n+/\n/g' | sha256sum | cut -c1-10
}

one() {
  resolve "$1"
  shift
  [[ $module != *Broken && " $* " != *" -coverage "* ]] && set -- "$@" -coverage 1
  local log began list line want want_states seconds limit=()
  line=$(awk -F'\t' -v c="$cfg" '$1 == c' "$table")
  IFS=$'\t' read -r _ want want_states _ seconds _ <<< "$line"
  [[ $want == unfinished ]] && limit=(timeout "$seconds")
  work=$(mktemp -d /tmp/tlc-XXXXXX) log=$work/log
  trap 'rm -rf "$work"' EXIT
  began=$SECONDS list=$(IFS=,; echo "${cpus[*]}")
  (cd "$home" && "${limit[@]}" nice -n 19 taskset -c "$list" \
    java -Xmx"${TLC_HEAP:-8g}" -XX:+UseParallelGC -DTLA-Library="$library" -cp /opt/tla/tla2tools.jar tlc2.TLC \
    -workers "${#cpus[@]}" -deadlock -noGenerateSpecTE -metadir "$work/states" -config "$spec/$cfg.cfg" \
    "$@" "$module.tla") | tee "$log" || true

  local result states depth never
  result=$(sed -nE 's/.*(Invariant|[Pp]roperty) ([A-Za-z0-9_]+) (is|was) violated.*/\2/p
                    s/.*property line .* of module ([A-Za-z]+) is violated.*/\1/p' "$log" | head -1 || true)
  [[ -z $result ]] && grep -q 'No error has been found' "$log" && result=holds
  result=${result:-unfinished}
  # (how many states were found before a failure differs from run to run)
  if [[ $result == holds || $result == unfinished ]]; then
    states=$(sed -nE 's/.* ([0-9,]+) distinct states found.*/\1/p' "$log" | tail -1 | tr -d ,)
    depth=$(sed -nE 's/.*depth of the complete state graph search is ([0-9]+).*/\1/p' "$log")
  fi
  printf 'run.sh: line: %s\t%s\t%s\t%s\t%s\t%s\n' \
    "$cfg" "$result" "${states:--}" "${depth:--}" $((SECONDS - began)) "$(text)"
  if [[ $module != *Broken ]]; then
    never=$( (tac "$log" || true) | sed '/The coverage statistics/q' |
      sed -nE 's/^<([A-Za-z0-9_]+).* line .*>: [0-9]+:([0-9]+)$/\1 \2/p' |
      awk '{n[$1] += $2} END {for (a in n) if (n[a] == 0) print a}' | sort | tr '\n' ' ')
    [[ -n $never ]] && echo "run.sh: never taken: $cfg: $never"
  fi

  [[ -n $line ]] || { echo "run.sh: NO LINE for $cfg: $result ${states:-}"; exit 3; }
  if [[ $result == unfinished && $want == unfinished ]]; then
    echo "run.sh: unfinished: $cfg: stopped after $seconds s and ${states:-no} states, with nothing violated"
    exit 4
  elif [[ $result == "$want" && ( $result != holds || $states == "$want_states" ) ]]; then
    echo "run.sh: as expected: $cfg: $result ${states:-}"
  else
    echo "run.sh: NOT AS EXPECTED: $cfg: $result ${states:-}, and not $want $want_states"
    exit 1
  fi
}

# The configurations of the table under <path>; with <seconds>, those that take no longer. The longest comes first
listed() {
  awk -F'\t' -v u="$1" -v s="${2:-1000000}" '!/^#/ && $5 <= s && index($1, u) == 1 {print $5 "\t" $1}' "$table" |
    sort -rn | cut -f2
}

# Of the configurations that come in, those that were checked on another text than today's
changed() {
  local c
  while read -r c; do
    resolve "$c"
    [[ $(text) == "$(awk -F'\t' -v c="$c" '$1 == c {print $6}' "$table")" ]] || echo "$c"
  done
}

# Runs several at once: those under <path> that take no more than <seconds>, all of them (cat) or the changed, and has
# the table take what came out, or not
many() {
  local under=$1 within=$2 only=$3 write=$4 lanes=$((${#cpus[@]} / 2))
  [[ -n $(listed "$under") ]] || { echo "run.sh: expected.tsv has nothing under $under" >&2; exit 2; }
  out=$(mktemp -d /tmp/tlc-many-XXXXXX)
  trap 'rm -rf "$out"' EXIT
  export TLC_HEAP=${TLC_HEAP:-4g} ALL="${cpus[*]}" LANES=$lanes OUT=$out RUN=$spec/run.sh
  listed "$under" "$within" | "$only" | xargs -P "$lanes" --process-slot-var=LANE -I{} bash -c '
    all=($ALL) said=$OUT/${1//\//+}
    TLC_CPUS=${all[LANE]},${all[LANE + LANES]} "$RUN" "$1" > "$said" 2>&1
    grep -hE "^run.sh: (as|NO|never|unfinished)" "$said" || echo "run.sh: NOT RUN: $1"' _ {} | tee "$out/said" || true
  # what the table has and the disk has not, and the other way round
  { listed "$under" | sed 's/$/.cfg/'; find . -name '*.cfg' | sed 's|^\./||' | grep "^$under"; } | sort | uniq -u |
    sed 's/^/run.sh: NOT IN BOTH: /' | tee -a "$out/said"
  if [[ $write == yes ]]; then
    { grep -hs '^run.sh: line: ' "$out"/*+* || true; } | sed 's/^run.sh: line: //' > "$out/lines"
    { grep '^#' "$table"
      awk -F'\t' '!/^#/ && !($1 in line) {name[++n] = $1} {line[$1] = $0} END {for (i in name) print line[name[i]]}' \
        "$table" "$out/lines" | sort; } > "$out/table"
    cp "$out/table" "$table"
  fi
  local wrong unfinished
  wrong=$(grep -c '^run.sh: NO' "$out/said" || true) unfinished=$(grep -c '^run.sh: unfinished' "$out/said" || true)
  echo "run.sh: $(grep -c '^run.sh: as expected' "$out/said" || true) as expected, $wrong not," \
    "$unfinished unfinished, in $SECONDS s"
  ((wrong == 0)) || exit 1
  ((unfinished == 0)) || exit 4
}

case ${1:-} in
  --fast | --all | --within)
    seconds=$fast only=cat write=no
    [[ $1 == --all ]] && seconds=
    [[ $1 == --within ]] && { seconds=$2; shift; }
    shift
    [[ ${1:-} == --changed ]] && { only=changed; shift; }
    [[ ${1:-} == --write ]] && { write=yes; shift; }
    many "${1:-}" "$seconds" "$only" "$write" ;;
  --changed) listed "${2:-}" | changed ;;
  '' | -*) sed -n '2,/^[^#]/s/^# \{0,1\}//p' "$spec/run.sh"; exit 2 ;;
  *) one "$@" ;;
esac
