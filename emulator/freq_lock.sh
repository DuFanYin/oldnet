#!/bin/bash
# emulator/freq_lock.sh: lock the experiment's cores of the host to one clock for a timed run, and put them back.
# The padding charges a node's ops other than its products as a multiple of its host thread's CPU time, and
# its products by a table of the host's costs made as the run starts (docs/compute.md, Nodes as devices), so the
# emulated device is as fast as the host core's clock, which moves with the host's load; locked, it does not. Run on the host itself (not in the container), as root: the container's /sys is read only.
#
#   sudo emulator/freq_lock.sh lock CPUS KHZ [-- COMMAND...]
#        each CPU of CPUS (e.g. 1-23,33) and its other hardware thread (a core has one clock) locked at KHZ
#        (scaling_min_freq = scaling_max_freq = KHZ), what they were kept in the state file first; then COMMAND
#        is run, or, without one, the lock holds until this script is stopped (Ctrl-C, SIGTERM, SIGHUP). However
#        it ends the CPUs are put back as they were (trap); if it was killed outright, `restore` does it.
#   sudo emulator/freq_lock.sh restore
#        the CPUs of the state file put back as they were, and the state file removed
#   emulator/freq_lock.sh check
#        locks left from before: a state file (a lock not put back), and CPUs whose scaling_min_freq is their
#        scaling_max_freq or whose limits are not their CPU's (cpuinfo_min_freq, cpuinfo_max_freq); exit 1 if any
#   --dry-run (before the mode): say what would be written, write nothing (the state file neither)
#   --sys DIR, --state FILE (before the mode): another /sys (a copy, to try it), another state file
#
# The boost (/sys/devices/system/cpu/cpufreq/boost, and each CPU's) is not touched: a KHZ above the CPUs' clock
# without it holds only while it is on. Which clock a timed run takes is to be chosen from what the cores hold
# with every one of them busy (scaling_cur_freq under load). The state file is under /run, which a reboot empties,
# as it does the locks.
ulimit -c 0
set -u

sys=/sys
state=/run/oldnet-freq-lock.state
dry=0
saved=		# the state lock saved: what finish puts back
while [ $# -gt 0 ]; do
	case $1 in
	--dry-run) dry=1 ;;
	--sys) sys=$2; shift ;;
	--state) state=$2; shift ;;
	*) break ;;
	esac
	shift
done
mode=${1:-}
[ $# -gt 0 ] && shift
cpu_dir=$sys/devices/system/cpu

usage() {
	sed -n '2,/^ulimit/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' >&2
	exit 2
}

# the CPUs of a list such as 1-3,7
expand() {
	local part a b
	for part in ${1//,/ }; do
		if [[ $part =~ ^([0-9]+)-([0-9]+)$ ]]; then
			a=${BASH_REMATCH[1]} b=${BASH_REMATCH[2]}
			[ "$a" -le "$b" ] || { echo "freq_lock: $part: not a range" >&2; return 1; }
			seq "$a" "$b"
		elif [[ $part =~ ^[0-9]+$ ]]; then
			echo "$part"
		else
			echo "freq_lock: $part: not a CPU or a range" >&2
			return 1
		fi
	done
}

get() { cat "$cpu_dir/cpu$1/cpufreq/$2" 2>/dev/null; }

# write value to a CPU's file (or say so, with --dry-run)
put() {
	local f=$cpu_dir/cpu$1/cpufreq/$2
	if [ $dry -eq 1 ]; then
		echo "would write $3 to $f"
		return 0
	fi
	echo "$3" > "$f" || { echo "freq_lock: cannot write $3 to $f" >&2; return 1; }
}

# set a CPU's limits to min and max in the order that keeps min <= max all along
limits() {
	local c=$1 lo=$2 hi=$3 cur_max
	cur_max=$(get "$c" scaling_max_freq)
	if [ "$lo" -gt "$cur_max" ]; then
		put "$c" scaling_max_freq "$hi" && put "$c" scaling_min_freq "$lo"
	else
		put "$c" scaling_min_freq "$lo" && put "$c" scaling_max_freq "$hi"
	fi
}

# the CPUs as the state's lines (cpu min max) say they were; 1 if one of them would not take it
put_back() {
	local c lo hi bad=0
	while read -r c lo hi; do
		[[ $c =~ ^[0-9]+$ ]] || continue
		limits "$c" "$lo" "$hi" || bad=1
		if [ $dry -eq 0 ] && { [ "$(get "$c" scaling_min_freq)" != "$lo" ] || [ "$(get "$c" scaling_max_freq)" != "$hi" ]; }; then
			echo "freq_lock: cpu$c: not put back to $lo-$hi kHz (it says $(get "$c" scaling_min_freq)-$(get "$c" scaling_max_freq))" >&2
			bad=1
		fi
	done
	return $bad
}

restore() {
	[ -f "$state" ] || { echo "freq_lock: no state file $state: nothing to put back"; return 0; }
	if put_back < "$state"; then
		if [ $dry -eq 1 ]; then
			echo "would remove $state"
		else
			rm -f "$state"
			echo "freq_lock: the CPUs of $state put back"
		fi
	else
		echo "freq_lock: some CPUs not put back; $state kept" >&2
		return 1
	fi
}

check() {
	local found=0 d c lo hi cmin cmax
	if [ -f "$state" ]; then
		echo "a lock not put back: $state ($(head -1 "$state")); sudo $0 restore"
		found=1
	fi
	for d in "$cpu_dir"/cpu[0-9]*; do
		c=${d##*cpu}
		[ -r "$d/cpufreq/scaling_min_freq" ] || continue
		lo=$(get "$c" scaling_min_freq) hi=$(get "$c" scaling_max_freq)
		cmin=$(get "$c" cpuinfo_min_freq) cmax=$(get "$c" cpuinfo_max_freq)
		if [ "$lo" = "$hi" ]; then
			echo "cpu$c locked at $lo kHz"
			found=1
		elif [ "$lo" != "$cmin" ] || [ "$hi" != "$cmax" ]; then
			echo "cpu$c limited to $lo-$hi kHz (its CPU: $cmin-$cmax)"
			found=1
		fi
	done
	[ $found -eq 0 ] && echo "no locks: every CPU's limits are its CPU's, and no state file"
	return $found
}

lock() {
	local list=${1:-} khz=${2:-}
	[ -n "$list" ] && [[ $khz =~ ^[0-9]+$ ]] || usage
	shift 2
	if [ $# -gt 0 ]; then
		[ "$1" = "--" ] || usage
		shift
	fi
	if [ -f "$state" ]; then
		echo "freq_lock: a lock not put back ($state): sudo $0 restore first" >&2
		exit 1
	fi
	local want c s cpus=() seen=" "
	want=$(expand "$list") || exit 2
	for c in $want; do	# each CPU and its core's other threads
		[ -r "$cpu_dir/cpu$c/cpufreq/scaling_max_freq" ] || { echo "freq_lock: cpu$c: no cpufreq in $cpu_dir" >&2; exit 1; }
		for s in $(expand "$(cat "$cpu_dir/cpu$c/topology/thread_siblings_list")"); do
			if [[ $seen != *" $s "* ]]; then
				seen="$seen$s "
				cpus+=("$s")
			fi
		done
	done
	for c in "${cpus[@]}"; do
		if [ "$khz" -lt "$(get "$c" cpuinfo_min_freq)" ] || [ "$khz" -gt "$(get "$c" cpuinfo_max_freq)" ]; then
			echo "freq_lock: $khz kHz is outside cpu$c's $(get "$c" cpuinfo_min_freq)-$(get "$c" cpuinfo_max_freq)" >&2
			exit 1
		fi
	done
	local added=$(( ${#cpus[@]} - $(echo "$want" | wc -w) ))
	echo "freq_lock: CPUs ${cpus[*]} ($added of them the other threads of the cores given) at $khz kHz; driver" \
	     "$(get "${cpus[0]}" scaling_driver), governor $(get "${cpus[0]}" scaling_governor), boost" \
	     "$(cat "$cpu_dir/cpufreq/boost" 2>/dev/null || echo '(none)') (not touched)"
	# what they were, first: what restore puts back
	local text="# locked $(date '+%F %T') at $khz kHz: cpu scaling_min_freq scaling_max_freq before"$'\n'
	for c in "${cpus[@]}"; do
		text+="$c $(get "$c" scaling_min_freq) $(get "$c" scaling_max_freq)"$'\n'
	done
	saved=$text
	if [ $dry -eq 1 ]; then
		printf 'would write to %s:\n%s' "$state" "$text"
	else
		printf '%s' "$text" > "$state" || { echo "freq_lock: cannot write $state" >&2; exit 1; }
	fi
	trap 'finish' EXIT
	trap 'exit 130' INT
	trap 'exit 143' TERM
	trap 'exit 129' HUP
	local bad=0
	for c in "${cpus[@]}"; do
		limits "$c" "$khz" "$khz" || bad=1
		if [ $dry -eq 0 ] && { [ "$(get "$c" scaling_min_freq)" != "$khz" ] || [ "$(get "$c" scaling_max_freq)" != "$khz" ]; }; then
			echo "freq_lock: cpu$c did not take $khz kHz (it says $(get "$c" scaling_min_freq)-$(get "$c" scaling_max_freq))" >&2
			bad=1
		fi
	done
	[ $bad -eq 0 ] || exit 1
	if [ $# -gt 0 ]; then
		"$@"
		return $?
	fi
	[ $dry -eq 1 ] && return 0
	echo "freq_lock: locked; stop this script (Ctrl-C) to put them back"
	while :; do
		sleep 3600 &
		wait $!
	done
}

# on the way out of lock, however it ends: the CPUs put back
finish() {
	local rc=$?
	trap - EXIT INT TERM HUP
	jobs -p | xargs -r kill 2>/dev/null	# the wait's sleep
	if [ $dry -eq 1 ]; then
		echo "on the way out:"
		put_back <<< "$saved"
		echo "would remove $state"
	else
		restore || rc=1
	fi
	exit $rc
}

case $mode in
lock) lock "$@" ;;
restore) restore ;;
check) check ;;
*) usage ;;
esac
