#include "planning/numbers.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <print>

#include "device/network.h"
#include "protocol/base/settings.h"

namespace planning {

double told_s(int N, double meet_s, double trip_s)
{
	const double n = std::max(N, 3);
	return (std::log(n) / std::log(3.0) + std::log(std::log(n))) * (meet_s + trip_s);
}

// the least whole number of ms in s, as a timeout is set
static double whole_ms(double s)
{
	return std::ceil(s * 1e3 - 1e-6);
}

Numbers numbers(const Conditions &c, const Chosen &chosen)
{
	Numbers n;
	const double F = chosen.timeout_s, T = chosen.poll_s;
	// An answer has come by a round trip and a tick; a node that left three asks unanswered is quiet (4 A: the asks at
	// 0, A and 3 A), and no value is asked of it
	const double A = 2 * c.trip_s + c.tick_s;
	n.ask_again_s = A;
	// The timeout at the least: no node that is there is taken as gone: the oldest word of one is within the timeout by a
	// half again, and by a silence (a poll period and 4 A: a node that heard nothing for less goes on by the words it
	// had). At the most: what replacing a node takes. Waiting longer for a silent node than its replacement takes loses
	// whatever the silence turns out to be
	n.told_s = told_s(c.N, chosen.meet_s, c.trip_s);
	n.timeout_s.least = n.told_s + std::max(n.told_s / 2, T + 4 * A);
	const double replaced_s = c.trip_s + c.tick_s + c.load_s;
	n.timeout_s.most = std::max(replaced_s, whole_ms(n.timeout_s.least) / 1e3);
	n.outage_s = std::max(F - n.told_s, 0.0);
	// The poll period: no shorter than an answer takes; no longer than leaves the oldest word of a node that is there
	// within the timeout with a node that heard nothing for a period and 4 A (the verdict). An ask kept is kept three of
	// them, whatever the timeout: a longer period only makes each thing that goes by it later
	n.poll_s = { A, std::max(A, F - n.told_s - 4 * A) };
	// The last word of a node is older than its end. A word is as old as the stamp it echoes (Evidence::known_alive),
	// said a trip before it. A node answers the others of its stage once a poll period each, and two nodes a meeting
	// period: the last of those answers left a gap between two of them before. And who judges it has the word of
	// another's column, one more trip old and half a unit, for a column's are rounded up (drawn: about one such hop,
	// whatever the number of nodes)
	n.last_word_s = 2 * c.trip_s + 1 / (std::max(c.P - 1, 0) / T + 2 / chosen.meet_s) + (double)protocol::ago_unit / 2e9;
	// The pause after a shard's last node is lost, from the fault to the next token: found (a timeout after the last word
	// of it every node takes it as gone, and the one to go to its shard goes at its next meeting period: half of one on
	// average), its replacement's shard loaded (its weights pulled first where the replacement's storage does not hold
	// them), the step the fault met computed through every stage; and before it, not said here, the request's steps so
	// far replayed on that shard, of its logs
	n.find_s = F - n.last_word_s + chosen.meet_s / 2;
	n.pause_least_s = n.find_s + c.load_s + c.G * c.step_s;
	n.pull_s = c.pull_s;
	// A parity: every so many pieces as the protocol gives them (Timing::run). A run of fewer pieces than parity_from
	// saves less than its parity costs, by the same reckoning: g p of the times one is lost, which takes a repair, against
	// a piece more on the link
	protocol::Timing times;
	times.tick = (uint64_t)std::llround(c.tick_s * 1e9);
	const protocol::Link l{ .trip_ns = (uint64_t)std::llround(c.trip_s * 1e9), .up_mbit = c.up_mbit, .loss = c.loss };
	n.run = (int)times.run(l);
	const double piece = (double)times.on_link(l, device::min_mtu - device::ip_udp_header_bytes) / 1e9;
	n.parity_from = c.loss > 0 ? piece / (c.loss * (double)(times.ask_again(l) + 2 * l.trip_ns) / 1e9) : 1e9;

	// the verdict
	if (F < n.timeout_s.least - 1e-9)
		n.fails.push_back({ "failure_timeout_ms",
				    std::format("a timeout of {:.0f} ms is less than the {:.0f} ms that leave {:.0f} ms (a half again, or as long as a node "
						"may hear nothing before it judges anew) above the oldest word a node has of one that is there, {:.0f} "
						"ms old: a node alive is taken as gone",
						F * 1e3, n.timeout_s.least * 1e3, (n.timeout_s.least - n.told_s) * 1e3, n.told_s * 1e3) });
	else if (F > n.timeout_s.most + 1e-9)
		n.costs.push_back({ "failure_timeout_ms", std::format("a timeout of {:.0f} ms is more than the {:.0f} ms a node's replacement takes", F * 1e3,
								     replaced_s * 1e3) });
	if (T < n.poll_s.least - 1e-9)
		n.fails.push_back({ "poll_ms", std::format("a poll period of {:.0f} ms is less than the {:.0f} ms an answer takes", T * 1e3, A * 1e3) });
	// A node that heard nothing for a poll period and 4 A judges anew by the words it has (Evidence::silence): a longer
	// period leaves the oldest word of a node that is there older than the timeout
	else if (T > n.poll_s.most + 1e-9)
		n.fails.push_back({ "poll_ms", std::format("a poll period of {:.0f} ms is more than the {:.0f} ms that leave the oldest word a node has of one "
							  "that is there, {:.0f} ms old, within the timeout with a node that heard nothing that long and 4 A: a "
							  "node alive is taken as gone",
							  T * 1e3, n.poll_s.most * 1e3, n.told_s * 1e3) });
	return n;
}

double failure_timeout_ms(const Conditions &c, double chosen_ms, double poll_ms, double meet_ms)
{
	return std::max(chosen_ms, whole_ms(numbers(c, Chosen{ chosen_ms / 1e3, poll_ms / 1e3, meet_ms / 1e3 }).timeout_s.least));
}

std::string Numbers::figures(const Chosen &chosen) const
{
	return std::format("F_ms {:.0f} F_least_ms {:.0f} F_most_ms {:.0f} A_ms {:.0f} outage_s {:.2f} told_s {:.2f} "
			   "T_ms {:.0f} T_least_ms {:.0f} T_most_ms {:.0f} find_s {:.2f} pause_least_s {:.1f} pull_more_s {:.1f} parity_run {} "
			   "parity_from {:.1f}",
			   chosen.timeout_s * 1e3, timeout_s.least * 1e3, timeout_s.most * 1e3, ask_again_s * 1e3, outage_s, told_s,
			   chosen.poll_s * 1e3, poll_s.least * 1e3, poll_s.most * 1e3, find_s, pause_least_s, pull_s, run, parity_from);
}

void Numbers::print(FILE *f, const Chosen &chosen) const
{
	std::println(f, "numbers: failure_timeout_ms {:.0f}, of {:.0f} to {:.0f} (at the least the oldest word of a node that is there, and what may be added "
			"to it; at the most a replacement)",
		     chosen.timeout_s * 1e3, timeout_s.least * 1e3, timeout_s.most * 1e3);
	std::println(f, "numbers:   so a node cut off or stopped for {:.2f} s is taken as gone by none (the oldest word of one that is there is {:.2f} s old)",
		     outage_s, told_s);
	std::println(f, "numbers: poll_ms {:.0f}, of {:.0f} to {:.0f}", chosen.poll_s * 1e3, poll_s.least * 1e3, poll_s.most * 1e3);
	std::println(f, "numbers:   so a shard lost is found in {:.2f} s on average, and the request pauses {:.1f} s at least from the fault to its next "
			"token (and as long as its steps so far take to replay), {:.1f} s more where the replacement's storage does not hold the shard",
		     find_s, pause_least_s, pull_s);
	std::println(f, "numbers: a parity for every {} pieces at most, none worth it for a run of fewer than {:.1f}", run, parity_from);
	for (const Out &o : fails)
		std::println(f, "numbers: OUT of its range, and a premise of the rules fails: {}", o.why);
	for (const Out &o : costs)
		std::println(f, "numbers: out of its range, at a cost: {}", o.why);
}

}	// namespace planning
