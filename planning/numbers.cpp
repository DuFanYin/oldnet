#include "planning/numbers.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <print>

#include "device/network.h"
#include "protocol/base/settings.h"

namespace planning {

namespace {

// the asks whose answer is back within f, each twice as long after the one before as that was after its own (the first
// after a: Evidence::ask_interval)
int asks_within(double f, double a)
{
	return a > 0 && f >= a ? (int)std::floor(std::log2(f / a) + 1e-9) + 1 : 0;
}

}	// namespace

double told_s(int N, double meet_s, double trip_s)
{
	const double n = std::max(N, 3);
	return (std::log(n) / std::log(3.0) + std::log(std::log(n))) * (meet_s + trip_s);
}

Numbers numbers(const Conditions &c, const Chosen &chosen)
{
	Numbers n;
	const double F = chosen.timeout_s, T = chosen.poll_s;
	// An answer has come by a round trip and a tick; a node that left three asks unanswered is quiet (4 A: the asks at
	// 0, A and 3 A), and no value is asked of it
	const double A = 2 * c.trip_s + c.tick_s;
	n.ask_again_s = A;
	// Absent: as many asks more as make a node alive taken as absent by loss cost no more than one taken as quiet. A
	// node wrongly quiet costs the value asked of it 4 A, with the odds of three asks lost; one wrongly absent costs its
	// replacement (another goes to its shard and loads it), with the odds of n
	const double q = 1 - (1 - c.loss) * (1 - c.loss), replace = c.trip_s + c.tick_s + c.load_s;
	n.asks_least = 3;
	if (q > 0 && replace > 4 * A)
		n.asks_least += (int)std::ceil(std::log(replace / (4 * A)) / std::log(1 / q) - 1e-9);
	// The timeout at the least: that ask's answer is back (the asks at (2^i - 1) A); and the coordinator's device
	// carries its round, of half a timeout, when every node takes every ask that fits the timeout, as a cut makes them.
	// At the most: what replacing a node takes. Waiting longer for a silent node than its replacement takes loses
	// whatever the silence turns out to be
	n.by_asks_s = n.by_round_s = std::ldexp(A, n.asks_least - 1);
	for (int i = 0; i < 64; i++) {
		const double round = asks_within(n.by_round_s, A) * 2 * std::max(c.N - 1, 0) * c.poll_s;
		if (round <= n.by_round_s)
			break;
		n.by_round_s = round;
	}
	// ... and no node that is there is taken as gone: the oldest word of one is within the timeout by a half again, and
	// by a silence (a poll period and 4 A: a node that heard nothing for less goes on by the words it had)
	n.told_s = told_s(c.N, chosen.meet_s, c.trip_s);
	n.by_told_s = n.told_s + std::max(n.told_s / 2, T + 4 * A);
	n.timeout_s.least = std::max(n.by_round_s, n.by_told_s);
	n.timeout_s.most = std::max(replace, n.timeout_s.least);
	n.absent_odds = std::pow(q, asks_within(F, A));
	n.outage_s = std::max(F - n.told_s, 0.0);
	n.polls_share = F > 0 ? 2 * std::max(c.N - 1, 0) * c.poll_s / F : 0;
	// The poll period: no shorter than an answer takes; no longer than leaves two of them in the timeout a node listens
	// through before it may take the coordinator's role (the verdict). An ask kept is kept three of them, whatever the
	// timeout: a longer period only makes each thing that goes by it later
	n.poll_s = { A, std::max(A, (F - c.tick_s) / 2) };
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
				    n.by_told_s > n.by_round_s
					    ? std::format("a timeout of {:.0f} ms is less than the {:.0f} ms that leave {:.0f} ms (a half again, or as long as a node "
							  "may hear nothing before it judges anew) above the oldest word a node has of one that is there, {:.0f} "
							  "ms old: a node alive is taken as gone",
							  F * 1e3, n.by_told_s * 1e3, (n.by_told_s - n.told_s) * 1e3, n.told_s * 1e3)
				    : n.by_round_s > n.by_asks_s
					    ? std::format("a timeout of {:.0f} ms is less than the {:.0f} ms the coordinator's device takes for its round when every "
							  "node takes every ask: {} nodes, each asked {} times within it, {:.3f} ms of its device an ask: a node "
							  "alive is taken as absent",
							  F * 1e3, n.timeout_s.least * 1e3, std::max(c.N - 1, 0), asks_within(n.timeout_s.least, A), c.poll_s * 1e3)
					    : std::format("a timeout of {:.0f} ms is less than the {:.0f} ms in which {} asks are answered (an answer comes "
							  "by {:.0f} ms): loss alone takes a node alive as absent",
							  F * 1e3, n.timeout_s.least * 1e3, n.asks_least, A * 1e3) });
	else if (F > n.timeout_s.most + 1e-9)
		n.costs.push_back({ "failure_timeout_ms", std::format("a timeout of {:.0f} ms is more than the {:.0f} ms a node's replacement takes", F * 1e3,
								     n.timeout_s.most * 1e3) });
	if (T < n.poll_s.least - 1e-9)
		n.fails.push_back({ "poll_ms", std::format("a poll period of {:.0f} ms is less than the {:.0f} ms an answer takes", T * 1e3, A * 1e3) });
	// A node may take the coordinator's role once it has listened a timeout through, by what the nodes before it in the
	// order said last; each says whether it can be spared by what it heard of its own shard's nodes, asked once a poll
	// period from its first on. With fewer than two periods in the timeout it goes by answers given before that, each of
	// which says "not to be spared", and several take the role at once
	else if (T > n.poll_s.most + 1e-9)
		n.fails.push_back({ "poll_ms", std::format("a poll period of {:.0f} ms leaves fewer than two of them in the timeout a node listens through before it may take "
							  "the coordinator's role ({:.0f} ms at most): several take it at once",
							  T * 1e3, n.poll_s.most * 1e3) });
	return n;
}

double failure_timeout_ms(const Conditions &c, double chosen_ms, double poll_ms, double meet_ms)
{
	const double least = numbers(c, Chosen{ chosen_ms / 1e3, poll_ms / 1e3, meet_ms / 1e3 }).timeout_s.least * 1e3;
	return std::max(chosen_ms, std::ceil(least - 1e-6));
}

void Numbers::print(FILE *f, const Chosen &chosen) const
{
	std::println(f, "numbers: failure_timeout_ms {:.0f}, of {:.0f} to {:.0f} (an answer has come by {:.0f} ms, {} asks unanswered at the least; a "
			"replacement at the most)",
		     chosen.timeout_s * 1e3, timeout_s.least * 1e3, timeout_s.most * 1e3, ask_again_s * 1e3, asks_least);
	std::println(f, "numbers:   so a node cut off or stopped for {:.2f} s is taken as gone by none (the oldest word of one that is there is {:.2f} s "
			"old); loss alone takes a node alive as absent with {:.1e} an ask of a round; the coordinator's polls take {:.1f}% of its device",
		     outage_s, told_s, absent_odds, polls_share * 100);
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
