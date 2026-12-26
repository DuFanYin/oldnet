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

int steps(double s, double a_step)
{
	return a_step > 0 && s > 0 ? (int)std::ceil(s / a_step - 1e-9) : 0;
}

}	// namespace

Numbers numbers(const Conditions &c, const Chosen &chosen)
{
	Numbers n;
	const double link = c.up_mbit * 1e6 / 8;	// bytes a second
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
	n.timeout_s.least = std::ldexp(A, n.asks_least - 1);
	const double by_asks = n.timeout_s.least;
	for (int i = 0; i < 64; i++) {
		const double round = asks_within(n.timeout_s.least, A) * 2 * std::max(c.N - 1, 0) * c.poll_s;
		if (round <= n.timeout_s.least)
			break;
		n.timeout_s.least = round;
	}
	n.timeout_s.most = std::max(replace, n.timeout_s.least);
	n.absent_odds = std::pow(q, asks_within(F, A));
	n.outage_s = F / 2;
	n.pause_s = std::max(F - 2 * c.trip_s, 0.0);
	n.polls_share = F > 0 ? 2 * std::max(c.N - 1, 0) * c.poll_s / F : 0;
	// The poll period: no shorter than an answer takes; no longer than leaves two of them in the timeout a node listens
	// through before it may take the coordinator's role (the verdict). An ask kept is kept three of them, whatever the
	// timeout: a longer period only makes each thing that goes by it later
	n.poll_s = { A, std::max(A, (F - c.tick_s) / 2) };
	// The low watermark a node goes by: the coordinator hears a node once a round, decides once a poll period and tells
	const double age = F / 2 + T + c.trip_s;
	n.low_watermark_age_s = age;
	// A step computed again: the tokens known, the steps go as a pipeline, a step on every stage
	const double again = c.step_s;
	n.recompute_step_s = again;
	// A checkpoint's copies: a shard's node gives them one after another, behind the steps' values on its link up. One is completed once the low watermark is past it, the copies are given and stored, the
	// coordinator has heard of them in a round and decided
	const double busy = c.token_s > 0 ? std::min(0.99, c.step_up_bytes / (link * c.token_s)) : 0;
	n.give_s = std::max(c.copies, 0) * device::wire_bytes(c.checkpoint_bytes) / link / (1 - busy);
	const double stored = c.storage_mbs > 0 ? 2 * (double)c.checkpoint_bytes / (c.storage_mbs * 1e6) : 0;
	n.complete_s = age + n.give_s + stored + F / 2 + T;
	// The pause after a shard's last node is lost, from the fault to the next token: found (the timeout, half a round
	// and half a poll period on average), its replacement's shard loaded (its weights pulled first where the
	// replacement's storage does not hold them), the step the fault met computed through every stage, and before it
	// the steps since the completed checkpoint again, as a pipeline
	n.find_s = F + F / 4 + T / 2;
	const int behind = steps(n.complete_s, c.token_s), E = chosen.checkpoint_every;
	n.pause_least_s = n.find_s + c.load_s + c.G * c.step_s;
	n.pause_most_s = E > 0 ? n.pause_least_s + (E - 1 + behind) * again : 0;
	n.pull_s = c.pull_s;
	// The interval at the least: a checkpoint's copies are given, and heard of, before the next is taken (closer, the
	// coordinator goes on completing the one it is at, and those taken meanwhile are never completed). At the most: the steps it adds take no longer than the rest of the pause, so the pause is at
	// most twice the least there can be
	n.checkpoint_every = { (double)std::max(1, steps(F / 2 + n.give_s, c.token_s)), (double)std::max(1, steps(n.pause_least_s, again)) };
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
				    n.timeout_s.least > by_asks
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
	if (E > 0 && E < n.checkpoint_every.least)
		n.costs.push_back({ "checkpoint_every", std::format("a checkpoint every {} steps is closer than the {:.0f} in which one is completed: those "
								   "between are taken and never completed",
								   E, n.checkpoint_every.least) });
	else if (E > n.checkpoint_every.most)
		n.costs.push_back({ "checkpoint_every", std::format("a checkpoint every {} steps is further apart than the {:.0f} whose steps take as long to "
								   "compute again as the rest of the pause",
								   E, n.checkpoint_every.most) });
	return n;
}

double failure_timeout_ms(const Conditions &c, double chosen_ms)
{
	const double least = numbers(c, Chosen{ chosen_ms / 1e3 }).timeout_s.least * 1e3;
	return std::max(chosen_ms, std::ceil(least - 1e-6));
}

void Numbers::print(FILE *f, const Chosen &chosen) const
{
	std::println(f, "numbers: failure_timeout_ms {:.0f}, of {:.0f} to {:.0f} (an answer has come by {:.0f} ms, {} asks unanswered at the least; a "
			"replacement at the most)",
		     chosen.timeout_s * 1e3, timeout_s.least * 1e3, timeout_s.most * 1e3, ask_again_s * 1e3, asks_least);
	std::println(f, "numbers:   so a cut of {:.2f} s and a pause of {:.2f} s take no node as absent; loss alone takes a node alive as absent with "
			"{:.1e} an ask of a round; the coordinator's polls take {:.1f}% of its device",
		     outage_s, pause_s, absent_odds, polls_share * 100);
	std::println(f, "numbers: poll_ms {:.0f}, of {:.0f} to {:.0f}; the low watermark {:.2f} s old at most", chosen.poll_s * 1e3, poll_s.least * 1e3,
		     poll_s.most * 1e3, low_watermark_age_s);
	std::println(f, "numbers: checkpoint_every {}, of {:.0f} to {:.0f} (its copies take a giver's link up {:.1f} s, it is completed within {:.1f} s; a "
			"step computed again takes {:.2f} s)",
		     chosen.checkpoint_every, checkpoint_every.least, checkpoint_every.most, give_s, complete_s, recompute_step_s);
	std::println(f, "numbers:   so a shard lost is found in {:.2f} s on average, and the request pauses {:.1f} to {} s from the fault to its next "
			"token, {:.1f} s more where the replacement's storage does not hold the shard",
		     find_s, pause_least_s, pause_most_s > 0 ? std::format("{:.1f}", pause_most_s) : "its length", pull_s);
	std::println(f, "numbers: a parity for every {} pieces at most, none worth it for a run of fewer than {:.1f}", run, parity_from);
	for (const Out &o : fails)
		std::println(f, "numbers: OUT of its range, and a premise of the rules fails: {}", o.why);
	for (const Out &o : costs)
		std::println(f, "numbers: out of its range, at a cost: {}", o.why);
}

}	// namespace planning
