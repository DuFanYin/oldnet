// Tests of the ranges the conditions leave the numbers a person chooses, what follows of the numbers chosen, and the
// verdict (planning/numbers.h): each formula on conditions whose result is counted by hand.
#include <algorithm>
#include <cmath>

#include "planning/numbers.h"
#include "tests/check.h"

using namespace planning;

namespace {

bool near(double a, double b, double within = 1e-6) { return std::fabs(a - b) <= within; }

// 20 stages of 16 shards, a node a shard and one more, four copies of a checkpoint a giver, the study's link (a trip of 24 ms, 20 Mbit/s
// up, a datagram in a thousand lost); a shard loads in 5.3 s (pulled first in 53.4 s),
// a step of a token takes a stage 0.35 s
Conditions study()
{
	Conditions c;
	c.N = 321;
	c.G = 20;
	c.P = 16;
	c.copies = 4;
	c.poll_s = 0.0001728;	// 432 bytes on 20 Mbit/s
	c.storage_mbs = 100;
	c.load_s = 5.3;
	c.pull_s = 53.4;
	c.step_s = 0.35;
	c.token_s = 7.0;
	c.checkpoint_bytes = 3000000;
	c.step_up_bytes = 350000;
	return c;
}

// a timeout of 4 s, a poll period of 1 s, a checkpoint every 16 steps, 16 steps in flight and 15 kept
const Chosen chosen{ 4, 1, 16, 16, 15 };

bool out(const std::vector<Numbers::Out> &v, const char *setting)
{
	return std::any_of(v.begin(), v.end(), [&](const Numbers::Out &o) { return o.setting == setting; });
}

}	// namespace

TEST(numbers_timeout)
{
	Conditions c = study();
	Numbers n = numbers(c, chosen);
	// an answer by two trips and a tick; a replacement's 5.349 s against 4 A = 0.292 s is 18 times, less than one more
	// ask's odds (1 / q = 500): four asks, the fourth's answer back by 8 A. At the most what the replacement takes
	CHECK(near(n.ask_again_s, 0.073) && n.asks_least == 4);
	CHECK(near(n.timeout_s.least, 0.584) && near(n.timeout_s.most, 5.349));
	// of the 4 s chosen: six asks are answered within it (the sixth 31 A after the first)
	CHECK(near(n.outage_s, 2) && near(n.pause_s, 3.952));
	CHECK(near(n.absent_odds, std::pow(1 - 0.999 * 0.999, 6), 1e-20));
	CHECK(near(n.polls_share, 2 * 320 * 0.0001728 / 4));
	CHECK(near(n.poll_s.least, 0.073) && near(n.poll_s.most, 1));
	CHECK(n.fails.empty() && n.costs.empty());
	// no loss reckoned with: quiet and absent at once, but that the coordinator's link takes longer for three asks of
	// each of 320 nodes than the 0.292 s
	c.loss = 0;
	CHECK(numbers(c, chosen).asks_least == 3 && near(numbers(c, chosen).timeout_s.least, 3 * 2 * 320 * 0.0001728));
	c.N = 22;
	CHECK(near(numbers(c, chosen).timeout_s.least, 0.292) && numbers(c, chosen).absent_odds == 0);
	// a datagram in fifty lost (1 / q = 25.3): 18 times takes one ask more, a load of 200 s (685 times) three
	c = study();
	c.loss = 0.02;
	CHECK(numbers(c, chosen).asks_least == 4);
	c.load_s = 200;
	CHECK(numbers(c, chosen).asks_least == 6 && near(numbers(c, chosen).timeout_s.least, 0.073 * 32));
	// a shard that loads in no time: a node absent costs no more than one quiet; and the most is no less than the least
	c = study();
	c.load_s = 0.1;
	CHECK(numbers(c, chosen).asks_least == 3 && near(numbers(c, chosen).timeout_s.most, numbers(c, chosen).timeout_s.least));
	// more nodes than the coordinator's link carries in half a timeout, every ask taken: the least is what its round
	// takes. 1601 nodes: four asks take 2.21 s, in which five fit; five 2.76 s, in which six fit; six 3.32 s
	c = study();
	c.N = 1601;
	n = numbers(c, chosen);
	CHECK(near(n.timeout_s.least, 6 * 2 * 1600 * 0.0001728, 1e-9) && n.fails.empty());
	// the verdict: a timeout below the least, and above the most; a poll period shorter than an answer takes, and one
	// that says an ask kept again fewer than three times
	Chosen other = chosen;
	other.timeout_s = 3;
	n = numbers(c, other);
	CHECK(out(n.fails, "failure_timeout_ms") && out(n.costs, "poll_ms") && n.fails.size() == 1);
	other.timeout_s = 6;
	CHECK(out(numbers(c, other).costs, "failure_timeout_ms") && numbers(c, other).fails.empty());
	other = chosen;
	other.poll_s = 0.05;
	CHECK(out(numbers(c, other).fails, "poll_ms"));
	// ... and one of which fewer than two are over in the timeout a node listens through (a tick of 25 ms: 1.9875 s)
	other.poll_s = 1.99;
	CHECK(out(numbers(c, other).fails, "poll_ms"));
	other.poll_s = 1.98;
	CHECK(out(numbers(c, other).costs, "poll_ms") && numbers(c, other).fails.empty());
}

TEST(numbers_steps)
{
	Conditions c = study();
	Numbers n = numbers(c, chosen);
	// the low watermark 2 + 1 + 0.024 s old: nine steps of a stage, besides the stages'
	CHECK(near(n.low_watermark_age_s, 3.024) && n.in_flight.least == 1 && n.in_flight.most == 29);
	// a KV cache of 3 MB takes 0.048 + 1.2 s, less than the low watermark is old: one step kept will do; at the most
	// the interval and the two tokens a checkpoint takes to be completed
	CHECK(n.kept.least == 1 && n.kept.most == 18);
	Chosen other = chosen;
	other.in_flight = 30;
	other.kept = 19;
	n = numbers(c, other);
	CHECK(out(n.costs, "steps_in_flight") && out(n.costs, "retention_steps") && n.fails.empty());
	// one of 20 MB takes 8.048 s: 5.024 s past the low watermark's age, 15 steps
	c.checkpoint_bytes = 20000000;
	other = chosen;
	other.kept = 14;
	CHECK(numbers(c, other).kept.least == 15 && out(numbers(c, other).costs, "retention_steps") && numbers(c, other).fails.empty());
	// with a shorter timeout and poll period the low watermark is fresher, and fewer steps fill the pipeline
	other = chosen;
	other.timeout_s = 0.584;
	other.poll_s = 0.146;
	CHECK(near(numbers(study(), other).low_watermark_age_s, 0.462) && numbers(study(), other).in_flight.most == 22);
}

TEST(numbers_checkpoints)
{
	Conditions c = study();
	Numbers n = numbers(c, chosen);
	// the steps' values take 350 kB of the 17.5 MB the link carries a token: 2%. Four copies of 3 MB: 4.8 s, 4.898 s
	// behind the steps' values; completed within the low watermark's age, the copies, their storing, a round and a
	// poll period
	CHECK(near(n.give_s, 4 * 1.2 / 0.98, 1e-9));
	CHECK(near(n.complete_s, 3.024 + n.give_s + 0.06 + 2 + 1, 1e-9));
	// 16 steps in flight of the 29: a step again takes (7 + 3.024) / 16 s. Found in 4 + 1 + 0.5 s; then the load and
	// the step the fault met through the 20 stages: 5.5 + 5.3 + 7 = 17.8 s, 29 steps of 0.6265 s. At the most the 15
	// steps of an interval and the two tokens a checkpoint takes to complete before it; the weights pulled, as said
	CHECK(near(n.recompute_step_s, 10.024 / 16) && near(n.find_s, 5.5));
	CHECK(near(n.pause_least_s, 5.5 + 5.3 + 7, 1e-9) && near(n.pause_most_s, n.pause_least_s + 17 * 10.024 / 16, 1e-9));
	CHECK(n.checkpoint_every.least == 1 && n.checkpoint_every.most == 29 && n.pull_s == 53.4);
	// the verdict: further apart than the most; closer than one is completed in, with tokens of half a second
	// (2 + 4.8 s: 14 tokens), which only costs; none at all is no interval to judge
	Chosen other = chosen;
	other.checkpoint_every = 40;
	CHECK(out(numbers(c, other).costs, "checkpoint_every"));
	c.token_s = 0.5;
	c.step_s = 0.025;
	c.step_up_bytes = 0;
	n = numbers(c, chosen);
	CHECK(n.checkpoint_every.least == 14 && n.fails.empty() && n.costs.empty());
	other.checkpoint_every = 13;
	CHECK(out(numbers(c, other).costs, "checkpoint_every") && numbers(c, other).fails.empty());
	other.checkpoint_every = 0;
	n = numbers(c, other);
	CHECK(!out(n.fails, "checkpoint_every") && !out(n.costs, "checkpoint_every") && n.pause_most_s == 0);
	// the steps' values fill the link: the copies take a hundred times as long
	c.step_up_bytes = 1e9;
	CHECK(near(numbers(c, chosen).give_s, 480, 1e-6));
	// no copies to give
	c.copies = 0;
	CHECK(numbers(c, chosen).give_s == 0);
}

TEST(numbers_parity)
{
	Conditions c = study();
	Numbers n = numbers(c, chosen);
	// a piece 0.512 ms on the link, a repair 121 ms, sixteen shards wait: sqrt(2 x 0.512 / (16 x 1e-6 x 121)) = 23.0
	CHECK(n.run == 23 || n.run == 22);
	CHECK(near(n.parity_from, 0.512 / (16 * 0.001 * 121), 1e-9));
	c.P = 1;
	CHECK(numbers(c, chosen).run == 91);
	c.loss = 0;
	CHECK(numbers(c, chosen).run == 254);
}
