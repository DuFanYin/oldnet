// Tests of the ranges the conditions leave the numbers a person chooses, what follows of the numbers chosen, and the
// verdict (planning/numbers.h): each formula on conditions whose result is counted by hand.
#include <algorithm>
#include <cmath>

#include "planning/numbers.h"
#include "tests/check.h"

using namespace planning;

namespace {

bool near(double a, double b, double within = 1e-6) { return std::fabs(a - b) <= within; }

// 20 stages of 16 shards, a node a shard and one more, the study's link (a trip of 24 ms, 20 Mbit/s
// up, a datagram in a thousand lost); a shard loads in 5.3 s (pulled first in 53.4 s),
// a step of a token takes a stage 0.35 s
Conditions study()
{
	Conditions c;
	c.N = 321;
	c.G = 20;
	c.P = 16;
	c.poll_s = 0.0001728;	// 432 bytes on 20 Mbit/s
	c.load_s = 5.3;
	c.pull_s = 53.4;
	c.step_s = 0.35;
	return c;
}

// a timeout of 4 s, a poll period of 1 s, a meeting period of 0.25 s
const Chosen chosen{ 4, 1, 0.25 };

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
	CHECK(near(n.by_asks_s, 0.584) && near(n.timeout_s.most, 5.349));
	// of the 4 s chosen: six asks are answered within it (the sixth 31 A after the first)
	CHECK(near(n.absent_odds, std::pow(1 - 0.999 * 0.999, 6), 1e-20));
	CHECK(near(n.polls_share, 2 * 320 * 0.0001728 / 4));
	CHECK(near(n.poll_s.least, 0.073) && near(n.poll_s.most, 1.9875));
	CHECK(n.fails.empty() && n.costs.empty());
	// no loss reckoned with: quiet and absent at once, but that the coordinator's link takes longer for three asks of
	// each of 320 nodes than the 0.292 s
	c.loss = 0;
	CHECK(numbers(c, chosen).asks_least == 3 && near(numbers(c, chosen).by_round_s, 3 * 2 * 320 * 0.0001728));
	c.N = 22;
	CHECK(near(numbers(c, chosen).by_round_s, 0.292) && numbers(c, chosen).absent_odds == 0);
	// a datagram in fifty lost (1 / q = 25.3): 18 times takes one ask more, a load of 200 s (685 times) three
	c = study();
	c.loss = 0.02;
	CHECK(numbers(c, chosen).asks_least == 4);
	c.load_s = 200;
	CHECK(numbers(c, chosen).asks_least == 6 && near(numbers(c, chosen).by_asks_s, 0.073 * 32));
	// a shard that loads in no time: a node absent costs no more than one quiet; and the most is no less than the least
	c = study();
	c.load_s = 0.1;
	CHECK(numbers(c, chosen).asks_least == 3 && near(numbers(c, chosen).timeout_s.most, numbers(c, chosen).timeout_s.least));
	// more nodes than the coordinator's link carries in half a timeout, every ask taken: the least is what its round
	// takes. 1601 nodes: four asks take 2.21 s, in which five fit; five 2.76 s, in which six fit; six 3.32 s
	c = study();
	c.N = 1601;
	n = numbers(c, chosen);
	CHECK(near(n.by_round_s, 6 * 2 * 1600 * 0.0001728, 1e-9) && n.fails.empty());
	// the verdict: a timeout below the least, and above the most; a poll period shorter than an answer takes
	Chosen other = chosen;
	other.timeout_s = 3;
	n = numbers(c, other);
	CHECK(out(n.fails, "failure_timeout_ms") && !out(n.costs, "poll_ms") && n.fails.size() == 1);
	other.timeout_s = 6;
	CHECK(out(numbers(c, other).costs, "failure_timeout_ms") && numbers(c, other).fails.empty());
	other = chosen;
	other.poll_s = 0.05;
	CHECK(out(numbers(c, other).fails, "poll_ms"));
	// ... and one of which fewer than two are over in the timeout a node listens through (a tick of 25 ms: 1.9875 s)
	other.poll_s = 1.99;
	CHECK(out(numbers(c, other).fails, "poll_ms"));
	other.poll_s = 1.98;
	CHECK(!out(numbers(c, other).costs, "poll_ms") && !out(numbers(c, other).fails, "poll_ms"));
}

// 321 nodes are told what one says in 5.253 + 1.753 rounds, each a meeting period and a trip, 1601 in 6.716 + 1.999. A
// node alive is taken as gone once the oldest word of it is a timeout old: the least of it is that word's age and a half
// again, or and 1.292 s, a poll period and four answers' times, for which a node may hear nothing and judge on
TEST(numbers_told)
{
	Conditions c = study();
	Numbers n = numbers(c, chosen);
	CHECK(near(n.told_s, 7.006 * 0.274, 1e-3) && near(told_s(1601, 0.25, 0.024), 8.715 * 0.274, 1e-3));
	CHECK(near(n.outage_s, 4 - n.told_s) && near(n.timeout_s.least, n.told_s + 1.292) && n.fails.empty());
	c.N = 1601;
	n = numbers(c, chosen);
	CHECK(near(n.timeout_s.least, n.told_s + 1.292) && n.fails.empty());
	// meetings half as often: 1601 nodes take a timeout of 6.85 s, by the half again
	Chosen other = chosen;
	other.meet_s = 0.5;
	n = numbers(c, other);
	CHECK(n.fails.size() == 1 && out(n.fails, "failure_timeout_ms") && near(failure_timeout_ms(c, 4000, 1000, 500), std::ceil(1.5e3 * n.told_s)));
	// polls half as often: 4.68 s, by the silence
	CHECK(near(failure_timeout_ms(c, 4000, 2000, 250), std::ceil(1e3 * (told_s(1601, 0.25, 0.024) + 2.292))));
	CHECK(failure_timeout_ms(c, 4000, 1000, 250) == 4000 && told_s(1, 0.25, 0) == told_s(3, 0.25, 0));
}

// the pause a shard lost makes: its last word 0.104 s old as it goes (two trips, a gap of 23 words a second, half a unit
// of 25 ms), found 4 s after that and 0.125; then the load, and the step the fault met through the 20 stages;
// the weights pulled, as said
TEST(numbers_pause)
{
	const Numbers n = numbers(study(), chosen);
	CHECK(near(n.last_word_s, 0.048 + 1 / 23.0 + 0.0125) && near(n.find_s, 4.125 - n.last_word_s));
	CHECK(near(n.pause_least_s, n.find_s + 5.3 + 7, 1e-9) && n.pull_s == 53.4);
}

TEST(numbers_parity)
{
	Conditions c = study();
	Numbers n = numbers(c, chosen);
	// the protocol's run (Timing::run), whatever the shards a stage: a piece 0.512 ms on the link, a repair 121 ms,
	// sqrt(2 x 0.512 / (1e-6 x 121)) = 92.0
	CHECK(n.run == 91 || n.run == 92);
	CHECK(near(n.parity_from, 0.512 / (0.001 * 121), 1e-9));
	c.P = 1;
	CHECK(numbers(c, chosen).run == n.run);
	c.loss = 0;
	CHECK(numbers(c, chosen).run == 254);
}
