// Tests of what the asking side keeps of what a run wants (protocol/exchange/asking.h, Asker::say_wants): value by
// value, the same as laid out anew (wants.h).
#include <cstdint>
#include <format>
#include <vector>

#include "protocol/exchange/asking.h"
#include "protocol/serving/jobs.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

// An all-reduce asked for is kept value by value: whatever comes to be held or is let go of, one after another in any order,
// what is wanted of it is what it would be laid out anew; the head's, which gathers parts of other stages, and one in
// slices as well. The sum as long as it is lacked, lazily, and each part it lacks
TEST(asking_keeps_an_all_reduce_as_it_would_be_laid_out)
{
	uint32_t draw = 12345;
	const auto one_of = [&](uint32_t n) { return (draw = draw * 1103515245u + 12345u) / 65536u % n; };
	int over = 0, sums = 0;	// how often an all-reduce was over; and its sum wanted
	for (const bool slices : { false, true }) {
		const Layout l = block_layout(2, 4, 16, 1);	// two stages of four shards, two nodes each; node 1 on shard 1
		OneLane w(1, OneLane::terms_on(l), l);
		w.begins();
		Jobs jobs(w.lane, w.cmp, w.store);
		Values &values = w.lane.run->values;
		const RequestId r = w.r;
		const auto round = [&](uint8_t j, bool head) {
			Need n;
			n.of = Need::Of::round;
			n.step = 3;
			n.round = Round{ 0, j, sum_name(r, 0, j, 3), {}, {} };
			n.round.sliced = slices && !head;
			for (int32_t p = 0; p < 4; p++)
				n.round.parts.push_back(part_name(r, p, j, 3));
			if (head)
				n.round.gathered = { part_name(r, 5, j, 3), part_name(r, 6, j, 3) };
			return n;
		};
		std::vector<Need> need = { round(0, false), round(1, false), round(head_round, true) };
		Fetch in;
		Wanted kept;
		for (int k = 0; k < 6000; k++) {
			const bool anew = k == 0 || one_of(40) == 0;
			const Round &a = need[one_of(3)].round;
			std::vector<Name> of{ a.sum, a.parts[one_of(4)], part_name(r, 1, a.round, 3) };
			if (!a.gathered.empty())
				of.push_back(a.gathered[one_of(2)]);
			const Name n = of[one_of((uint32_t)of.size())];
			// a value comes to be held, or goes
			const Name m = slices && a.round != head_round && one_of(3) ? slice_name(n, (int)one_of(4)) : n;
			if (w.lane.held(m))
				values.drop([&](const Name &x, const Values::Held &) { return x == m; });
			else
				values.put(m, { 'v' }, Values::Kept::step);
			for (Need &g : need)
				g.holds_up = anew && one_of(2) ? HoldsUp::stopped : g.holds_up;
			std::vector<Need> laid = need;
			Asker::say_wants(w.lane, jobs, -1, anew ? &laid : nullptr, in, kept, { m }, {});
			if (in.wants() != wants(w.lane, jobs, -1, need)) {
				CHECK(false, std::format("after {} changes, in slices {}", k, slices));
				return;
			}
			for (const Wanted::Routed &g : kept.needs)
				over += g.reduce->over;
			// (its own part of the head's made, those it gathers are of no use to it; none of what it holds is)
			for (const Want &x : in.wants())
				sums += x.lazy;
			for (const Want &x : in.wants())
				CHECK(!w.lane.holds(x.name) && !(w.lane.holds(part_name(r, 1, head_round, 3)) && (x.name.at == 5 || x.name.at == 6) && x.name.kind == Kind::part));
		}
	}
	CHECK(over > 1000 && sums > 1000);
}
