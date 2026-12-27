// Tests of what a lane's run lacks, by name (protocol/serving/needs.h).
#include <algorithm>

#include "protocol/serving/needs.h"
#include "tests/check.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;
using Of = Need::Of;

namespace {

std::vector<Of> kinds(const std::vector<Need> &needs)
{
	std::vector<Of> out;
	for (const Need &n : needs)
		out.push_back(n.of);
	return out;
}

}	// namespace

// Before the request itself is here it is all the run lacks. With it, what its jobs are made of comes first; a run on
// no shard, or whose shard's weights are not loaded, or with no KV cache yet, lacks nothing for a step
TEST(needs_before_a_step)
{
	OneLane w(1);
	w.begins();
	CHECK(kinds(needs(w.lane)) == std::vector<Of>{ Of::request });
	w.has_request();
	CHECK(kinds(needs(w.lane)) == std::vector<Of>{ Of::jobs });	// (weights not loaded)
	w.res.loaded = 1;
	CHECK(kinds(needs(w.lane)) == std::vector<Of>{ Of::jobs });	// (no KV cache)
	w.res.shard = -1;
	CHECK(kinds(needs(w.lane)) == std::vector<Of>{ Of::jobs });
}

// With its KV cache and no step computed, it lacks what each of its next steps begins with, the first holding it up
// from when its computation stopped, the ones after not yet; with nothing said of its stage's log, nothing of the log
TEST(needs_of_the_next_steps)
{
	OneLane w(1);	// on the last stage: a step begins with what stage 0 hands on
	w.begins();
	w.has_request();
	w.res.loaded = 1;
	std::optional<Name> rows;
	CHECK(w.lane.next(rows) && w.lane.run->kv.cache == EMPTY && !summed(w.lane));
	const std::vector<Need> lacks = needs(w.lane);
	CHECK(lacks.front().of == Of::jobs);
	std::vector<Name> begins;
	for (const Need &n : lacks)
		if (n.of == Of::value)
			begins.push_back(n.name);
	std::vector<Name> inputs;
	for (int32_t i = 0; i < steps_asked_ahead && i < w.lane.head()->steps.L(); i++) {
		CHECK(w.lane.recipe(i).input.has_value());
		inputs.push_back(*w.lane.recipe(i).input);
	}
	CHECK(inputs.size() >= 2 && begins == inputs);
	for (const Need &n : lacks)
		if (n.of == Of::value)
			CHECK(n.holds_up == (n.name == inputs.front() ? HoldsUp::stopped : HoldsUp::not_yet));
	CHECK(std::none_of(lacks.begin(), lacks.end(), [](const Need &n) { return n.of == Of::log; }));
}

// What the needs follow from is one value: the same while nothing they are read of is other, and other once the
// request comes, its shard's weights are loaded, or its KV cache is another
TEST(needs_follow_from_what_they_are_laid_out_by)
{
	OneLane w(1);
	w.begins();
	const NeedsBy before = needs_by(w.lane);
	CHECK(before == needs_by(w.lane) && !before.request && before.shard == 1 && before.cache == NONE && before.step == NONE);
	w.has_request();
	const NeedsBy with = needs_by(w.lane);
	CHECK(!(with == before) && with.request);
	w.res.loaded = 1;
	const NeedsBy loaded = needs_by(w.lane);
	CHECK(!(loaded == with) && loaded.loaded == 1);
	std::optional<Name> rows;
	CHECK(w.lane.next(rows));
	CHECK(!(needs_by(w.lane) == loaded) && needs_by(w.lane).cache == EMPTY && needs_by(w.lane) == needs_by(w.lane));
}

// An all-reduce a run takes part in, by what the lane holds: every other shard's part and the sum, each held or not;
// the whole sum held, it is over. In slices: its rank's slice of each part and of the sum, and the sum's other slices.
// The head's: the parts its shard gathers first, lacked no more once it holds its own part. And kept up value by
// value: where a value came to be held, that place alone is other; the sum, all of it
TEST(needs_an_all_reduce_by_what_the_lane_holds)
{
	const Layout l = block_layout(2, 4, 16, 1);	// two stages of four shards; node 1 on shard 1, of rank 1
	OneLane w(1, OneLane::terms_on(l), l);
	w.begins();
	const RequestId r = w.r;
	const auto holds = [&](const Name &n) { w.lane.run->values.put(n, { 'v' }, Values::Kept::step); };
	Round a{ 0, 0, sum_name(r, 0, 0, 3), {}, {} };
	for (int32_t p = 0; p < 4; p++)
		a.parts.push_back(part_name(r, p, 0, 3));
	Reduce whole = reduce(w.lane, a);
	CHECK(!whole.over && whole.sum.name == a.sum && !whole.sum.held && whole.parts.size() == 3 && whole.slices.empty() && whole.size() == 4 && whole.gathers == 0);
	CHECK(whole.parts[0].name == a.parts[0] && whole.parts[1].name == a.parts[2] && whole.lacks_part(1));	// (not its own)
	std::vector<size_t> places;
	holds(a.parts[2]);
	CHECK(!held_other(w.lane, a, whole, a.parts[2], places) && places == std::vector<size_t>{ 1 } && !whole.lacks_part(1) && whole == reduce(w.lane, a));
	holds(a.sum);
	CHECK(held_other(w.lane, a, whole, a.sum, places) && whole.over && reduce(w.lane, a).over);
	// in slices
	Round s = a;
	s.round = 1;
	s.sum = sum_name(r, 0, 1, 3);
	for (int32_t p = 0; p < 4; p++)
		s.parts[(size_t)p] = part_name(r, p, 1, 3);
	s.sliced = true;
	Reduce sliced = reduce(w.lane, s);
	CHECK(sliced.sum.name == slice_name(s.sum, 1) && sliced.parts.size() == 3 && sliced.parts[0].name == slice_name(s.parts[0], 1) && sliced.slices.size() == 3 &&
	      sliced.slices[0].name == slice_name(s.sum, 0) && sliced.size() == 7);
	places.clear();
	holds(slice_name(s.sum, 2));
	CHECK(!held_other(w.lane, s, sliced, slice_name(s.sum, 2), places) && places == std::vector<size_t>{ 3 + 1 + 1 } && sliced.slices[1].held);
	// the head's: it gathers the parts of shards 5 and 6
	Round head{ 1, head_round, sum_name(r, 1, head_round, 3), {}, { part_name(r, 5, head_round, 3), part_name(r, 6, head_round, 3) } };
	for (int32_t p = 4; p < 8; p++)
		head.parts.push_back(part_name(r, p, head_round, 3));
	Reduce gathers = reduce(w.lane, head);
	CHECK(gathers.gathers == 2 && !gathers.gathered && gathers.parts.size() == 2 + 4 && gathers.lacks_part(0) && gathers.lacks_part(2));
	places.clear();
	holds(part_name(r, 1, head_round, 3));	// its own part: those it gathers are of no use to it
	CHECK(!held_other(w.lane, head, gathers, part_name(r, 1, head_round, 3), places) && places == (std::vector<size_t>{ 0, 1 }) && gathers.gathered &&
	      !gathers.lacks_part(0) && !gathers.lacks_part(1) && gathers.lacks_part(2));
}
