// Tests of the roles of a value's name (protocol/value_roles.h).
#include "tests/protocol/harness.h"

using namespace protocol;

// The roles of a value's name (value_roles.h), by the rules, on 3 stages of 2 shards: stage 0 is shards 0 and 1, stage 1
// shards 2 and 3, the last stage shards 4 and 5; shard 4 is stage 0's partner, shard 5 stage 1's. Seen from shard 2
// (stage 1, rank 0), and from the last stage's shards.
TEST(roles)
{
	const Layout layout = ring_layout(3, 2, 12, 2);
	const uint8_t H = head_allreduce;
	auto A = [](uint8_t j, int q, int i, uint8_t s = 0) { return ValueName{ v_partial, j, q, i, s }; };
	auto Sum = [](uint8_t j, int g, int i, uint8_t s = 0) { return ValueName{ v_sum, j, g, i, s }; };
	auto Hid = [](int g, int i) { return ValueName{ v_hidden, 0, g, i }; };
	const ValueName Y{ v_token, 0, 0, 5 }, Req{ v_request, 0, 0, 0 }, X{ v_checkpoint, 0, 2, 5 };
	const ValueRoles r(layout, 2), r0(layout, 0), r4(layout, 4);
	// who makes it: a partial sum its shard; a slice of the sum the shard of its rank (a sum whole nobody: it is put
	// together of the partial sums, or of the slices); what a stage hands on that stage; a token the last stage
	CHECK(r.makes(2, A(0, 2, 5)) && !r.makes(3, A(0, 2, 5)) && r.makes(3, Sum(0, 1, 5, 2)) && !r.makes(2, Sum(0, 1, 5, 2)));
	CHECK(!r.makes(2, Sum(0, 1, 5)) && r.makes(2, Hid(1, 5)) && r.makes(3, Hid(1, 5)) && !r.makes(4, Hid(1, 5)));
	CHECK(r.makes(4, Y) && r.makes(5, Y) && !r.makes(0, Y) && !r.makes(-1, A(0, 2, 5)) && !r.makes(2, Req));
	// the stage whose step done shows it made: of the head's partial sums, the last stage (it sums them)
	CHECK(r.made_stage(A(0, 2, 5)) == 1 && r.made_stage(A(H, 0, 5)) == 2 && r.made_stage(Sum(0, 1, 5, 1)) == 1);
	CHECK(r.made_stage(Hid(0, 5)) == 0 && r.made_stage(Y) == 2 && r.made_stage(Req) == -1);
	// who pushes it here: a partial sum's shard, a slice of the sum's rank's shard; the stage before's input, its
	// shard of this rank; the head's input, this stage's partner; nobody a token or a sum whole
	CHECK(r.sender(A(0, 3, 5)) == 3 && r.sender(Sum(0, 1, 5, 2)) == 3 && r.sender(Sum(0, 1, 5)) == -1);
	CHECK(r.sender(Hid(0, 5)) == 0 && r.sender(Hid(2, 5)) == 5 && r.sender(Y) == -1);
	// the shards an all-reduce adds, in order: its stage's; the head's, the last stage's
	CHECK(r.adders(1, 0) == (std::vector<int32_t>{ 2, 3 }) && r.adders(1, H) == (std::vector<int32_t>{ 4, 5 }) &&
	      r.adders(0, H) == (std::vector<int32_t>{ 4, 5 }));
	// one all-reduce's values go as one, its sum whole; the sum of a partial sum, of its slice; what a sum stands for
	CHECK(r.group(A(0, 3, 5, 1)) == Sum(0, 1, 5) && r.group(A(H, 0, 5)) == Sum(H, 2, 5) && r.group(Hid(0, 5)) == Hid(0, 5) &&
	      r.group(Sum(0, 1, 5, 1)) == Sum(0, 1, 5, 1));
	CHECK(*r.sum_for(A(0, 3, 5, 1)) == Sum(0, 1, 5, 1) && *r.sum_for(A(H, 1, 5)) == Sum(H, 2, 5) && !r.sum_for(Hid(0, 5)) &&
	      !r.sum_for(Sum(0, 1, 5)));
	CHECK(r.stands_for(Sum(0, 1, 5, 2)) == (std::vector<ValueName>{ A(0, 2, 5, 2), A(0, 3, 5, 2) }) &&
	      r.stands_for(Sum(H, 2, 5)) == (std::vector<ValueName>{ A(H, 4, 5), A(H, 5, 5) }) && r.stands_for(A(0, 2, 5)).empty());
	// what the partner gathers before its partial sum of the head: the bests of the shards it is the partner of
	CHECK(r4.gathers(5) == (std::vector<ValueName>{ A(H, 0, 5), A(H, 1, 5) }) && r.gathers(5).empty());
	// what shows a value made: its makers make the slice of the sum after a slice of their partial sum; a pull of a
	// node's partial sum of the head, by its partner, shows the head's input made
	CHECK(*r.made_after(A(0, 3, 5, 1)) == Sum(0, 1, 5, 2) && !r.made_after(A(0, 3, 5)) && !r.made_after(Hid(0, 5)));
	CHECK(*r.made_by_node_pulling(A(H, 2, 5)) == Hid(2, 5) && !r.made_by_node_pulling(A(H, 3, 5)) && !r4.made_by_node_pulling(A(H, 4, 5)));
	// a stage's input: of stage 1 what stage 0 hands on, of stage 0 the token of the step before; the head's input is
	// waited for only once its takers are asked for their partial sums of the head
	CHECK(r.input_of_step(Hid(0, 5)) == 5 && r.input_of_step(Hid(1, 5)) == -1 && r.input_of_step(Y) == -1 && r0.input_of_step(Y) == 6);
	CHECK(r.waited_when_asked(Hid(2, 5)) && !r.waited_when_asked(Hid(1, 5)));
	// what it is of: a stage's step, a KV cache's size, in pieces
	CHECK(ValueRoles::of_stage_step(Sum(0, 1, 5, 1)) && ValueRoles::of_stage_step(Hid(0, 5)) && !ValueRoles::of_stage_step(Y));
	CHECK(ValueRoles::in_pieces(X) && ValueRoles::in_pieces(A(0, 2, 5)) && !ValueRoles::in_pieces(Y) && !ValueRoles::in_pieces(Req));
	// whom to pull it from: first this shard and the shard that pushes it here, wide this stage and the stage that
	// makes it (of the head's partial sum, its shard); a token and the request of the coordinators too
	auto from = [](const ValueRoles::Sources &x) { return std::make_tuple(x.shards, x.stages, x.coordinators); };
	using Src = std::tuple<std::vector<int32_t>, std::vector<int32_t>, bool>;
	CHECK(from(r.sources(A(0, 3, 5), false)) == Src({ 2, 3 }, {}, false) && from(r.sources(A(0, 3, 5), true)) == Src({}, { 1 }, false));
	CHECK(from(r4.sources(A(H, 0, 5), true)) == Src({ 0 }, { 2 }, false) && from(r.sources(Hid(0, 5), true)) == Src({}, { 1, 0 }, false));
	CHECK(from(r.sources(Y, false)) == Src({ 2, 4 }, {}, true) && from(r.sources(Req, true)) == Src({}, { 1 }, true));
	// the making order: by step; a partial sum before the slice of the sum its shard makes, before the next
	// all-reduce; what the stage hands on after its all-reduces, a stage's partial sum of the head after that; at the
	// last stage, the head's input before its partial sum of the head. Not pushed when made: a token, a sum whole, a
	// checkpoint
	CHECK(r.order(A(0, 2, 5)) < r.order(Sum(0, 1, 5, 1)) && r.order(Sum(0, 1, 5, 1)) < r.order(A(1, 2, 5)) &&
	      r.order(A(1, 2, 5)) < r.order(Hid(1, 5)) && r.order(Hid(1, 5)) < r.order(A(H, 2, 5)) &&
	      r.order(A(H, 2, 5)) < r.order(A(0, 2, 6)));
	CHECK(r4.order(A(3, 4, 5)) < r4.order(Hid(2, 5)) && r4.order(Hid(2, 5)) < r4.order(A(H, 4, 5)));
	CHECK(r.order(Y) == -1 && r.order(Sum(0, 1, 5)) == -1 && r.order(X) == -1);
	// at a lost value: a step's values a KV cache makes; not the head's input on another stage than the last, nor the head's
	// partial sums, nor a token
	CHECK(r.may_be_lost(A(0, 3, 5)) && r.may_be_lost(Sum(0, 1, 5, 1)) && r.may_be_lost(Hid(1, 5)) && r4.may_be_lost(Hid(2, 5)));
	CHECK(!r.may_be_lost(Hid(2, 5)) && !r.may_be_lost(A(H, 0, 5)) && !r4.may_be_lost(A(H, 4, 5)) && !r.may_be_lost(Y));
	// of the KV cache: all but, on a stage before the last, the head's input and the node's own partial sum of the head
	CHECK(!r.goes_with_kv_cache(Hid(2, 5)) && !r.goes_with_kv_cache(A(H, 2, 5)) && r.goes_with_kv_cache(A(H, 3, 5)) && r.goes_with_kv_cache(A(0, 2, 5)));
	CHECK(r4.goes_with_kv_cache(Hid(2, 5)) && r4.goes_with_kv_cache(A(H, 4, 5)) && !r.head_input(Hid(1, 5)) && !r4.head_input(Hid(2, 5)));
	// taken here: the stage before's output, the head's input; the other shards' partial sums of this stage, of this
	// rank's slice; this stage's sums; the tokens. At the last stage, the head's of the shards it is the partner of
	CHECK(r.taken_here(Hid(0, 5)) && !r.taken_here(Hid(1, 5)) && r.taken_here(Hid(2, 5)) && r.taken_here(Y));
	CHECK(r.taken_here(A(0, 3, 5)) && !r.taken_here(A(0, 2, 5)) && !r.taken_here(A(0, 0, 5)) && r.taken_here(A(0, 3, 5, 1)) &&
	      !r.taken_here(A(0, 3, 5, 2)) && !r.taken_here(A(H, 0, 5)));
	CHECK(r.taken_here(Sum(0, 1, 5, 2)) && !r.taken_here(Sum(0, 0, 5)) && !r.taken_here(X) && !r.taken_here(Req));
	CHECK(r4.taken_here(A(H, 0, 5)) && !r4.taken_here(A(H, 2, 5)) && r4.taken_here(A(H, 5, 5)) && r4.taken_here(Hid(1, 5)));
}

// The handoff's values (handoff_allreduce), on the same layout: a stage before the last hands on what every node of it
// makes and its last all-reduce's partial sums, which the next stage adds; the sum is named by the stage that makes the
// partial sums. Seen from shard 2 (stage 1, rank 0: it takes stage 0's handoff and hands off its own), shard 0 (stage
// 0), and shard 4 (the last stage)
TEST(handoff_roles)
{
	const Layout layout = ring_layout(3, 2, 12, 2);
	const uint8_t J = handoff_allreduce, H = head_allreduce;
	auto A = [](uint8_t j, int q, int i, uint8_t s = 0) { return ValueName{ v_partial, j, q, i, s }; };
	auto Sum = [](uint8_t j, int g, int i, uint8_t s = 0) { return ValueName{ v_sum, j, g, i, s }; };
	auto Hid = [](int g, int i) { return ValueName{ v_hidden, 0, g, i }; };
	const ValueRoles r(layout, 2), r0(layout, 0), r4(layout, 4);
	// every stage but the last hands off, and every stage but the first takes the handoff
	CHECK(r.hands_off(0) && r.hands_off(1) && !r.hands_off(2) && r.hands_in() && !r0.hands_in() && r4.hands_in());
	CHECK(!ValueRoles(ring_layout(3, 1, 6, 2), 1).hands_in());	// one shard a stage: no all-reduce to hand off
	// its stages: the sum's (the stage making the partial sums) and the one that adds them; of a stage's own all-reduce
	// the same stage. What this node's stage adds: the handoff of the stage before, its own
	CHECK(r.sum_stage(A(J, 0, 5)) == 0 && r.adding_stage(A(J, 0, 5)) == 1 && r.adding_stage(Sum(J, 0, 5, 1)) == 1 &&
	      r.adding_stage(A(0, 0, 5)) == 0 && ValueRoles::adding_stage_of(0, J) == 1 && ValueRoles::adding_stage_of(0, 0) == 0);
	CHECK(r.sum_at(J) == 0 && r.sum_at(0) == 1 && r4.sum_at(J) == 1);
	// who makes it: a partial sum its shard; a slice of the sum the next stage's shard of its rank; shown made by the
	// step done of the stage that adds it, of the partial sums by their own stage's
	CHECK(r.makes(0, A(J, 0, 5)) && !r.makes(2, A(J, 0, 5)) && r.makes(3, Sum(J, 0, 5, 2)) && !r.makes(1, Sum(J, 0, 5, 2)));
	CHECK(r.made_stage(A(J, 0, 5)) == 0 && r.made_stage(Sum(J, 0, 5, 1)) == 1);
	// who pushes it: a partial sum its shard, a slice of the sum the next stage's shard of its rank; whom to pull it from:
	// wide, this stage and the shard that makes it
	CHECK(r.sender(A(J, 1, 5)) == 1 && r.sender(Sum(J, 0, 5, 2)) == 3);
	auto from = [](const ValueRoles::Sources &x) { return std::make_tuple(x.shards, x.stages, x.coordinators); };
	using Src = std::tuple<std::vector<int32_t>, std::vector<int32_t>, bool>;
	CHECK(from(r.sources(A(J, 1, 5), false)) == Src({ 2, 1 }, {}, false) && from(r.sources(A(J, 1, 5), true)) == Src({ 1 }, { 1 }, false));
	// one all-reduce's values go as one: the sum of the stage making the partial sums, which stands for every shard's
	CHECK(r.group(A(J, 1, 5, 1)) == Sum(J, 0, 5) && *r.sum_for(A(J, 1, 5, 1)) == Sum(J, 0, 5, 1) &&
	      r.stands_for(Sum(J, 0, 5, 2)) == (std::vector<ValueName>{ A(J, 0, 5, 2), A(J, 1, 5, 2) }));
	// its makers make no slice of the sum: nothing is made after a slice of a partial sum
	CHECK(!r.made_after(A(J, 0, 5, 1)));
	// a step's input, pushed by the stage before: what it hands on, and the handoff's partial sums
	CHECK(ValueRoles::step_input(A(J, 0, 5)) && ValueRoles::step_input(Hid(0, 5)) && !ValueRoles::step_input(A(0, 3, 5)) &&
	      !ValueRoles::step_input(Sum(J, 0, 5, 1)));
	// how far a node is in a step: the handoff it takes first, then its own all-reduces, the head's last
	CHECK(ValueRoles::allreduce_position(J) == 0 && ValueRoles::allreduce_position(0) == 1 && ValueRoles::allreduce_position(H) == 256);
	CHECK(r.of_step_here(A(J, 0, 5)) && !r0.of_step_here(A(J, 0, 5)) && r0.of_step_here(A(0, 1, 5)));
	// the making order: on stage 0, its own all-reduce, what it hands on, its partial sum of the handoff, its partial
	// sum of the head; on stage 1, the slice of the handoff's sum it adds before its own first all-reduce
	CHECK(r0.order(A(0, 0, 5)) < r0.order(Hid(0, 5)) && r0.order(Hid(0, 5)) < r0.order(A(J, 0, 5)) &&
	      r0.order(A(J, 0, 5)) < r0.order(A(H, 0, 5)) && r0.order(A(H, 0, 5)) < r0.order(A(0, 0, 6)));
	CHECK(r.order(Sum(J, 0, 5, 1)) < r.order(A(0, 2, 5)) && r.order(Sum(J, 0, 5)) == -1);
	// taken here: the stage before's partial sums of its handoff, whole or the slice of this node's rank, and the
	// slices of their sum; not by the stage that makes them, nor the next stage's handoff
	CHECK(r.taken_here(A(J, 0, 5)) && r.taken_here(A(J, 1, 5, 1)) && !r.taken_here(A(J, 1, 5, 2)) && r.taken_here(Sum(J, 0, 5, 2)));
	CHECK(!r0.taken_here(A(J, 1, 5)) && !r0.taken_here(Sum(J, 0, 5, 1)) && !r.taken_here(A(J, 3, 5)) && r4.taken_here(A(J, 3, 5)));
	// lost with a KV cache, and kept with it: its own partial sum of the handoff too
	CHECK(r.may_be_lost(A(J, 0, 5)) && r0.goes_with_kv_cache(A(J, 0, 5)));
}
