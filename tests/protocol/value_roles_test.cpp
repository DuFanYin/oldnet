// Tests of the roles of a value's name (protocol/value_roles.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// The roles of a value's name (value_roles.h), by the rules, on 3 stages of 2 shards: stage 0 is shards 0 and 1, stage 1
// shards 2 and 3, the last stage shards 4 and 5; shard 4 is stage 0's partner, shard 5 stage 1's. Seen from shard 2
// (stage 1, rank 0), and from the last stage's shards.
void test_roles()
{
	const Layout lay = ring_layout(3, 2, 12, 2, 0);
	const uint8_t H = HEAD_ALLREDUCE;
	auto A = [](uint8_t j, int q, int i, uint8_t s = 0) { return ValueName{ V_PARTIAL, j, q, i, s }; };
	auto Sum = [](uint8_t j, int g, int i, uint8_t s = 0) { return ValueName{ V_SUM, j, g, i, s }; };
	auto Hid = [](int g, int i) { return ValueName{ V_HIDDEN, 0, g, i }; };
	const ValueName Y{ V_TOKEN, 0, 0, 5 }, Req{ V_REQ, 0, 0, 0 }, X{ V_CHECKPOINT, 0, 2, 5 };
	const ValueRoles r(lay, 2), r0(lay, 0), r4(lay, 4), r5(lay, 5);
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
	// the other form a partial sum is waited for in: whole, or this node's rank's slice
	CHECK(r.other_form(A(0, 3, 5)) == A(0, 3, 5, 1) && r.other_form(A(0, 3, 5, 1)) == A(0, 3, 5) && r.other_form(Hid(0, 5)) == Hid(0, 5));
	// what the partner gathers before its partial sum of the head: the bests of the shards it is the partner of
	CHECK(r4.gathers(5) == (std::vector<ValueName>{ A(H, 0, 5), A(H, 1, 5) }) && r.gathers(5).empty());
	// what shows a value made: its makers make the slice of the sum after a slice of their partial sum; a pull of a
	// node's partial sum of the head, by its partner, shows the head's input made
	CHECK(*r.made_after(A(0, 3, 5, 1)) == Sum(0, 1, 5, 2) && !r.made_after(A(0, 3, 5)) && !r.made_after(Hid(0, 5)));
	CHECK(*r.made_by_puller(A(H, 2, 5)) == Hid(2, 5) && !r.made_by_puller(A(H, 3, 5)) && !r4.made_by_puller(A(H, 4, 5)));
	// a stage's input: of stage 1 what stage 0 hands on, of stage 0 the token of the step before; the head's input is
	// waited for only once its takers are asked for their partial sums of the head
	CHECK(r.input_of_step(Hid(0, 5)) == 5 && r.input_of_step(Hid(1, 5)) == -1 && r.input_of_step(Y) == -1 && r0.input_of_step(Y) == 6);
	CHECK(r.waited_when_asked(Hid(2, 5)) && !r.waited_when_asked(Hid(1, 5)));
	// what it is of: a stage's step, a whole state's size, in pieces
	CHECK(ValueRoles::of_stage_step(Sum(0, 1, 5, 1)) && ValueRoles::of_stage_step(Hid(0, 5)) && !ValueRoles::of_stage_step(Y));
	CHECK(ValueRoles::in_pieces(X) && ValueRoles::in_pieces(A(0, 2, 5)) && !ValueRoles::in_pieces(Y) && !ValueRoles::in_pieces(Req));
	// whom to pull it from: first this shard and the shard that pushes it here, wide this stage and the stage that
	// makes it (of the head's partial sum, its shard); a token and the request of the clients too
	auto from = [](const ValueRoles::Sources &x) { return std::make_tuple(x.shards, x.stages, x.clients); };
	using Src = std::tuple<std::vector<int32_t>, std::vector<int32_t>, bool>;
	CHECK(from(r.sources(A(0, 3, 5), false)) == Src({ 2, 3 }, {}, false) && from(r.sources(A(0, 3, 5), true)) == Src({}, { 1 }, false));
	CHECK(from(r4.sources(A(H, 0, 5), true)) == Src({ 0 }, { 2 }, false) && from(r.sources(Hid(0, 5), true)) == Src({}, { 1, 0 }, false));
	CHECK(from(r.sources(Y, false)) == Src({ 2, 4 }, {}, true) && from(r.sources(Req, true)) == Src({}, { 1 }, true));
	// one domain: every value pushed by the same nodes to every taker
	CHECK(!r.pushed_per_domain(A(0, 2, 5)) && !r.pushed_per_domain(Sum(0, 1, 5)));
	// the making order: by step; a partial sum before the slice of the sum its shard makes, before the next
	// all-reduce; what the stage hands on after its all-reduces, a stage's partial sum of the head after that; at the
	// last stage, the head's input before its partial sum of the head. Not pushed when made: a token, a sum whole, a
	// checkpoint
	CHECK(r.order(A(0, 2, 5)) < r.order(Sum(0, 1, 5, 1)) && r.order(Sum(0, 1, 5, 1)) < r.order(A(1, 2, 5)) &&
	      r.order(A(1, 2, 5)) < r.order(Hid(1, 5)) && r.order(Hid(1, 5)) < r.order(A(H, 2, 5)) &&
	      r.order(A(H, 2, 5)) < r.order(A(0, 2, 6)));
	CHECK(r4.order(A(3, 4, 5)) < r4.order(Hid(2, 5)) && r4.order(Hid(2, 5)) < r4.order(A(H, 4, 5)));
	CHECK(r.order(Y) == -1 && r.order(Sum(0, 1, 5)) == -1 && r.order(X) == -1);
	// at a dead end: a step's values a state makes; not the head's input on another stage than the last, nor the head's
	// partial sums, nor a token
	CHECK(r.may_dead_end(A(0, 3, 5)) && r.may_dead_end(Sum(0, 1, 5, 1)) && r.may_dead_end(Hid(1, 5)) && r4.may_dead_end(Hid(2, 5)));
	CHECK(!r.may_dead_end(Hid(2, 5)) && !r.may_dead_end(A(H, 0, 5)) && !r4.may_dead_end(A(H, 4, 5)) && !r.may_dead_end(Y));
	// of the state: all but, on a stage before the last, the head's input and the node's own partial sum of the head
	CHECK(!r.of_state(Hid(2, 5)) && !r.of_state(A(H, 2, 5)) && r.of_state(A(H, 3, 5)) && r.of_state(A(0, 2, 5)));
	CHECK(r4.of_state(Hid(2, 5)) && r4.of_state(A(H, 4, 5)) && !r.head_input(Hid(1, 5)) && !r4.head_input(Hid(2, 5)));
	// taken here: the stage before's output, the head's input; the other shards' partial sums of this stage, of this
	// rank's slice; this stage's sums; the tokens. At the last stage, the head's of the shards it is the partner of
	CHECK(r.taken_here(Hid(0, 5)) && !r.taken_here(Hid(1, 5)) && r.taken_here(Hid(2, 5)) && r.taken_here(Y));
	CHECK(r.taken_here(A(0, 3, 5)) && !r.taken_here(A(0, 2, 5)) && !r.taken_here(A(0, 0, 5)) && r.taken_here(A(0, 3, 5, 1)) &&
	      !r.taken_here(A(0, 3, 5, 2)) && !r.taken_here(A(H, 0, 5)));
	CHECK(r.taken_here(Sum(0, 1, 5, 2)) && !r.taken_here(Sum(0, 0, 5)) && !r.taken_here(X) && !r.taken_here(Req));
	CHECK(r4.taken_here(A(H, 0, 5)) && !r4.taken_here(A(H, 2, 5)) && r4.taken_here(A(H, 5, 5)) && r4.taken_here(Hid(1, 5)));
	// pushed: a partial sum and a slice of the sum to the stage; the head's partial sum to the partner; what the stage
	// hands on to the next stage's shard of this rank; the head's input to the stages this shard is the partner of
	auto to = [](const ValueRoles::Route &x) { return std::make_pair(x.to_shard, x.to); };
	using R = std::pair<bool, std::vector<int32_t>>;
	CHECK(to(r.route(A(0, 2, 5))) == R(false, { 1 }) && to(r.route(Sum(0, 1, 5, 1))) == R(false, { 1 }));
	CHECK(to(r.route(A(H, 2, 5))) == R(true, { 5 }) && to(r.route(Hid(1, 5))) == R(true, { 4 }));
	CHECK(to(r4.route(Hid(2, 5))) == R(false, { 0 }) && to(r5.route(Hid(2, 5))) == R(false, { 1 }));
}
