// The protocol's tests (main.cpp): the layout, the roles of a value's name, a request's steps, the settings by
// name, the messages packed.
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

void test_layout()
{
	const Layout lay = ring_layout(3, 4, 29, 2, 8);	// 12 shards, 29 nodes, in domains of 8
	CHECK(lay.S == 12 && lay.N == 29 && lay.G == 3 && lay.P == 4);
	CHECK(lay.home(0) == 0 && lay.home(13) == 1 && lay.home(28) == 4);
	// a client endpoint (N + n) is in its device's domain; a requester (2N on) in none
	CHECK(lay.domain_of(7) == 0 && lay.domain_of(8) == 1 && lay.domain_of(28) == 3 && lay.domain_of(29) == 0 && lay.domain_of(57) == 3 &&
	      lay.domain_of(58) == -1);
	CHECK(lay.several_domains() && lay.same_domain(8, 15) && !lay.same_domain(7, 8) && lay.same_domain(29, 0) && !lay.same_domain(58, 58));
	CHECK(lay.homes_in(1, 0) == 4 && lay.homes_in(1, 2) == 4 && lay.homes_in(1, 1) == 0);
	// what a node stores: with one domain its home shard and the next (the shards wrap around)
	const Layout one = ring_layout(3, 4, 29, 2, 0);
	CHECK(!one.several_domains() && one.domain_of(28) == 0);
	CHECK(one.stores[11] == (std::set<int>{ 11, 0 }) && one.stores[13] == (std::set<int>{ 1, 2 }));
	// in domains, along its rank the shards of the stages after its home's of which no home node is in its
	// domain: node 11 (domain 1, home 11, stage 2) not shard 3 (home node 15 in domain 1), shard 7 (nodes 7, 19:
	// domains 0, 2); node 13 (domain 1, home 1) shard 5 (nodes 5, 17)
	CHECK(lay.stores[11] == (std::set<int>{ 11, 7 }) && lay.stores[13] == (std::set<int>{ 1, 5 }));
	// a domain a replica (12 nodes): every shard has a home node in each, as with one domain
	CHECK(ring_layout(3, 4, 24, 2, 12).stores[11] == (std::set<int>{ 11, 0 }));
	// a domain a stage of a replica (4 nodes), 3 stored: the same rank's of the next two stages, each in
	// other domains; every shard stored by as many nodes
	const Layout st = ring_layout(3, 4, 24, 3, 4);
	CHECK(st.stores[5] == (std::set<int>{ 5, 9, 1 }) && st.stores[17] == (std::set<int>{ 5, 9, 1 }));
	std::vector<int> storers(st.S);
	for (int n = 0; n < st.N; n++)
		for (int q : st.stores[n])
			storers[q]++;
	CHECK(std::count(storers.begin(), storers.end(), 6) == st.S);
	// more than the stages after it give: the rest in order after its home
	CHECK(ring_layout(3, 4, 24, 4, 4).stores[5] == (std::set<int>{ 5, 9, 1, 6 }));
	// the tables: stage 0's alone unless set; a node holds those of the stages of the shards it stores, and asks the
	// nodes that hold a stage's in its order (its domain first, round from its place)
	CHECK(one.reads_tables(0) && !one.reads_tables(1) && one.holds_tables(11, 0) && one.holds_tables(13) &&
	      !one.holds_tables(5) && !one.holds_tables(7, 1) && rows_order(one, 0, 1).empty());
	CHECK(rows_order(one, 5, 0) == (std::vector<int>{ 11, 12, 13, 14, 15, 23, 24, 25, 26, 27, 0, 1, 2, 3 }));
	Layout pl = one;
	pl.table_stages = { 0, 1 };	// layer 0 on stage 0, the PLE layer on stage 1
	CHECK(pl.holds_tables(5, 1) && !pl.holds_tables(5, 0) && pl.holds_tables(7, 1) && !pl.holds_tables(8) &&
	      !pl.holds_tables(9, 2) && pl.holds_tables(3, 0) && pl.holds_tables(3, 1));
	CHECK(rows_order(pl, 4, 1) == (std::vector<int>{ 5, 6, 7, 15, 16, 17, 18, 19, 27, 28, 3 }));
	CHECK(lay.stage(7) == 1 && lay.rank(7) == 3 && lay.shard(1, 3) == 7);
	CHECK(lay.shard(3, 2) == 2 && lay.shard(-1, 2) == 10);	// the last stage and stage 0 are neighbours
	CHECK(lay.first_stage(3) && !lay.first_stage(4) && lay.last_stage(8) && !lay.last_stage(7));
	// the head's partner of stage g: the last stage's shard of rank g mod P; the shards it is the partner of
	CHECK(lay.head_from(0) == 8 && lay.head_from(1) == 9);
	CHECK(lay.head_served(8) == (std::vector<int>{ 0, 1, 2, 3 }) && lay.head_served(9) == (std::vector<int>{ 4, 5, 6, 7 }) &&
	      lay.head_served(10).empty() && lay.head_served(1).empty());
	CHECK(lay.head_serves(9, 6) && !lay.head_serves(8, 6) && !lay.head_serves(6, 9) && !lay.head_serves(9, 10));
	// the shards a shard exchanges values with: its stage's, the same rank's of the stages before and after (stage 0
	// is next to the last), and the head's: its stage's partner (here the same rank's of the next stage, or another),
	// or the shards of the stages it is the partner of
	CHECK(lay.neighbour_shards(5) == (std::vector<int>{ 1, 4, 5, 6, 7, 9 }));
	CHECK(lay.neighbour_shards(10) == (std::vector<int>{ 2, 6, 8, 9, 10, 11 }));
	CHECK(lay.neighbour_shards(1) == (std::vector<int>{ 0, 1, 2, 3, 5, 8, 9 }) && !lay.neighbours(1, 6) && !lay.neighbours(1, 10));
	CHECK(lay.neighbour_shards(8) == (std::vector<int>{ 0, 1, 2, 3, 4, 8, 9, 10, 11 }));
	CHECK(lay.neighbour_shards(9) == (std::vector<int>{ 1, 4, 5, 6, 7, 8, 9, 10, 11 }));
	// stages over ranks: a partner of several stages, every shard's neighbours as few whatever the network
	const Layout tall = ring_layout(7, 2, 14, 1, 0);
	CHECK(tall.head_served(12) == (std::vector<int>{ 0, 1, 4, 5, 8, 9 }) && tall.head_served(13) == (std::vector<int>{ 2, 3, 6, 7, 10, 11 }));
	for (int q = 0; q < tall.S; q++)
		CHECK(tall.neighbour_shards(q).size() <= (size_t)(tall.last_stage(q) ? 2 + 2 + 6 : 2 + 2 + 1));
	for (int a = 0; a < lay.S; a++)
		for (int b = 0; b < lay.S; b++) {
			const std::vector<int> na = lay.neighbour_shards(a);
			CHECK(lay.neighbours(a, b) == (std::find(na.begin(), na.end(), b) != na.end()) && lay.neighbours(a, b) == lay.neighbours(b, a));
		}
	CHECK(!lay.neighbours(-1, 0) && !lay.neighbours(0, 12));
	const Layout two = ring_layout(2, 2, 8, 2, 0);	// two stages: before and after are one; stage 0's partner, rank 0's
	CHECK(two.neighbour_shards(1) == (std::vector<int>{ 0, 1, 2, 3 }) && two.neighbour_shards(3) == (std::vector<int>{ 1, 2, 3 }) &&
	      two.neighbours(0, 2) && !two.neighbours(0, 3));
}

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
	const ValueRoles r(lay, 2), r4(lay, 4), r5(lay, 5);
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
	CHECK(r.sum_of(A(0, 3, 5, 1)) == Sum(0, 1, 5, 1) && r.sum_of(A(H, 1, 5)) == Sum(H, 2, 5));
	CHECK(r.stands_for(Sum(0, 1, 5, 2)) == (std::vector<ValueName>{ A(0, 2, 5, 2), A(0, 3, 5, 2) }) &&
	      r.stands_for(Sum(H, 2, 5)) == (std::vector<ValueName>{ A(H, 4, 5), A(H, 5, 5) }));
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

static std::vector<int> lengths(const RequestSteps &d)
{
	std::vector<int> v;
	for (int i = 0; i < d.M(); i++)
		v.push_back(d.T(i));
	return v;
}

void test_request_steps()
{
	CHECK(lengths(RequestSteps(20, 64)) == (std::vector<int>{ 20 }));
	CHECK(lengths(RequestSteps(64, 64)) == (std::vector<int>{ 64 }));
	CHECK(lengths(RequestSteps(65, 64)) == (std::vector<int>{ 63, 2 }));	// never one token alone
	CHECK(lengths(RequestSteps(129, 64)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(RequestSteps(1, 64)) == (std::vector<int>{ 1 }));		// unless the prompt is one
	CHECK(lengths(RequestSteps(3, 2)) == (std::vector<int>{ 3 }));
	// ubatches of 512 first, as one node would cut it: the 513th token is a ubatch of its own
	const RequestSteps d(513, 64);
	CHECK(d.M() == 9 && d.T(7) == 64 && d.T(8) == 1 && d.pos(8) == 512);
	// the generated tokens: one step each, after the prompt's
	CHECK(d.T(9) == 1 && d.pos(9) == 513 && d.pos(12) == 516);
	CHECK(!d.final(7) && d.final(8) && d.final(9));
	// every prompt, every chunk length: the steps cover the prompt in order, none is longer than
	// the chunk length (3 when it is 2), and a token is alone only where a piece of 512 leaves it
	for (int L : { 2, 3, 8, 64 })
		for (int m = 1; m <= 1100; m++) {
			const RequestSteps v(m, L);
			int at = 0;
			for (int i = 0; i < v.M(); i++) {
				CHECK(v.pos(i) == at && v.T(i) >= 1 && v.T(i) <= std::max(L, 3));
				CHECK(v.T(i) > 1 || (at % 512 == 0 && m - at == 1));
				CHECK(at / 512 == (at + v.T(i) - 1) / 512);	// within one piece
				at += v.T(i);
			}
			CHECK(at == m);
		}
	// the steps are a function of the prompt's length and the chunk length alone: a recomputation
	// repeats them. Pinned, so that a change of them is seen: pieces of 512 tokens, as
	// the reference computes them, each cut in chunks; a chunk of one token only where the
	// pieces leave one (the state depends on which tokens are computed alone)
	auto lengths = [](const RequestSteps &d) {
		std::vector<int> v;
		for (int i = 0; i < d.M(); i++)
			v.push_back(d.T(i));
		return v;
	};
	std::vector<int> want(10, 64);
	want.push_back(60);
	CHECK(lengths(RequestSteps(700, 64)) == want);
	CHECK(lengths(RequestSteps(129, 64)) == (std::vector<int>{ 64, 63, 2 }));
	CHECK(lengths(RequestSteps(513, 600)) == (std::vector<int>{ 512, 1 }));
	want.assign(8, 64);
	want.push_back(1);
	CHECK(lengths(RequestSteps(513, 64)) == want);
}

static bool same(const NodeRecord &a, const NodeRecord &b)
{
	if (a.shard != b.shard || a.ready != b.ready || a.version != b.version || a.counter != b.counter || a.stores != b.stores ||
	    a.checkpoints != b.checkpoints || a.requests.size() != b.requests.size() || a.heard.size() != b.heard.size())
		return false;
	for (size_t i = 0; i < a.requests.size(); i++)
		if (a.requests[i].req_id != b.requests[i].req_id || a.requests[i].done != b.requests[i].done ||
		    a.requests[i].start_state != b.requests[i].start_state || a.requests[i].must_start_over != b.requests[i].must_start_over ||
		    a.requests[i].catching != b.requests[i].catching ||
		    a.requests[i].tokens != b.requests[i].tokens || a.requests[i].over != b.requests[i].over)
			return false;
	for (size_t i = 0; i < a.heard.size(); i++) {
		const NeighbourReport &x = a.heard[i], &y = b.heard[i];
		if (x.node != y.node || x.ago_ms != y.ago_ms || x.shard != y.shard || x.ready != y.ready || x.version != y.version ||
		    x.counter != y.counter || x.has_said != y.has_said || x.said.done != y.said.done || x.said.start_state != y.said.start_state ||
		    x.said.must_start_over != y.said.must_start_over || x.said.catching != y.said.catching)
			return false;
	}
	return true;
}

template <class F> static bool every_prefix_fails(const std::vector<char> &d, F unpack)
{
	for (size_t n = 0; n < d.size(); n++)
		if (unpack(std::vector<char>(d.begin(), d.begin() + n)))
			return false;
	return true;
}

void test_packing()
{
	NodeRecord r;
	r.shard = 7;
	r.ready = true;
	r.version = 3u << 20 | 5;
	r.counter = 99;
	r.stores = { 7, 8, 11 };
	r.checkpoints = { CheckpointEntry{ 1, 7, 0 }, CheckpointEntry{ 1, 3, 32, false } };
	// the state's step and the start its shard must make from, NO_STATE or not; the flags each alone
	r.requests = { RequestStatus{ 1, 17, 12, true, false, 5 }, RequestStatus{ 2, NO_STATE, NO_STATE, false, true, 0, true },
		       RequestStatus{ 9, -1, -1, false, false, 1 << 20 } };
	r.heard = { NeighbourReport{ 4, 120, 3, true, 2u << 20 | 1, 41, true, RequestStatus{ 1, 16, NO_STATE, true, true } },
		    NeighbourReport{ 6, -1, -1, false, 0, 0, false, RequestStatus{} } };
	// a whole state's copy where an all-reduce's number would be (allreduce_or_copy)
	const std::vector<ValueName> names = { ValueName{ V_PARTIAL, 3, 5, 12 }, ValueName{ V_HIDDEN, 0, 2, 12 }, ValueName{ V_TOKEN, 0, 0, 30 },
					  ValueName{ V_REQ, 0, 0, 0 }, ValueName{ V_STATE, 0, 4, 9, 0, 3 } };
	NodeRecord r2;
	std::vector<ValueName> names2;
	const std::vector<char> d = pack_record(r, names);
	CHECK(unpack_record(d, r2, names2) && same(r, r2) && names2 == names);
	CHECK(every_prefix_fails(d, [](const std::vector<char> &x) {
		NodeRecord a;
		std::vector<ValueName> b;
		return unpack_record(x, a, b);
	}));
	CHECK(unpack_record(pack_record(NodeRecord{}), r2, names2) && same(NodeRecord{}, r2) && names2.empty());

	CHECK(unpack_names(pack_names(names), names2) && names2 == names);
	// ... with an answer's bits on its kind too
	CHECK(unpack_names(pack_names({ ValueName{ (uint8_t)(V_STATE | NAME_COMING), 0, 4, 9, 0, 200 } }), names2) && names2.size() == 1 &&
	      names2[0].copy == 200 && names2[0].allreduce == 0);
	// a client's poll: the node's place in the order of succession, the tokens from the first it lacks, the nodes it asks
	// of, and the holders it tells; each section counted, none left out and what it tells on of the records: each stage's
	// used_after and farthest front, the shards that must start over
	PollData pd{ 2, 5, { 70, 71 }, { 3, 0, 447 }, { { 16, 5 }, { 16, 9 }, { 8, 2 } }, { { -1, 3 }, { 7, 9 } }, { 4, 0 } }, pd2;
	const std::vector<char> pp = pack_poll(pd);
	CHECK(unpack_poll(pp, pd2) && pd2.place == 2 && pd2.tokens_from == 5 && pd2.tokens == pd.tokens && pd2.about == pd.about &&
	      pd2.holders == pd.holders && pd2.stages == pd.stages && pd2.shards_must_start_over == pd.shards_must_start_over);
	CHECK(unpack_poll(pack_poll(PollData{ -1, 0, {}, { 3 }, {}, {}, {} }), pd2) && pd2.place == -1 && pd2.tokens.empty() &&
	      pd2.about == std::vector<int>{ 3 } && pd2.holders.empty() && pd2.stages.empty() && pd2.shards_must_start_over.empty());
	CHECK(pack_poll(PollData{}).size() == 28 && !unpack_poll({}, pd2));
	for (size_t k = 0; k < pp.size(); k++)	// a cut poll is refused
		CHECK(!unpack_poll(std::vector<char>(pp.begin(), pp.begin() + k), pd2));
	CHECK(every_prefix_fails(pack_names(names), [](const std::vector<char> &x) {
		std::vector<ValueName> b;
		return unpack_names(x, b);
	}));

	// a checkpoint: the tokens up to its step and the compute side's bytes (whatever is left is those)
	Snapshot sv, sv2;
	sv.M = 2;
	sv.last = 40;
	sv.n_past = 70;
	sv.tokens = { { 1, 11 }, { 2, 12 } };
	sv.blob = { 'a', 'b', 'c' };
	const std::vector<char> sd = pack_snapshot(sv);
	CHECK(unpack_snapshot(sd, sv2) && sv2.M == 2 && sv2.last == 40 && sv2.n_past == 70 && sv2.tokens == sv.tokens && sv2.blob == sv.blob);
	for (size_t k = 0; k < 16 + 2 * 8; k++)
		CHECK(!unpack_snapshot(std::vector<char>(sd.begin(), sd.begin() + k), sv2));
	CHECK(attempt_count(make_attempt(3, 8)) == 3 && attempt_start(make_attempt(3, 8)) == 8 && attempt_start(make_attempt(1, -1)) == -1);
	CHECK(make_attempt(2, -1) < make_attempt(2, 0) && make_attempt(2, 100) < make_attempt(3, -1));

	Request q, q2;
	q.n_gen = 16;
	q.chunk_len = 32;
	q.prompt = { 5, 6, 7, 8, 9 };
	q.tokens = { 100, 101 };
	CHECK(unpack_request(pack_request(q), q2) && q2.n_gen == 16 && q2.chunk_len == 32 && q2.prompt == q.prompt && q2.tokens == q.tokens);
	CHECK(every_prefix_fails(pack_request(q), [](const std::vector<char> &x) {
		Request b;
		return unpack_request(x, b);
	}));

	const std::vector<StayingNode> keep = { { 1, 4, 17 }, { 7, -1, NO_STATE } };
	std::vector<StayingNode> keep2;
	CHECK(unpack_keep(pack_keep(keep), keep2) && keep2 == keep);
	CHECK(every_prefix_fails(pack_keep(keep), [](const std::vector<char> &x) {
		std::vector<StayingNode> b;
		return unpack_keep(x, b);
	}));

	// a count that the data cannot hold is refused, not allocated
	WireWriter w;
	w.put<int32_t>(INT32_MAX);
	CHECK(!unpack_names(w.d, names2) && !unpack_keep(w.d, keep2));
	w.d.clear();
	w.put<int32_t>(-1);
	CHECK(!unpack_names(w.d, names2) && !unpack_keep(w.d, keep2));

	// a value's name in the header, with its step's position and tokens, FINAL and AGAIN beside it (an all-reduce's
	// number up to 255); the bits a value does not use (0x1000, 0x4000) stay clear; a name alone has none of them
	std::vector<ValueName> in_header = names;
	in_header.push_back(ValueName{ V_SUM, 255, 3, 7 });
	for (const ValueName &n : in_header)
		for (bool final : { false, true })
			for (bool again : { false, true }) {
				MsgHeader h{};
				set_value(h, n, ValueStep{ 96, 32, final, again });
				const ValueStep s = value_step(h);
				CHECK(value_name(h) == n && ((h.flags & FINAL) != 0) == final && ((h.flags & AGAIN) != 0) == again &&
				      (h.flags & 0x5000) == 0 && h.pos == 96 && h.T == 32 && s.pos == 96 && s.T == 32 && s.final == final &&
				      s.again == again);
				MsgHeader g{};
				set_name(g, n);
				CHECK(value_name(g) == n && (g.flags & (FINAL | AGAIN)) == 0 && value_step(g).pos == 0 && value_step(g).T == 0);
			}

	// the header's fields that mean something else by kind, and where they go on the wire: a duration (1 + whole
	// milliseconds, 0: not said), a poll's and an assignment's fields, a value's aux and aux2
	CHECK(ms_field(0) == 1 && ms_field(41) == 42 && ms_field(INT32_MAX) == INT32_MAX && ms_field(UINT64_MAX) == INT32_MAX);
	CHECK(ms_said(0) == -1 && ms_said(-7) == -1 && ms_said(1) == 0 && ms_said(42) == 41 && ms_said(ms_field(1000)) == 1000);
	for (const Poll &p : { Poll{ 17, 32, 40, false }, Poll{ 0, -1, 0, true } }) {
		MsgHeader h{};
		set_poll(h, p);
		const Poll q = poll_of(h);
		CHECK(h.step == p.number && h.pos == p.common && h.aux == p.collected && h.flags == (p.done ? POLL_DONE : 0));
		CHECK(q.number == p.number && q.common == p.common && q.collected == p.collected && q.done == p.done);
	}
	{
		MsgHeader h{};
		set_assign(h, Assignment{ 5, 3ULL << 32 | 7, -1 });
		const Assignment a = assign_of(h);
		CHECK(h.to == 5 && h.attempt == (3ULL << 32 | 7) && h.pos == -1 && a.shard == 5 && a.version == (3ULL << 32 | 7) &&
		      a.fetch_from == -1);
	}
	{
		const ValueName n{ V_PARTIAL, 2, 3, 9 };
		MsgHeader h{};
		set_name(h, n);
		set_allreduces_done(h, 2);
		set_top(h, 8);
		CHECK(h.aux == 2 && allreduces_done(h) == 2 && in_turn_ms(h) == -1 && h.aux2 == 9 && top_of(h) == 8);
		set_in_turn(h, 1500);	// its first piece sent in turn: aux says when the rest will have left
		CHECK((h.flags & IN_TURN) && h.aux == 1501 && in_turn_ms(h) == 1500 && allreduces_done(h) == 0 && value_name(h) == n);
		set_top(h, -1);
		CHECK(h.aux2 == 0 && top_of(h) == -1);
		set_made_in_attempt(h, true);	// a token's
		CHECK(h.aux2 == 1 && made_in_attempt(h));
		set_made_in_attempt(h, false);
		CHECK(h.aux2 == 0 && !made_in_attempt(h));
	}

	// each kind's other fields, through its views, where they go on the wire: HEARD, a record's why and what goes with it,
	// a pull's wait, a state's or a "no"'s time on its way, an ask for the whole state, a relay's target and the
	// address the network carries
	{
		MsgHeader h{};
		h.flags = REC_NO;
		set_heard(h, true);
		CHECK(h.flags == (REC_NO | HEARD) && why_of(h) == REC_NO);
		CHECK(take_heard(h) && h.flags == REC_NO && !take_heard(h) && h.flags == REC_NO);
		set_heard(h, false);
		CHECK(h.flags == REC_NO);
	}
	{
		MsgHeader h{};
		set_why(h, REC_POLL);
		set_echo(h, 77);
		CHECK(h.flags == REC_POLL && h.step == 77 && why_of(h) == REC_POLL && echo_of(h) == 77);
		MsgHeader r{};
		set_why(r, REC_REFUSE);
		set_refused(r, 6);
		CHECK(r.flags == REC_REFUSE && r.to == 6 && refused_of(r) == 6);
		MsgHeader o{};
		set_why(o, REC_OF);
		CHECK(counter_here(o) == -1 && !answers_ready(o));
		set_counter_here(o, 41);
		set_answers_ready(o);
		CHECK(o.attempt == 42 && counter_here(o) == 41 && o.step == 1 && answers_ready(o));
		o.attempt = UINT64_MAX;	// as many as it can say
		CHECK(counter_here(o) == INT64_MAX);
	}
	{
		MsgHeader h{};
		CHECK(waited_ms(h) == -1 && coming_ms(h) == -1);
		set_waited(h, 250);
		CHECK(h.aux == 251 && waited_ms(h) == 250);
		set_coming(h, 0);
		CHECK(h.aux == 1 && coming_ms(h) == 0);
		set_asker_done(h, NO_STATE);
		CHECK(h.step == (uint32_t)NO_STATE && asker_done(h) == NO_STATE);
		set_asker_done(h, 12);
		CHECK(h.step == 12 && asker_done(h) == 12);
		set_relay_to(h, 9);
		set_carried(h, Carried{ 4242, 0x0100007f });
		CHECK(h.pos == 9 && relay_to(h) == 9 && h.aux == 4242 && h.aux2 == 0x0100007f && carried_of(h).port == 4242 &&
		      carried_of(h).ipv4 == 0x0100007f);
	}
	// a token's data, a stage's input's
	CHECK(token_in(pack_token(73)) == 73 && pack_token(73).size() == 4 && pack_token(NO_TOKEN).empty() &&
	      token_in({}) == NO_TOKEN && token_in(std::vector<char>(3)) == NO_TOKEN);
	{
		const std::vector<char> bytes{ 1, 2, 3 };
		const std::vector<char> d = pack_hidden(5, 20, { 7, 8 }, bytes);
		int32_t M = 0, last = 0;
		std::vector<int32_t> toks;
		std::vector<char> got;
		CHECK(d.size() == 8 + 2 * 4 + 3 && hidden_shape(d, M, last) && M == 5 && last == 20);
		CHECK(hidden_of(d, 2, toks, &got) && toks == (std::vector<int32_t>{ 7, 8 }) && got == bytes);
		toks = { 1 };
		CHECK(!hidden_of(d, 5, toks, nullptr) && toks == (std::vector<int32_t>{ 1 }) && !hidden_of(d, -1, toks, nullptr));
		CHECK(!hidden_shape(std::vector<char>(7), M, last));
	}
	// the anti-entropy's data: others' records (read as far as the data goes), digests, versions by group
	{
		const std::vector<RecordOf> rs{ RecordOf{ 3, 1, true, 5ULL << 32 | 2 }, RecordOf{ 4, -1, false, 9 } };
		std::vector<char> d = pack_records_of(rs);
		CHECK(d.size() == 4 + 2 * 20 && records_of_room(4 + 2 * 20) == 2 && records_of_room(4 + 2 * 20 - 1) == 1 &&
		      records_of_room(3) == 0);
		std::vector<RecordOf> back = unpack_records_of(d);
		CHECK(back.size() == 2 && back[0].node == 3 && back[0].shard == 1 && back[0].ready && back[0].version == (5ULL << 32 | 2) &&
		      back[1].node == 4 && back[1].shard == -1 && !back[1].ready && back[1].version == 9);
		d.resize(d.size() - 1);	// the last one cut short: the first alone
		CHECK(unpack_records_of(d).size() == 1 && unpack_records_of({}).empty());
		std::vector<uint64_t> dg;
		CHECK(unpack_digest(pack_digest({ 1, 2, 3 }), 3, dg) && dg == (std::vector<uint64_t>{ 1, 2, 3 }) &&
		      !unpack_digest(pack_digest({ 1, 2 }), 3, dg));
		// 40 nodes: groups 0 (32 nodes) and 1 (8 nodes)
		std::vector<GroupVersions> gs{ GroupVersions{ 1, std::vector<uint64_t>(8, 6) } }, gb;
		std::vector<char> v = pack_versions(gs);
		CHECK(v.size() == 4 + 4 + 8 * 8 && unpack_versions(v, 40, gb) && gb.size() == 1 && gb[0].group == 1 && gb[0].versions == gs[0].versions);
		CHECK(!unpack_versions(v, 32, gb));	// no group 1 of 32 nodes
		v.resize(v.size() - 8);
		CHECK(!unpack_versions(v, 40, gb));	// a version short
	}

	// a message inside a relay
	Msg m = make_msg((uint16_t)K_PULL, 3, 12, 5, 0);
	m.h.attempt = 9;
	m.h.src = 41;
	m.data = pack_names(names);
	Msg in;
	CHECK(unpack_inner(pack_inner(m), in) && in.h.type == K_PULL && in.h.req_id == 3 && in.h.attempt == 9 && in.h.src == 41 &&
	      in.data == m.data && in.h.bytes == m.data.size());
	CHECK(!unpack_inner(std::vector<char>(63), in));
}

// The settings by name: a number for a number, a whole one for a count, a switch's words; nothing
// else is taken (a value that is not one was 0 before)
void test_settings()
{
	Settings s;
	CHECK(s.checkpoint_every > 0 && s.checkpoint_every <= s.steps_kept);	// a shard that loses all its nodes goes on from a checkpoint
	CHECK(set_setting(s, "quiet_ms", "70") && s.quiet_ms == 70);
	CHECK(set_setting(s, "quiet_ms", "1e9") && s.quiet_ms == 1e9);
	CHECK(!set_setting(s, "partial_timeout_ms", "20") && !set_setting(s, "multicast_max", "60000"));
	CHECK(!set_setting(s, "link_mbit", "10") && !set_setting(s, "datagram_max", "2100"));	// the network's: Link
	CHECK(set_setting(s, "steps_kept", "8") && s.steps_kept == 8);
	CHECK(set_setting(s, "load_retry_ms", "2000") && s.load_retry_ms == 2000);
	CHECK(!set_setting(s, "steps_kept", "8.5") && !set_setting(s, "steps_kept", "1e12") && s.steps_kept == 8);
	CHECK(!set_setting(s, "poll_ms", "") && !set_setting(s, "poll_ms", "abc") && !set_setting(s, "poll_ms", "5x") && s.poll_ms == 1000);
	CHECK(set_setting(s, "relay", "off") && !s.relay && set_setting(s, "relay", "1") && s.relay);
	CHECK(!set_setting(s, "relay", "maybe") && s.relay);
	CHECK(!set_setting(s, "no_such", "1"));
}
