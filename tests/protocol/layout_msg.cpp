// The protocol's tests (main.cpp): the layout, a request's steps, the settings by name, the
// messages packed.
#include "tests/protocol/harness.h"

void test_layout()
{
	const Layout lay = ring_layout(3, 4, 29, 2, 8);	// 12 shards, 29 nodes, in domains of 8
	CHECK(lay.S == 12 && lay.N == 29 && lay.G == 3 && lay.P == 4);
	CHECK(lay.home(0) == 0 && lay.home(13) == 1 && lay.home(28) == 4);
	CHECK(lay.domain_of(7) == 0 && lay.domain_of(8) == 1 && lay.domain_of(28) == 3 && lay.domain_of(29) == -1);
	CHECK(lay.several_domains() && lay.same_domain(8, 15) && !lay.same_domain(7, 8) && !lay.same_domain(29, 29));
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
	// pieces of 512 first, as one node would cut it: the 513th token is a piece of its own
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

static bool same(const Record &a, const Record &b)
{
	if (a.shard != b.shard || a.ready != b.ready || a.version != b.version || a.counter != b.counter || a.stores != b.stores ||
	    a.checkpoints != b.checkpoints || a.requests.size() != b.requests.size() || a.heard.size() != b.heard.size())
		return false;
	for (size_t i = 0; i < a.requests.size(); i++)
		if (a.requests[i].req_id != b.requests[i].req_id || a.requests[i].attempt != b.requests[i].attempt || a.requests[i].done != b.requests[i].done ||
		    a.requests[i].usable != b.requests[i].usable || a.requests[i].has_input != b.requests[i].has_input ||
		    a.requests[i].getting != b.requests[i].getting)
			return false;
	for (size_t i = 0; i < a.heard.size(); i++) {
		const HeardOf &x = a.heard[i], &y = b.heard[i];
		if (x.node != y.node || x.ago_ms != y.ago_ms || x.shard != y.shard || x.ready != y.ready || x.version != y.version ||
		    x.counter != y.counter || x.has_said != y.has_said || x.said.attempt != y.said.attempt || x.said.done != y.said.done ||
		    x.said.usable != y.said.usable || x.said.getting != y.said.getting)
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
	Record r;
	r.shard = 7;
	r.ready = true;
	r.version = 3u << 20 | 5;
	r.counter = 99;
	r.stores = { 7, 8, 11 };
	r.checkpoints = { CheckpointSaid{ 1, 7, 0 }, CheckpointSaid{ 1, 3, 32, false } };
	r.requests = { Said{ 1, 4, 17, true, true }, Said{ 2, 1ULL << 40, NO_STATE, false, false, true }, Said{ 9, 1, -1, true } };
	r.heard = { HeardOf{ 4, 120, 3, true, 2u << 20 | 1, 41, true, Said{ 1, 4, 16, false, false, true } },
		    HeardOf{ 6, -1, -1, false, 0, 0, false, Said{} } };
	// a whole state's copy where an all-reduce's number would be (allreduce_or_copy)
	const std::vector<Name> names = { Name{ V_PARTIAL, 3, 5, 12 }, Name{ V_HIDDEN, 0, 2, 12 }, Name{ V_TOKEN, 0, 0, 30 },
					  Name{ V_REQ, 0, 0, 0 }, Name{ V_STATE, 0, 4, 9, 0, 3 } };
	Record r2;
	std::vector<Name> names2;
	const std::vector<char> d = pack_record(r, names);
	CHECK(unpack_record(d, r2, names2) && same(r, r2) && names2 == names);
	CHECK(every_prefix_fails(d, [](const std::vector<char> &x) {
		Record a;
		std::vector<Name> b;
		return unpack_record(x, a, b);
	}));
	CHECK(unpack_record(pack_record(Record{}), r2, names2) && same(Record{}, r2) && names2.empty());

	CHECK(unpack_names(pack_names(names), names2) && names2 == names);
	// ... with an answer's bits on its kind too
	CHECK(unpack_names(pack_names({ Name{ (uint8_t)(V_STATE | NAME_COMING), 0, 4, 9, 0, 200 } }), names2) && names2.size() == 1 &&
	      names2[0].copy == 200 && names2[0].allreduce == 0);
	// a client's poll: the nodes it asks of, and the holders it tells (C2); no holders, no section of them
	PollData pd{ { 3, 0, 447 }, { { 16, 5 }, { 16, 9 }, { 8, 2 } } }, pd2;
	const std::vector<char> pp = pack_poll(pd);
	CHECK(unpack_poll(pp, pd2) && pd2.about == pd.about && pd2.holders == pd.holders);
	CHECK(unpack_poll(pack_poll(PollData{ { 3 }, {} }), pd2) && pd2.about == std::vector<int>{ 3 } && pd2.holders.empty());
	CHECK(unpack_poll(pack_poll(PollData{ {}, { { -1, 4 } } }), pd2) && pd2.about.empty() && pd2.holders.size() == 1);
	CHECK(pack_poll(PollData{ { 3, 0, 447 }, {} }).size() == 16 && unpack_poll({}, pd2) && pd2.about.empty());
	for (size_t k = 1; k < pp.size(); k++)	// a cut poll is refused, but where the holders would begin
		CHECK(unpack_poll(std::vector<char>(pp.begin(), pp.begin() + k), pd2) == (k == 16));
	CHECK(every_prefix_fails(pack_names(names), [](const std::vector<char> &x) {
		std::vector<Name> b;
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
	q.have = { 100, 101 };
	CHECK(unpack_request(pack_request(q), q2) && q2.n_gen == 16 && q2.chunk_len == 32 && q2.prompt == q.prompt && q2.have == q.have);
	CHECK(every_prefix_fails(pack_request(q), [](const std::vector<char> &x) {
		Request b;
		return unpack_request(x, b);
	}));

	const std::vector<Keep> keep = { { 1, 4, make_attempt(3, -1), 17 }, { 7, -1, 0, NO_STATE } };
	std::vector<Keep> keep2;
	CHECK(unpack_keep(pack_keep(keep), keep2) && keep2 == keep);
	CHECK(every_prefix_fails(pack_keep(keep), [](const std::vector<char> &x) {
		std::vector<Keep> b;
		return unpack_keep(x, b);
	}));

	// a count that the data cannot hold is refused, not allocated
	Writer w;
	w.put<int32_t>(INT32_MAX);
	CHECK(!unpack_names(w.d, names2) && !unpack_keep(w.d, keep2));
	w.d.clear();
	w.put<int32_t>(-1);
	CHECK(!unpack_names(w.d, names2) && !unpack_keep(w.d, keep2));

	// a value's name in the header, with FINAL and AGAIN beside it (an all-reduce's number up to 255); the bits a
	// value does not use (0x1000, 0x4000) stay clear
	std::vector<Name> in_header = names;
	in_header.push_back(Name{ V_SUM, 255, 3, 7 });
	for (const Name &n : in_header)
		for (bool final : { false, true })
			for (bool again : { false, true }) {
				MsgHeader h{};
				set_name(h, n, final, again);
				CHECK(value_name(h) == n && ((h.flags & FINAL) != 0) == final && ((h.flags & AGAIN) != 0) == again &&
				      (h.flags & 0x5000) == 0);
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
