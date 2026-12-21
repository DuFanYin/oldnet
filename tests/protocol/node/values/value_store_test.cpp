// Tests of a request's values on a node (protocol/node/values/value_store.h): what is kept, and for how long.
#include "tests/protocol/harness.h"

using namespace protocol;

// An all-reduce's partial sums are kept only until they are all in: then their sum is, and the sum is given to a
// node that pulls one of them. What a node made stays for retention_steps steps, what it took goes
// when it is used. Partial sums that come before their all-reduce are kept only while there is room.
TEST(sum_retained)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.retention_steps = 2;
	set.early_partials_kb = 1;
	set.slices_save_ms = 1e9;	// partial sums whole, whatever their size: no saving reaches it (slices: in slices)
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// shard 0: stage 0, with shard 1
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;		// a prompt of one token (step 0); the coordinator has the tokens of steps 0 .. 4
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	q.tokens = { 70, 71, 72, 73, 74 };
	Msg rq = request_msg(q, make_attempt(1, -1), 8);
	n.message(2 * S, std::move(rq));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.computing().on() && c.computing().step() == 0);
	uint64_t t = 2 * S;
	{	// node 5 ready on shard 1: what this node pushes to its stage goes to it
		NodeRecord r;
		r.shard = 1;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		r.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, true });
		n.message(++t, record_msg(r, 5));
	}
	auto value = [&](ValueName nm, std::vector<char> d, int32_t top = -1) {
		Msg m = make_msg(MsgKind::value, 1, 0, nm.step, 1);
		name_value(m.h, nm);
		m.h.aux2 = (uint32_t)(top + 1);	// how far the sender knows the last stage to be
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = std::move(d);
		n.message(++t, std::move(m));
	};
	auto pull = [&](std::vector<ValueName> names) {
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		set_heard(m.h, true);	// node 5 hears this node
		m.data = ask_data(names);
		t = std::max(t, io.settle());	// what it sent before has gone: what comes now is the answer
		io.forget_sent();
		n.message(++t, std::move(m));
		t = std::max(t, io.settle());
	};
	auto partial = [&](uint8_t allreduce, int shard, int32_t step = 0) { return ValueName{ v_partial, allreduce, shard, step }; };
	auto sum = [&](uint8_t allreduce, int32_t step = 0) { return ValueName{ v_sum, allreduce, 0, step }; };
	auto hidden = [&](int32_t step) { return ValueName{ v_hidden, 0, 0, step }; };
	auto handoff = [&](int32_t step) { return ValueName{ v_partial, handoff_allreduce, 0, step }; };	// its own
	// its own partial sum: kept and given while the other shard's is not in
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	CHECK(c.computing().allreduce() == 0 && c.values().has(partial(0, 0)) && io.sums.empty());
	// to node 5, twice (a datagram, this node the only one of its shard in groups)
	CHECK(n.counts().pushed == 2 && n.counts().pushed_bytes == 2 && n.counts().pushed_late == 0);
	pull({ partial(0, 0) });	// its push to node 5 is still in flight: not sent again, said to be coming
	CHECK(io.sent().size() == 1 && why_of(io.sent()[0].second) == rec_no);
	CHECK(n.counts().answered == 0 && n.counts().said_no == 1);
	t += 1000000000ULL;
	pull({ partial(0, 0) });
	CHECK(io.sent().size() == 1 && io.sent()[0].first == 5 && name_of(io.sent()[0].second.h) == partial(0, 0));
	CHECK(n.counts().answered == 1 && n.counts().answered_bytes == 1);	// pulled late, but it pushes by its
	CHECK(n.counts().shown_late == 0);					// records anyway: not counted
	pull({ partial(0, 0) });	// ... and that answer too
	CHECK(io.sent().size() == 1 && why_of(io.sent()[0].second) == rec_no);
	// the other shard's partial sum comes: the partial sums are given to the compute side to add (its own kept
	// meanwhile, nothing pulled, the others' not given again); the sum it gives back is kept, the others' partial
	// sums go, its own stays until it has the sum of its next all-reduce
	value(partial(0, 1), { 4 });
	CHECK(io.adds.size() == 1 && io.adds[0].partials == (std::vector<std::vector<char>>{ { 3 }, { 4 } }) && io.sums[0][0] == 7);
	CHECK(c.computing().allreduce() == 0 && c.computing().adding() == 0 && c.computing().allreduces_done() == 0);
	CHECK(c.values().has(partial(0, 0)) && !c.values().has(partial(0, 1)) && !c.values().has(sum(0)));
	n.tick(t += 100 * ns_per_ms);
	CHECK(c.wait().values().empty() && io.adds.size() == 1);
	value(partial(0, 1), { 4 });
	CHECK(io.adds.size() == 1);
	pull({ partial(0, 0) });
	CHECK(io.sent().size() == 1 && name_of(io.sent()[0].second.h) == partial(0, 0) && io.sent()[0].second.data[0] == 3);
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 1 && io.sums[0][0] == 7 && c.computing().allreduce() == -1 && c.computing().adding() == -1 && c.computing().has_sum(0) && !c.computing().has_sum(1));
	CHECK(c.values().has(sum(0)) && c.values().has(partial(0, 0)) && !c.values().has(partial(0, 1)) && c.values().size() == 2);
	// pulled both partial sums: the sum, once
	pull({ partial(0, 0), partial(0, 1) });
	CHECK(io.sent().size() == 1 && name_of(io.sent()[0].second.h) == sum(0) && io.sent()[0].second.data[0] == 7);
	CHECK(n.counts().answered == 3 && n.counts().shown_late == 0);
	// a partial sum of an all-reduce that has its sum is not taken again
	value(partial(0, 1), { 4 });
	CHECK(c.values().size() == 2);
	// before their all-reduce: the next all-reduce's partial sum is taken whatever its size, the ones beyond while
	// there is room (1 KB here)
	value(partial(1, 1), std::vector<char>(4000, 1));
	CHECK(c.values().has(partial(1, 1)));
	value(partial(2, 1), std::vector<char>(2000, 1));
	CHECK(!c.values().has(partial(2, 1)));
	value(partial(2, 1), std::vector<char>(500, 1));
	CHECK(c.values().has(partial(2, 1)));
	value(partial(3, 1), std::vector<char>(600, 1));
	CHECK(!c.values().has(partial(3, 1)));
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 1, std::vector<char>(4000, 1));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 2 && io.sums[1][0] == 2 && c.computing().has_sum(1) && !c.computing().has_sum(2));
	CHECK(!c.values().has(partial(0, 0)) && c.values().has(partial(1, 0)));	// its own of all-reduce 0 gone
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 2, std::vector<char>(500, 2));
	io.give_sums(n, ++t);
	CHECK(io.sums.size() == 3 && io.sums[2][0] == 3 && c.computing().has_sum(2) && !c.computing().has_sum(3));
	// waiting at an all-reduce, given the sum by a node that has it: the compute side goes on
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 3, { 9 });
	CHECK(c.computing().allreduce() == 3 && io.sums.size() == 3);
	value(sum(3), { 42, 0, 0, 0, 0, 0, 0, 0 });
	CHECK(io.sums.size() == 4 && io.sums[3][0] == 42 && c.computing().allreduce() == -1);
	CHECK(c.values().size() == 5 && c.values().has(sum(3)) && c.values().at(sum(3)).mine && c.values().has(partial(3, 0)));
	// the step's end: what the stage hands on, and its own partial sum of the handoff, are kept with the sums
	auto done = [&](int32_t step) { step_done(n, ++t, 1, c.kv_cache().version(), step, { 1, 2, 3 }); };
	done(0);
	CHECK(c.kv_cache().done() == 0 && c.values().size() == 7 && c.values().has(hidden(0)) && c.values().has(handoff(0)) && c.computing().on() &&
	      c.computing().step() == 1);
	// What it made stays while the node farthest on in a shard can need it: until every shard's progress is
	// retention_steps steps beyond it (2 here; the prompt's chunk: retention_chunks, 1). The lowest progress
	// comes with the coordinator's polls. Its own progress drops nothing.
	uint32_t polls = 0;
	auto tell_lowest_progress = [&](int32_t least) {
		Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 8;
		encode(m, PollMsg{ ++polls, -1, least, -1, false, false, false, PollData{} });
		n.message(++t, std::move(m));
	};
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 1, 0, { 1 });
	value(partial(0, 1, 1), { 1 });
	io.give_sums(n, ++t);
	done(1);
	done(2);
	done(3);
	value(partial(0, 1, 4), { 1 }, 3);		// how far the last stage is drops nothing
	n.tick(++t);
	CHECK(c.values().size() == 15 && c.computing().on() && c.computing().step() == 4 && c.heard.peers.low_watermark() == -1);
	tell_lowest_progress(1);		// every shard has done step 1: the chunk (step 0) goes
	n.tick(++t);
	CHECK(c.heard.peers.low_watermark() == 1 && c.values().size() == 9 && !c.values().has(hidden(0)) && !c.values().has(handoff(0)) && c.values().has(sum(0, 1)) &&
	      c.values().has(hidden(1)) && c.values().has(handoff(1)));
	value(partial(1, 1, 4), { 1 });
	tell_lowest_progress(3);		// step 3: what was made at step 1 goes
	n.tick(++t);
	CHECK(c.values().size() == 6 && !c.values().has(sum(0, 1)) && !c.values().has(hidden(1)) && !c.values().has(handoff(1)) && c.values().has(hidden(2)) &&
	      c.values().has(hidden(3)) && c.values().has(handoff(3)));
	// pulled a partial sum of a step whose values are gone: its record, with the name
	pull({ partial(0, 0, 1) });
	CHECK(io.sent().size() == 1 && io.sent()[0].second.h.type == MsgKind::record && why_of(io.sent()[0].second) == rec_no);
	CHECK(n.counts().said_no == 3 && n.counts().answered == 3);
	// a partial sum of a step done is not taken
	value(partial(0, 1, 3), { 1 });
	CHECK(c.values().size() == 6);
	// Node 0, of the same shard, says it can progress: it pushes the partial sums, not this node. What it made
	// pulled late by node 5 (of shard 1: it takes them), this node pushes to node 5 too for two poll periods
	// (Pushing to the late): counted apart.
	t += 3000000000ULL;
	for (const int x : { 0, 5 }) {
		NodeRecord r;
		r.shard = x % 4;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), 3, true } };
		n.message(++t, record_msg(r, x));
	}
	const NodeCounts was = n.counts();
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 4, 0, { 5 });
	CHECK(n.counts().pushed == was.pushed);
	t += 1000000000ULL;
	pull({ hidden(3) });
	CHECK(io.sent().size() == 1 && n.counts().answered == was.answered + 1 && n.counts().shown_late == was.shown_late + 1);
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 4, 1, { 6 });
	CHECK(n.counts().pushed == was.pushed + 1 && n.counts().pushed_late == was.pushed_late + 1 &&
	      n.counts().pushed_late_bytes == was.pushed_late_bytes + 1);
	CHECK(!io.logged("WRONG"));
}

// What a node holds of a request's values, kept as they come and go (ValueStore::bytes and first_step, which every event
// asks: Node::measure): after each of ValueStore's transitions, what a walk over the values finds
TEST(held_counts)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.retention_steps = 2;
	const ValueRoles r(layout, 0);	// on shard 0, of stage 0 (not the last), with shard 1
	ValueStore k;
	auto walked = [&] {	// and each value found by its name, the names in order within a step
		uint64_t bytes = 0;
		int32_t first = INT32_MAX;
		size_t n_ = 0;
		bool found = true, ordered = true;
		ValueName before;
		bool any = false;
		k.each([&](const ValueName &n, const Value &v) {
			bytes += v.data->size();
			first = std::min(first, n.step);
			n_++;
			found = found && k.of(n) == &v;
			ordered = ordered && (!any || before.step != n.step || before < n);
			before = n;
			any = true;
		});
		return k.bytes() == bytes && k.first_step() == first && k.size() == n_ && found && ordered;
	};
	auto of = [](size_t bytes) {
		Value v;
		v.data = bytes_of(std::vector<char>(bytes, 1));
		return v;
	};
	auto partial = [](uint8_t allreduce, int shard, int32_t step) { return ValueName{ v_partial, allreduce, shard, step }; };
	auto sum = [](uint8_t allreduce, int32_t step) { return ValueName{ v_sum, allreduce, 0, step }; };
	auto hidden = [](int g, int32_t step) { return ValueName{ v_hidden, 0, g, step }; };
	CHECK(walked() && k.bytes() == 0 && k.first_step() == INT32_MAX);
	for (int32_t s = 0; s < 4; s++) {
		k.put(partial(0, 0, s), of(10 + s));
		k.put(partial(0, 1, s), of(20 + s));
		k.put(partial(1, 1, s), of(30));
		k.put(hidden(0, s), of(40));
		k.put(hidden(1, s), of(50));	// the last stage's input to the head
	}
	k.put(partial(head_allreduce, 0, 1), of(60));	// this node's partial sum of the head
	CHECK(walked() && k.size() == 21 && k.first_step() == 0);
	k.put(hidden(0, 0), of(7));	// in place of the one it had
	CHECK(walked() && (*k.at(hidden(0, 0)).data).size() == 7);
	CHECK(!k.try_put(hidden(0, 0), of(9)).second && walked() && (*k.at(hidden(0, 0)).data).size() == 7);
	CHECK(k.try_put(sum(1, 0), of(70)).second && walked());
	CHECK((*k.take(hidden(1, 0)).data).size() == 50 && walked());
	k.drop(hidden(1, 0));	// none: nothing goes
	k.drop(partial(1, 1, 0));
	CHECK(walked() && k.size() == 20);
	// a sum that came takes the place of the other shard's partial sum
	Msg m = make_msg(MsgKind::value, 1, 0, 1, 1);
	m.data.assign(80, 2);
	k.came(sum(0, 1), std::move(m), 5, r, 0);
	CHECK(walked() && !k.has(partial(0, 1, 1)) && k.has(partial(0, 0, 1)) && k.has(sum(0, 1)));
	// all-reduce 0 of step 2 has its sum: the other shard's partial sum of it goes, and this shard's own of the others;
	// the head's stays
	k.allreduce_done(2, 0, 0, false);
	CHECK(walked() && !k.has(partial(0, 1, 2)) && k.has(partial(0, 0, 2)) && !k.has(partial(0, 0, 1)) &&
	      !k.has(partial(0, 0, 3)) && k.has(partial(1, 1, 3)) && k.has(partial(head_allreduce, 0, 1)));
	// every shard's progress at step 3, this node's done 1: what it made goes up to step 1 (retention_steps 2), what it took up
	// to step 1; the head's values of no KV cache stay
	k.drop_outside_retention(3, 1, 0, r, set);
	CHECK(walked() && !k.has(hidden(0, 1)) && !k.has(sum(1, 0)) && !k.has(partial(1, 1, 1)) && k.has(hidden(1, 1)) &&
	      k.first_step() == 1);
	k.drop_head_values(2, 0, r, set);	// the head's input up to step 2 goes; this node's partial sum of it stays
	CHECK(walked() && !k.has(hidden(1, 2)) && k.has(partial(head_allreduce, 0, 1)) && k.first_step() == 1);
	k.drop_head_values(3, 0, r, set);
	CHECK(walked() && !k.has(partial(head_allreduce, 0, 1)) && k.first_step() == 2);
	k.put(hidden(1, 7), of(5));
	k.drop_values();	// the request is over
	CHECK(walked() && k.bytes() == 0 && k.first_step() == INT32_MAX);
}

// Retain: a value is the request's, of no shard. A node that leaves its shard keeps what it made there, its record says
// the stage of it, and it tells its record to the nodes of that stage and of the next, which may pull it; retention
// lets it go on a node that is not ready too. Of four stages of two shards (node x on shard x mod 8), node 8 makes step 0
// on shard 0 (stage 0), then is assigned to shard 4 (stage 2, whose neighbours are stages 1 to 3) and loads it.
TEST(values_retained_off_shard)
{
	Layout layout = ring_layout(4, 2, 16, 2);
	Settings set = settings_for_tests();
	set.retention_chunks = 1;
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	for (int x = 0; x < layout.N; x++) {	// every other node ready on its home shard
		if (x == 8)
			continue;
		NodeRecord r;
		r.shard = layout.home(x);
		r.ready = true;
		r.version = 1u << 20;
		r.counter = 1;
		n.message(++t, record_msg(r, x));
	}
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(++t, request_msg(q, make_attempt(1, -1), 16));
	const NodeRequest &c = n.requests().at(1).request;
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	Msg p = make_msg(MsgKind::value, 1, 0, 0, 1);
	name_value(p.h, ValueName{ v_partial, 0, 1, 0 });
	p.h.attempt = make_attempt(1, -1);
	p.h.src = 9;
	p.data = { 4 };
	n.message(++t, std::move(p));
	io.give_sums(n, ++t);
	step_done(n, ++t, 1, c.kv_cache().version(), 0, { 1, 2, 3 });
	const ValueName h0{ v_hidden, 0, 0, 0 }, s0{ v_sum, 0, 0, 0 };
	auto stages = [&] { return n.own_record().record(false).requests.at(0).retained_stages; };
	auto told = [&](int x) {
		const std::vector<int> nb = n.own_record().neighbours();
		return std::find(nb.begin(), nb.end(), x) != nb.end();
	};
	CHECK(c.kv_cache().done() == 0 && c.values().has(h0) && c.values().has(s0) && stages() == std::vector<int32_t>{ 0 });
	// its shard's neighbours: stage 0, every shard of stage 1, the last stage's of its rank (also the partner)
	CHECK(told(0) && told(1) && told(9) && told(2) && told(11) && told(6) && !told(4) && !told(13) && !told(7));
	// assigned to shard 4 (node 0 stays on shard 0, as far on): it loads it, its KV cache gone; what it made stays, its
	// record says so, and goes to every node of stages 0 and 1 besides its neighbours (stages 1 to 3)
	n.message(++t, assign_msg(4, n.assignment().version(), 16, { NodeProgress{ 1, 0, make_attempt(1, -1), 0 } }));
	CHECK(n.assignment().shard() == 4 && !n.assignment().ready() && !c.kv_cache().held());
	CHECK(c.values().has(h0) && c.values().has(s0) && stages() == std::vector<int32_t>{ 0 });
	for (int x = 0; x < layout.N; x++)
		CHECK(x == 8 || told(x));
	// every shard's progress past step 0 by a chunk (retention_chunks 1), as a poll tells: they go, on a node not ready
	Msg pm = make_msg(MsgKind::poll, 1, 0, 0, 0);
	pm.h.attempt = make_attempt(1, -1);
	pm.h.src = 16;
	encode(pm, PollMsg{ 1, -1, 1, -1, false, false, false, PollData{} });
	n.message(++t, std::move(pm));
	n.tick(++t);
	CHECK(!n.assignment().ready() && !c.values().has(h0) && !c.values().has(s0) && stages().empty() && !told(0) && !told(9) && told(2));
	CHECK(!io.logged("WRONG"));
}

// Retain: retention is kept every tick, not only when the lowest progress moves. Node 4 (shard 0) has done step 0; the
// coordinator tells every shard's progress at step 5 (retention_steps 2); then shard 1's partial sum of step 1 comes, which this
// node takes (its next step's all-reduce) though it is outside retention: it goes at the next tick, the lowest progress
// told the same, as the integrated model's Retains lets no value outside retention stay.
TEST(low_watermark_each_tick)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.retention_steps = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	uint64_t t = 2 * S;
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t a = make_attempt(1, -1);
	n.message(++t, request_msg(q, a, 8));
	const NodeRequest &c = n.requests().at(1).request;
	auto partial = [&](int32_t step) {	// shard 1's, of the step's first all-reduce
		Msg p = make_msg(MsgKind::value, 1, 0, step, 1);
		name_value(p.h, ValueName{ v_partial, 0, 1, step });
		p.h.attempt = a;
		p.h.src = 5;
		p.data = { 4 };
		n.message(++t, std::move(p));
	};
	n.partial_out(++t, n.assignment().load_epoch(), 1, c.kv_cache().version(), 0, 0, { 3 });
	partial(0);
	io.give_sums(n, ++t);
	step_done(n, ++t, 1, c.kv_cache().version(), 0, { 1, 2, 3 });
	CHECK(c.kv_cache().done() == 0 && !c.computing().on());
	Msg pm = make_msg(MsgKind::poll, 1, 0, 0, 0);
	pm.h.attempt = a;
	pm.h.src = 8;
	encode(pm, PollMsg{ 1, -1, 5, -1, false, false, false, PollData{} });
	n.message(++t, std::move(pm));
	n.tick(++t);
	const ValueName p1{ v_partial, 0, 1, 1 };
	partial(1);
	CHECK(c.heard.peers.low_watermark() == 5 && c.values().has(p1));
	n.tick(++t);
	CHECK(!c.values().has(p1));		// step 1 <= 5 - retention_steps: outside retention
	CHECK(!io.logged("WRONG"));
}

// The generated tokens it holds in order from the first (tokens_held, which every record says): the run from the
// prompt's last step, kept as tokens come in any order at the one way in (set_token), read in one lookup; a gap ends it
TEST(tokens_held_runs)
{
	ValueStore v;
	const int32_t M = 3;	// the prompt's steps: the first generated token is step 2's
	auto set = [&](int32_t step) { v.set_token(step, 10 * step, 0, false, 1, 1); };
	CHECK(v.tokens_held(M) == 0);
	set(4);			// steps 4 and 5 first: step 2's missing
	set(5);
	CHECK(v.tokens_held(M) == 0);
	set(2);
	CHECK(v.tokens_held(M) == 1);
	set(3);			// the two runs joined
	CHECK(v.tokens_held(M) == 4 && v.tokens_in_order(M) == (std::vector<int32_t>{ 20, 30, 40, 50 }));
	set(3);			// again: as it was
	CHECK(v.tokens_held(M) == 4);
	set(1);			// a step before: the run from step 2 as it was, longer from step 1
	CHECK(v.tokens_held(M) == 4 && v.tokens_held(2) == 5);
	set(7);			// after a gap
	CHECK(v.tokens_held(M) == 4);
	set(6);
	CHECK(v.tokens_held(M) == 6 && v.tokens_held(0) == 0);
}
