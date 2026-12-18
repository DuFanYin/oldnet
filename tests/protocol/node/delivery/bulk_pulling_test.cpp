// Tests of pulling a checkpoint or a whole state at the node's pace (protocol/node/delivery/bulk_pulling.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

// Get, and whom it is asked of: a checkpoint pulled is asked of one giver at a time, by ask_order: the one on the shard
// (it took it) first; one that says it has not it has the next asked at once; one that says nothing, one more at the
// next pull; every giver that said it has not: a dead end, as when all were asked at once. With no giver there, every
// giver is asked.
void test_checkpoint_asked()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// home shard 0; the givers of shard 0's: 0 on it, 3 and 7 that store it (on shard 3)
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);	// an attempt from step 6, whose checkpoint node 4 has not
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	encode(p, PollMsg{ 1, -1, 6, -1, false, {} });
	n.message(2 * S, std::move(p));
	const NodeRequest &c = n.requests().at(1);
	CHECK(fetching(n, c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<ValueName> &no = {}) {	// x's record (and its "no")
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
		Msg m = make_msg((uint16_t)K_RECORD, no.empty() ? 0 : 1, 0, 0, 0);
		m.h.flags = no.empty() ? REC_PERIODIC : REC_NO;
		m.h.attempt = a;
		m.h.src = x;
		m.data = record_data(r, no);
		n.message(t, std::move(m));
	};
	tell(2 * S + 1, 0, 0);
	tell(2 * S + 1, 3, 3);
	tell(2 * S + 1, 7, 3);
	const ValueName x6{ V_CHECKPOINT, 0, 0, 6 };
	std::vector<ValueName> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_PULL && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				to.insert(x);
		io.out.clear();
		return to;
	};
	uint64_t t = 2 * S + 1;
	std::set<int> first;
	for (; t < 4 * S && first.empty(); t += n.tick_ns()) {
		n.tick(t);
		first = asked();
	}
	CHECK(first == (std::set<int>{ 0 }));	// the one on shard 0 alone
	tell(t, 0, 0, { x6 });			// it has not: the next, 3 (7 pushes shard 3's output, by the records)
	std::set<int> next;
	for (uint64_t t2 = t; t2 <= t + 2 * n.tick_ns(); t2 += n.tick_ns()) {
		n.tick(t2);
		const std::set<int> s2 = asked();
		next.insert(s2.begin(), s2.end());
	}
	CHECK(next == (std::set<int>{ 3 }));
	t += 2 * n.tick_ns();
	std::set<int> later;			// 3 says nothing: at the next pull, 3 again and 7
	for (; t < 5 * S && later.size() < 2; t += n.tick_ns()) {
		n.tick(t);
		later = asked();
	}
	CHECK(later == (std::set<int>{ 3, 7 }));
	tell(t, 3, 3, { x6 });
	tell(t, 7, 3, { x6 });
	bool dead = false;
	for (; t < 7 * S && !dead; t += n.tick_ns()) {
		n.tick(t);
		if (t % S < n.tick_ns())	// their records go on, as each period
			for (int x : { 0, 3, 7 })
				tell(t, x, x == 0 ? 0 : 3);
		dead = c.wait.stuck();
	}
	CHECK(dead && !n.own_record().said_usable(c) && io.logged("a dead end"));
	// no giver there (none heard): every giver asked, as before
	FakeIo io2;
	Node n2(lay, default_link, set, 4, io2, io2);
	n2.start(1 * S, 1, lay.stores[4]);
	n2.loaded(1 * S + 1, n2.membership().load_epoch(), true);
	Msg p2 = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p2.h.attempt = a;
	p2.h.src = 8;
	encode(p2, PollMsg{ 1, -1, 6, -1, false, {} });
	n2.message(2 * S, std::move(p2));
	std::set<int> all;
	for (t = 2 * S + 1; t < 4 * S && all.empty(); t += n2.tick_ns()) {
		n2.tick(t);
		for (const auto &[x, m] : io2.out)
			if (m.h.type == K_PULL && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				all.insert(x);
		io2.out.clear();
	}
	CHECK(all == (std::set<int>{ 0, 3, 7 }));
}

// Get: a giver that said the checkpoint is on its way, whose pieces then stopped coming, is asked again at the next
// pull, and no other giver with it. Once nothing asked has come of it for gone_ms, what came of it goes, and with it
// whom the checkpoint was pulled from (review_pieces), but not what that giver said: it has it coming. Node 4 pulls
// shard 0's checkpoint at step 6 of node 0 first, as in test_checkpoint_asked; node 0 says it is on its way and sends
// its first piece alone, its records going on.
void test_checkpoint_asked_again()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);
	Msg p = make_msg((uint16_t)K_POLL, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	encode(p, PollMsg{ 1, -1, 6, -1, false, {} });
	n.message(2 * S, std::move(p));
	const NodeRequest &c = n.requests().at(1);
	CHECK(fetching(n, c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<ValueName> &no = {}) {	// x's record (and its "no")
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
		Msg m = make_msg((uint16_t)K_RECORD, no.empty() ? 0 : 1, 0, 0, 0);
		m.h.flags = no.empty() ? REC_PERIODIC : REC_NO;
		m.h.attempt = a;
		m.h.src = x;
		m.data = record_data(r, no);
		n.message(t, std::move(m));
	};
	for (int x : { 0, 3, 7 })
		tell(2 * S + 1, x, x == 0 ? 0 : 3);
	const ValueName x6{ V_CHECKPOINT, 0, 0, 6 };
	std::vector<ValueName> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_PULL && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				to.insert(x);
		io.out.clear();
		return to;
	};
	uint64_t t = 2 * S + 1;
	std::set<int> first;
	for (; t < 4 * S && first.empty(); t += n.tick_ns()) {
		n.tick(t);
		first = asked();
	}
	CHECK(first == (std::set<int>{ 0 }));
	tell(t, 0, 0, { ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 6 } });
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	sv.blob = std::vector<char>(6000, 6);
	Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
	m.h.attempt = a;
	m.h.src = 0;
	m.h.to = 0;
	m.h.step = 6;
	m.data = pack_snapshot(sv);
	const std::vector<Msg> ps = pieces_of(std::move(m), default_link.datagram_max);
	n.message(t += MS, Msg(ps[0]));
	CHECK(ps.size() > 2 && c.values.coming(x6));
	bool dropped = false;
	std::set<int> again;
	for (; t < 9 * S && again.empty(); t += n.tick_ns()) {
		n.tick(t);
		if (t % S < n.tick_ns())	// their records go on, as each period
			for (int x : { 0, 3, 7 })
				tell(t, x, x == 0 ? 0 : 3);
		dropped = dropped || !c.values.coming(x6);
		const std::set<int> s = asked();
		if (dropped)
			again = s;
	}
	CHECK(dropped && again == (std::set<int>{ 0 }) && fetching(n, c));
}

// The whole state is asked of the nodes of the shard as a checkpoint is of its holders: one more each time (one whose
// record says it has a state of use first), those asked before again, twice as long after the last, up to a poll
// period; taking one, it starts over. Node 8 on shard 0, with nodes 0 and 4, with no state in an attempt from a step
// whose checkpoint it has not.
void test_state_asked_one_at_a_time()
{
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	CHECK(n.membership().shard() == 0);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t A = make_attempt(2, 2);	// an attempt from step 2, whose checkpoint the node has not: it pulls it too
	n.message(2 * S, request_msg(q, A, 12));
	NodeRequest &c = ProtocolTest::requests(n).at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int x, int32_t done, bool usable) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, A, done, usable } };
		n.message(t, record_msg(r, x));
	};
	told(2 * S + 10 * MS, 0, -1, false);
	told(2 * S + 20 * MS, 4, 3, true);	// node 4 has a usable state, node 0 none
	n.lost(2 * S + 30 * MS, n.membership().load_epoch(), 1, c.state.version());
	CHECK(!c.state.held());
	auto asked = [&]() {
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_STATE_REQ)
				to.insert(x);
		io.out.clear();
		return to;
	};
	io.out.clear();
	const uint64_t t0 = 2 * S + 100 * MS;
	n.tick(t0);
	CHECK(asked() == std::set<int>{ 4 });
	n.tick(t0 + 499 * MS);
	CHECK(asked().empty());
	n.tick(t0 + 500 * MS);
	CHECK(asked() == (std::set<int>{ 0, 4 }));
	n.tick(t0 + 1499 * MS);
	CHECK(asked().empty());
	n.tick(t0 + 1500 * MS);
	CHECK(asked() == (std::set<int>{ 0, 4 }));
	n.message(t0 + 1600 * MS, state_from(4, 0, A, 3, Snapshot{ 1, 7, 0, {} }));
	CHECK(c.state.held() && c.state.done() == 3 && c.transfer.tried().empty() && c.transfer.gap() == 0);
	// a new attempt: a state given in the one before is of no use (On its way forgets it), one asked for starts over
	c.transfer.gave(0, ValueName{ V_STATE, 0, 0, 3 });
	c.transfer.tries(4);
	ProtocolTest::gap(c.transfer) = S;
	n.message(t0 + 1700 * MS, request_msg(q, make_attempt(3, -1), 12));
	CHECK(c.attempt == make_attempt(3, -1) && c.transfer.given().empty() && c.transfer.tried().empty() && c.transfer.gap() == 0);
	CHECK(!io.logged("WRONG"));
}

// The whole state goes as a checkpoint goes (On its way): word from its giver that it is on its way holds the asker's
// asks to the shard's other nodes until then; its pieces are put together, what is lost of them pulled by piece from
// the giver; whole, it is taken, the state alone. Node 8 on shard 0, with nodes 0 and 4, with no state in an attempt
// from a step whose checkpoint it has not.
void test_state_in_pieces()
{
	Layout lay = ring_layout(2, 2, 12, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node n(lay, default_link, set, 8, io, io);
	n.start(1 * S, 1, lay.stores[8]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t A = make_attempt(2, 2);
	n.message(2 * S, request_msg(q, A, 12));
	const NodeRequest &c = n.requests().at(1);
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int x, int32_t done, bool usable) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, A, done, usable } };
		n.message(t, record_msg(r, x));
	};
	told(2 * S + 10 * MS, 0, -1, false);
	told(2 * S + 20 * MS, 4, 3, true);
	n.lost(2 * S + 30 * MS, n.membership().load_epoch(), 1, c.state.version());
	CHECK(!c.state.held());
	auto asked = [&]() {
		std::set<int> to;
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_STATE_REQ)
				to.insert(x);
		return to;
	};
	io.out.clear();
	uint64_t t = 2 * S + 100 * MS;
	n.tick(t);
	CHECK(asked() == std::set<int>{ 4 });
	// node 4: on its way, for 3 s more by its link (and quiet_ms): node 0 is not asked meanwhile
	Msg w = state_from(4, 0, A, 3, Snapshot{});
	w.data.clear();
	w.h.aux = 3001;
	n.message(t + 10 * MS, std::move(w));
	CHECK(c.transfer.coming_from() == 4 && c.transfer.coming_step() == 3 && c.transfer.coming(c, n.membership().facts()));
	io.out.clear();
	for (uint64_t d : { 500, 1500, 2500 })
		n.tick(t + d * MS);
	CHECK(asked().empty());
	// its pieces, three of a datagram: the second lost, known so once the third came (the giver sends in order),
	// and pulled at once by piece from node 4 alone
	Snapshot st{ 1, 7, 4, std::vector<char>(2 * default_link.datagram_max + 10, 7) };
	std::vector<Msg> ps = pieces_of(state_from(4, 0, A, 3, st), (size_t)default_link.datagram_max);
	CHECK(ps.size() == 3);
	const ValueName z1{ V_STATE, 0, 0, 3 };
	t += 2600 * MS;
	n.message(t, Msg(ps[0]));
	n.message(t + MS, Msg(ps[2]));
	CHECK(!c.state.held() && c.values.coming(z1) && c.transfer.coming(c, n.membership().facts()));
	int pulled = 0, others = 0;
	for (const auto &[x, m] : io.out) {
		std::vector<PullItem> ws;
		if (m.h.type != K_PULL || !read_pull(m, ws))
			continue;
		const bool it = ws.size() == 1 && ws[0].name == z1 && ws[0].how == WANT_THESE && ws[0].wants(1) &&
				!ws[0].wants(0) && !ws[0].wants(2);
		pulled += x == 4 && it;
		others += x != 4 && it;
	}
	CHECK(pulled == 1 && others == 0);
	// node 4 says it is on its way (the pull's answer, NAME_COMING): waited for
	NodeRecord r4;
	r4.shard = 0;
	r4.ready = true;
	r4.version = 1u << 20;
	r4.counter = ++counter;
	r4.requests = { RequestStatus{ 1, A, 3, true } };
	Msg no = record_msg(r4, 4, REC_NO);
	no.h.req_id = 1;
	no.h.attempt = A;
	no.h.aux = 101;
	no.data = record_data(r4, { ValueName{ (uint8_t)(V_STATE | NAME_COMING), 0, 0, 3 } });
	n.message(t + 2 * MS, std::move(no));
	CHECK(c.values.reply(z1, 4) == COMING);
	// whole: taken, the state alone
	n.message(t + 50 * MS, Msg(ps[1]));
	CHECK(c.state.held() && c.state.done() == 3 && c.state.n_past() == 4 && io.restores == 1 && !c.values.coming(z1));
	CHECK(io.blobs.size() == 1 && io.blobs[0] == st.blob && c.transfer.coming_from() < 0 && !c.transfer.coming(c, n.membership().facts()));
	// a state of a step not farther on than its own goes, what came of it too
	ps = pieces_of(state_from(0, 0, A, 2, st), (size_t)default_link.datagram_max);
	n.message(t + 70 * MS, Msg(ps[0]));
	CHECK(!c.values.coming(ValueName{ V_STATE, 0, 0, 2 }) && c.state.done() == 3 && io.restores == 1);
	CHECK(!io.logged("WRONG"));
}

// A checkpoint goes in pieces as a value does (pieces.h), behind everything else its node sends (On its way): unasked,
// the pusher's first pieces (a millisecond of its link) wait while its link up is busy, as it reckons, and go a
// millisecond of them at a time once it is free, the node asking to be woken then (NodeNetwork::wake_at); a message sent
// meanwhile goes at once. Pulled while they wait, it says the checkpoint is on its way and for how long, and does not
// read it. A node that stores the shard puts the pieces together under the checkpoint's name, of one node's copy
// (another node's pieces are not taken), and asks the rest of that node alone, at its own pace: never more asked and
// not come than its window, a piece known lost (one asked after it came) asked again first, those lost at the end
// once nothing came for quiet_ms and a trip. The giver sends the pieces asked from its bytes, reading nothing.
void test_checkpoint_pieces()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	set.checkpoint_every = 2;
	FakeIo io;
	Node n(lay, default_link, set, 4, io, io);	// shard 0 (stage 0); the storers of shard 0 off it: 3 and 7
	n.start(1 * S, 1, lay.stores[4]);
	n.loaded(1 * S + 1, n.membership().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	NodeRecord r0;
	r0.shard = 0;
	r0.ready = true;
	r0.version = 1u << 20;
	n.message(2 * S, record_msg(r0, 0));	// node 0 is on shard 0: no storer off it
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	const NodeRequest &c = n.requests().at(1);
	const uint64_t t = 2 * S + 1;
	StepResult d;
	d.hidden = { 1 };
	n.done(t, n.membership().load_epoch(), 1, c.state.version(), 0, std::move(d));	// step 0: a checkpoint step
	CHECK(io.snapshots == 1 && c.state.saving() == 0);
	io.out.clear();
	ProtocolTest::transport(n).up.set_free_at(t + 5 * MS);		// its link up busy, as it reckons, for 5 ms more
	n.snapshot_ready(t, n.membership().load_epoch(), 1, c.state.version(), c.state.n_past(), std::vector<char>(60000, 7));
	auto pieces = [&](int to) {	// the checkpoint's pieces sent to node `to`, by index
		std::vector<int> v;
		for (const auto &[x, m] : io.out)
			if (x == to && m.h.type == K_CHECKPOINT && m.h.to == 0 && m.h.step == 0 && m.h.part)
				v.push_back((int)(m.h.part & 0xffff));
		return v;
	};
	const int b = n.link.burst_pieces();
	const int count = io.flash.count({ 1, 0, 0 }) ? (int)pieces_in(io.flash.at({ 1, 0, 0 }).size(), default_link.datagram_max) : 0;
	CHECK(b > 6 && count > 4 * b && n.transport().up.queued().size() == (size_t)b && pieces(3).empty() && pieces(7).empty() &&
	      io.wakes == std::vector<uint64_t>{ t + 5 * MS } && n.counts().checkpoints_pushed == 1);	// to node 3 first
	// pulled meanwhile (by node 3, to which they go): on its way, until its last piece to 3 has left: 5 ms, and its
	// pieces behind those before them
	const ValueName x0{ V_CHECKPOINT, 0, 0, 0 };
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = ask_data({ x0 });
		n.message(t + 1, std::move(m));
	}
	NodeRecord r;
	std::vector<ValueName> names;
	const uint64_t until = t + 5 * MS + (uint64_t)b * n.link.ns(default_link.datagram_max);
	CHECK(io.reads.empty() && io.out.size() == 1 && io.out[0].first == 3 && why_of(io.out[0].second) == REC_NO &&
	      read_record(io.out[0].second, r, names) && names == (std::vector<ValueName>{ ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 0 } }) &&
	      io.out[0].second.h.aux == (int32_t)((until - t - 1) / MS + 1));
	ProtocolTest::record_exchange(n).tell(REC_PERIODIC, { 5 });	// what it sends meanwhile goes at once, ahead of the pieces
	CHECK(io.out.size() == 2 && io.out[1].first == 5 && io.out[1].second.h.type == K_RECORD && pieces(3).empty());
	const uint64_t free1 = n.transport().up.free_at();
	n.woken(free1);		// the link free: a millisecond of the pieces, to 3 first
	const std::vector<int> first = pieces(3);
	CHECK(!first.empty() && (int)first.size() <= b && first[0] == 0 && n.transport().up.free_at() - free1 <= MS + n.link.ns(default_link.datagram_max) &&
	      (n.transport().up.queued().empty() || io.wakes.back() == n.transport().up.free_at()));	// more waiting: woken once the link is free again
	for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
		n.woken(n.transport().up.free_at());
	const std::vector<int> all3 = pieces(3), all7 = pieces(7);
	CHECK(n.transport().up.queued().empty() && (int)all3.size() == b && (int)all7.size() == b);	// node 7's begun once node 3's had left
	for (int i = 0; i < b; i++)
		CHECK(all3[i] == i);
	// node 3 stores shard 0: it puts the pieces together, the rest asked of node 4
	std::vector<Msg> to3;
	for (const auto &[x, m] : io.out)
		if (x == 3 && m.h.type == K_CHECKPOINT)
			to3.push_back(m);
	auto storer = [&](FakeIo &o) {
		auto s = std::make_unique<Node>(lay, default_link, set, 3, o, o);
		s->start(1 * S, 1, lay.stores[3]);
		s->loaded(1 * S + 1, s->membership().load_epoch(), true);
		return s;
	};
	auto asks = [&](FakeIo &o, std::vector<int> *to = nullptr) {	// the pulls of x0 it sent since the last look
		std::vector<Msg> out;
		for (const auto &[x, m] : o.out) {
			std::vector<PullItem> ws;
			if (m.h.type == K_PULL && read_pull(m, ws) && ws.size() == 1 && ws[0].name == x0 && ws[0].how == WANT_THESE) {
				out.push_back(m);
				if (to)
					to->push_back(x);
			}
		}
		o.out.clear();
		return out;
	};
	auto wanted = [&](const Msg &m) {
		std::vector<PullItem> ws;
		std::vector<int> v;
		if (read_pull(m, ws))
			for (int i = 0; i < ws[0].count; i++)
				if (ws[0].wants(i))
					v.push_back(i);
		return v;
	};
	FakeIo io3;
	auto s = storer(io3);
	uint64_t t3 = 3 * S;
	int most = 0;		// the most pieces it had asked and not come
	auto in = [&](Node &x, const Msg &m) {
		x.message(t3 += 1000, Msg(m));
		if (x.requests().count(1) && x.requests().at(1).values.coming(x0))
			most = std::max(most, x.requests().at(1).values.coming_of(x0)->asked.waiting);
	};
	for (int i = 0; i < b; i++)	// piece 5 lost on the way
		if (i != 5)
			in(*s, to3[i]);
	std::vector<int> dst;
	std::vector<Msg> a = asks(io3, &dst);
	const int window = s->down().window(s->down().trip_of(4));
	CHECK(s->requests().at(1).values.coming(x0) && !a.empty() && dst == std::vector<int>(a.size(), 4) && wanted(a[0]).front() == b &&
	      window > b && most <= window);
	Msg other = to3[b - 1];	// the same piece of node 0's copy: not taken
	other.h.src = 0;
	other.h.part = (other.h.part & 0xffff0000u) | (uint32_t)(b + 3);
	in(*s, other);
	CHECK(!s->requests().at(1).values.coming_of(x0)->has(b + 3) && s->counts().pieces_wrong == 1);
	// node 4 answers each ask, from its bytes; node 3 asks on as they come, piece 5 first again, until it has it
	io.out.clear();
	std::vector<int> fives;
	for (int round = 0; round < 1000 && !a.empty(); round++) {
		std::vector<Msg> next;
		for (const Msg &m : a) {
			const std::vector<int> w = wanted(m);
			fives.push_back((int)std::count(w.begin(), w.end(), 5));
			n.message(t3, Msg(m));
			for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
				n.woken(std::max(n.transport().up.free_at(), t3));
			for (const auto &[x, p] : io.out)
				if (x == 3 && p.h.type == K_CHECKPOINT)
					in(*s, p);
			io.out.clear();
			for (const Msg &k : asks(io3))
				next.push_back(k);
		}
		a = std::move(next);
	}
	CHECK(!s->requests().at(1).values.coming(x0) && s->checkpoints().holds(1, 0, 0) && io3.flash.at({ 1, 0, 0 }) == io.flash.at({ 1, 0, 0 }) &&
	      io.reads.empty() && most <= window && std::count(fives.begin(), fives.end(), 1) == 1 && fives[0] == 0 && s->counts().repaired == 1);
	// node 3's copy out (its last piece has left node 4); node 7's from the bytes that were here, none read
	CHECK(n.requests().at(1).replication.out() == 0 && n.counts().checkpoints_pushed == 2 && io.reads.empty());
	// The last pieces of an ask lost: asked again once nothing came for quiet_ms and a trip, those first
	{
		FakeIo io3b;
		auto s2 = storer(io3b);
		t3 = 4 * S;
		for (int i = 0; i < b; i++)
			in(*s2, to3[i]);
		std::vector<Msg> k = asks(io3b);
		CHECK(k.size() == 1);
		const std::vector<int> w = wanted(k[0]);
		n.message(t3, Msg(k[0]));
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), t3));
		std::vector<Msg> ps;
		for (const auto &[x, p] : io.out)
			if (x == 3 && p.h.type == K_CHECKPOINT)
				ps.push_back(p);
		io.out.clear();
		CHECK(ps.size() == w.size() && w.size() > 2);
		for (size_t i = 0; i + 2 < ps.size(); i++)
			in(*s2, ps[i]);
		std::vector<Msg> more = asks(io3b);	// asked on as they came: not the two lost
		const uint64_t last = t3, due = last + ms_ns(set.quiet_ms) + s2->down().trip_of(4);
		for (uint64_t u = last + s2->tick_ns(); u < due; u += s2->tick_ns())
			s2->tick(u);
		CHECK(asks(io3b).empty());
		s2->tick(due);
		std::vector<Msg> again = asks(io3b);
		CHECK(!again.empty() && wanted(again[0])[0] == w[w.size() - 2] && wanted(again[0])[1] == w[w.size() - 1]);
	}
	// Node 4 not answering (its answers behind what crosses the network before them): what came is kept. Taken
	// for lost after quiet_ms and a trip from the last piece, then asked again each ask_after_ms, not each quiet_ms;
	// what came goes once node 4, there (heard from: here a piece it has, again), has sent no piece missing for gone_ms
	{
		FakeIo io3c;
		auto s3 = storer(io3c);
		uint64_t u = 5 * S;
		for (int i = 0; i < b; i++)
			if (i != 5)
				s3->message(u += 1000, Msg(to3[i]));
		const uint64_t last = u;
		auto pulls = [&] { return (int)asks(io3c).size(); };
		CHECK(pulls() >= 1);
		const uint64_t quiet = ms_ns(set.quiet_ms) + s3->down().trip_of(4), wait = ms_ns(set.ask_after_ms), gone = ms_ns(set.gone_ms);
		uint64_t t1 = 0;
		int lost = 0;
		for (u = last + s3->tick_ns(); u < last + quiet + 2 * s3->tick_ns() && !lost; u += s3->tick_ns()) {
			s3->tick(u);
			if ((lost = pulls()))
				t1 = u;
		}
		CHECK(lost == 1 && t1 >= last + quiet);
		auto heard = [&](uint64_t at) {	// node 4 there
			if ((at - last) % (100 * MS) < s3->tick_ns())
				s3->message(at, Msg(to3[0]));
		};
		int early = 0, again = 0;
		bool kept = true;
		for (u = t1 + s3->tick_ns(); u < last + gone - MS; u += s3->tick_ns()) {
			heard(u);
			s3->tick(u);
			(u < t1 + wait ? early : again) += pulls();
			kept = kept && s3->requests().at(1).values.coming(x0);
		}
		const int most_again = (int)((last + gone - MS - t1) / wait);
		CHECK(early == 0 && again >= most_again - 1 && again <= most_again && kept && s3->contacts().there(4, s3->clock().now()));
		for (; u < last + gone + wait && s3->requests().at(1).values.coming(x0); u += s3->tick_ns()) {
			heard(u);
			s3->tick(u);
		}
		CHECK(!s3->requests().at(1).values.coming(x0) && u > last + gone && u <= last + gone + 2 * s3->tick_ns() && s3->contacts().there(4, s3->clock().now()));
	}
	// One it takes no more, no piece of it coming since (here: it came to hold that checkpoint another way): what came
	// of it goes, nothing more of it is asked
	{
		FakeIo io3d;
		auto s4 = storer(io3d);
		uint64_t u = 6 * S;
		for (int i = 0; i < b; i++)
			if (i != 5)
				s4->message(u += 1000, Msg(to3[i]));
		CHECK(s4->requests().at(1).values.coming(x0) && s4->state_chain().keeps_checkpoint(s4->requests().at(1), 0, 0));
		ProtocolTest::checkpoints(*s4).keep(1, 0, 0, io.flash.at({ 1, 0, 0 }));
		io3d.out.clear();
		s4->tick(u += ms_ns(set.quiet_ms) + MS);
		int pulls = 0;
		for (const auto &[x, m] : io3d.out)
			pulls += m.h.type == K_PULL;
		CHECK(!s4->state_chain().keeps_checkpoint(s4->requests().at(1), 0, 0) && !s4->requests().at(1).values.coming(x0) && pulls == 0);
	}
	auto relayed = [](int src, int pos, const Msg &m) {	// m passed on by node src to node pos
		Msg w = make_msg((uint16_t)K_RELAY, 0, 0, 0, 0);
		w.h.src = src;
		w.h.pos = pos;
		w.data = pack_inner(m);
		return w;
	};
	auto answers = [&](int *through, int *straight) {	// node 4's pieces to node 3 since the last look
		std::set<int> via;
		*straight = 0;
		for (const auto &[x, m] : io.out) {
			Msg inner;
			if (m.h.type == K_RELAY && m.h.pos == 3 && relay_unwrap(m, inner) && inner.h.type == K_CHECKPOINT && inner.h.part) {
				via.insert(x);
				through[0]++;
			} else if (x == 3 && m.h.type == K_CHECKPOINT && m.h.part)
				(*straight)++;
		}
		io.out.clear();
		through[1] = via.size() == 1 ? *via.begin() : via.empty() ? -1 : -2;
	};
	// Its pieces passed on by node 1 (node 4's datagrams to node 3 do not come straight): the rest asked the way they
	// come, through node 1 alone, one copy of each ask; node 4 answers it back through node 1, nothing straight
	{
		FakeIo io3e;
		auto s5 = storer(io3e);
		uint64_t u = 8 * S;
		for (int i = 0; i < b; i++)
			s5->message(u += 1000, relayed(1, 3, to3[i]));
		std::vector<Msg> via1;
		int other = 0;
		for (const auto &[x, m] : io3e.out) {
			Msg inner;
			if (x == 1 && m.h.type == K_RELAY && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == K_PULL)
				via1.push_back(inner);
			else
				other += m.h.type == K_PULL || m.h.type == K_RELAY;
		}
		CHECK(via1.size() == 1 && other == 0 && wanted(via1[0]).front() == b);
		io.out.clear();
		n.message(u += 1000, relayed(1, 4, via1[0]));
		io.give_reads(n, u);	// its bytes read again, if they are no longer kept
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), u));
		int through[2] = { 0, -1 }, straight = 0;
		answers(through, &straight);
		CHECK(through[0] == (int)wanted(via1[0]).size() && through[1] == 1 && straight == 0);
	}
	// Asked straight by node 3, which says it does not hear node 4 (direct_both_ways): node 4 answers straight and through
	// one other node too, as it does a value, not through every node a question to node 3 would go through
	{
		set.direct_both_ways = true;
		FakeIo io3f;
		auto s6 = storer(io3f);
		uint64_t u = 9 * S;
		for (int i = 0; i < b; i++)
			s6->message(u += 1000, Msg(to3[i]));
		std::vector<Msg> k = asks(io3f);
		CHECK(k.size() == 1);
		for (int x : { 0, 2, 5, 6 }) {	// nodes node 4 hears: a question to node 3 would go through four nodes
			NodeRecord rx = r0;
			rx.shard = lay.home(x);
			n.message(u += 1000, record_msg(rx, x));
		}
		CHECK(ProtocolTest::transport(n).relays(3, set.relays).size() == 4);
		Msg m = k[0];
		m.h.flags = (uint16_t)(m.h.flags & ~HEARD);	// node 3 does not hear node 4
		io.out.clear();
		n.message(u += 1000, std::move(m));
		io.give_reads(n, u);
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), u));
		int through[2] = { 0, -1 }, straight = 0;
		answers(through, &straight);
		CHECK(straight == (int)wanted(k[0]).size() && through[0] == straight && through[1] >= 0);
		set.direct_both_ways = false;
	}
	// Node 4's link up busy for long (what it sends first, its values, goes first): what node 3 asks waits there.
	// Asked again, it is not queued again, and node 3 is told it is coming and for how long (NAME_COMING); node 3
	// keeps what came, asks nothing more of it before then, and takes node 4 for gone only gone_ms after that
	{
		for (int i = 0; i < 100 && !n.transport().up.queued().empty(); i++)
			n.woken(std::max(n.transport().up.free_at(), 11 * S));
		FakeIo io3g;
		auto s7 = storer(io3g);
		uint64_t u = 12 * S;
		for (int i = 0; i < b; i++)
			s7->message(u += 1000, Msg(to3[i]));
		std::vector<Msg> k = asks(io3g);
		CHECK(k.size() == 1);
		io.out.clear();
		ProtocolTest::transport(n).up.set_free_at(u + 20 * S);
		const size_t before = n.transport().up.queued().size();
		n.message(u += 1000, Msg(k[0]));
		const size_t queued = n.transport().up.queued().size() - before;
		CHECK(queued == wanted(k[0]).size() && io.out.empty());	// they come: nothing said
		n.message(u += 1000, Msg(k[0]));	// asked again
		NodeRecord r;
		std::vector<ValueName> names;
		CHECK(n.transport().up.queued().size() == before + queued && io.out.size() == 1 && io.out[0].first == 3 &&
		      why_of(io.out[0].second) == REC_NO && read_record(io.out[0].second, r, names) &&
		      names == (std::vector<ValueName>{ ValueName{ (uint8_t)(V_CHECKPOINT | NAME_COMING), 0, 0, 0 } }) &&
		      io.out[0].second.h.aux >= 20000);
		const uint64_t told = u + (uint64_t)(io.out[0].second.h.aux - 1) * MS;
		s7->message(u += 1000, Msg(io.out[0].second));
		CHECK(s7->requests().at(1).values.coming_of(x0)->asked.told >= told);
		const uint64_t gone = ms_ns(set.gone_ms);
		uint64_t heard_t = u;
		int early = 0;
		for (u += s7->tick_ns(); u < told + gone - MS; u += s7->tick_ns()) {
			if (u - heard_t >= 100 * MS) {	// node 4 there
				s7->message(u, Msg(to3[0]));
				heard_t = u;
			}
			s7->tick(u);
			if (u < told)
				early += (int)asks(io3g).size();
			if (!s7->requests().at(1).values.coming(x0))
				break;
		}
		CHECK(early == 0 && s7->requests().at(1).values.coming(x0) && s7->contacts().there(4, s7->clock().now()));
		for (; u < told + gone + 2 * ms_ns(set.quiet_ms) + S && s7->requests().at(1).values.coming(x0); u += s7->tick_ns()) {
			if (u - heard_t >= 100 * MS) {
				s7->message(u, Msg(to3[0]));
				heard_t = u;
			}
			s7->tick(u);
		}
		CHECK(!s7->requests().at(1).values.coming(x0) && u >= told + gone);
	}
	CHECK(!io.logged("WRONG") && !io3.logged("WRONG"));
}
