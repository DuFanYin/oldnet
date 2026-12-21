// Tests of pulling a checkpoint or a KV cache at the node's pace (protocol/node/delivery/bulk_pulling.h).
#include <cstring>

#include "tests/protocol/harness.h"

using namespace protocol;

// The attempt's start, and whom it is asked of: a checkpoint pulled is asked of one giver at a time, by ask_order: the one on the shard
// (it took it) first; one that says it has not it has the next asked at once; one that says nothing, one more at the
// next pull; every giver that said it has not: a lost value, as when all were asked at once. With no giver there, every
// giver is asked.
TEST(checkpoint_asked)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// home shard 0; the givers of shard 0's: 0 on it, 3 and 7 that store it (on shard 3)
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);	// an attempt from step 6, whose checkpoint node 4 has not
	Msg p = make_msg(MsgKind::poll, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	encode(p, PollMsg{ 1, -1, 6, -1, false, false, false, PollData{} });
	n.message(2 * S, std::move(p));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(fetching(n, c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<ValueName> &no = {}) {	// x's record (and its "no")
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
		Msg m = make_msg(MsgKind::record, no.empty() ? 0 : 1, 0, 0, 0);
		m.h.flags = no.empty() ? rec_told : rec_no;
		m.h.attempt = a;
		m.h.src = x;
		m.data = record_data(r, no);
		n.message(t, std::move(m));
	};
	tell(2 * S + 1, 0, 0);
	tell(2 * S + 1, 3, 3);
	tell(2 * S + 1, 7, 3);
	const ValueName x6{ v_checkpoint, 0, 0, 6 };
	std::vector<ValueName> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				to.insert(x);
		io.forget_sent();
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
		dead = c.wait().lost();
	}
	CHECK(dead && !node_can_progress(c, n.assignment().ready()) && io.logged("a lost value"));
	// no giver there (none heard): every giver asked, as before
	FakeIo io2;
	TestNode n2(layout, default_link, set, 4, io2);
	n2.start(1 * S, 1, layout.stores[4]);
	n2.loaded(1 * S + 1, n2.assignment().load_epoch(), true);
	Msg p2 = make_msg(MsgKind::poll, 1, 0, 0, 0);
	p2.h.attempt = a;
	p2.h.src = 8;
	encode(p2, PollMsg{ 1, -1, 6, -1, false, false, false, PollData{} });
	n2.message(2 * S, std::move(p2));
	std::set<int> all;
	for (t = 2 * S + 1; t < 4 * S && all.empty(); t += n2.tick_ns()) {
		n2.tick(t);
		for (const auto &[x, m] : io2.sent())
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				all.insert(x);
		io2.forget_sent();
	}
	CHECK(all == (std::set<int>{ 0, 3, 7 }));
}

// The attempt's start, a giver that gives as many checkpoints as it may (NotGiven, giving_most): an answer; the next
// giver is asked, and that one again only a poll period on. Every giver so: none is asked meanwhile. Node 4 pulls shard
// 0's checkpoint at step 6, as in checkpoint_asked: of 0 first, then 3, then 7
TEST(checkpoint_giving_most)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);
	Msg p = make_msg(MsgKind::poll, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	encode(p, PollMsg{ 1, -1, 6, -1, false, false, false, PollData{} });
	n.message(2 * S, std::move(p));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q) {
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
		Msg m = make_msg(MsgKind::record, 0, 0, 0, 0);
		m.h.flags = rec_told;
		m.h.attempt = a;
		m.h.src = x;
		m.data = record_data(r, {});
		n.message(t, std::move(m));
	};
	const ValueName x6{ v_checkpoint, 0, 0, 6 };
	auto full = [&](uint64_t t, int x) {
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		m.h.attempt = a;
		m.h.src = x;
		encode(m, NotGiven{ x6, giving_most });
		n.message(t, std::move(m));
	};
	std::vector<ValueName> names;
	auto asked = [&]() {
		std::set<int> to;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				to.insert(x);
		io.forget_sent();
		return to;
	};
	auto until_asked = [&](uint64_t &t, uint64_t end) {	// whom the first pull from t asks, by end
		std::set<int> to;
		for (; t < end && to.empty(); t += n.tick_ns()) {
			n.tick(t);
			to = asked();
		}
		return to;
	};
	for (int x : { 0, 3, 7 })
		tell(2 * S + 1, x, x == 0 ? 0 : 3);
	uint64_t t = 2 * S + 1;
	CHECK(until_asked(t, 4 * S) == (std::set<int>{ 0 }));
	const uint64_t t0 = t;
	full(t, 0);
	CHECK(until_asked(t, t + S / 2) == (std::set<int>{ 3 }));
	full(t, 3);
	CHECK(until_asked(t, t + S / 2) == (std::set<int>{ 7 }));
	full(t, 7);
	CHECK(until_asked(t, t0 + ms_ns(set.poll_ms) - n.tick_ns()).empty());	// every giver full: none
	CHECK(until_asked(t, t0 + 2 * ms_ns(set.poll_ms)).count(0) == 1);	// a poll period on: 0 again
}

// The attempt's start: a giver that said the checkpoint is in flight, whose pieces then stopped coming, is asked again at the next
// pull, and no other giver with it. Once nothing asked has come of it for failure_timeout_ms, what came of it goes, and with it
// whom the checkpoint was pulled from (review_pieces), but not what that giver said: it has it coming. Node 4 pulls
// shard 0's checkpoint at step 6 of node 0 first, as in checkpoint_asked; node 0 says it is in flight and sends
// its first piece alone, its records going on.
TEST(checkpoint_asked_again)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	const uint64_t a = make_attempt(2, 6);
	Msg p = make_msg(MsgKind::poll, 1, 0, 0, 0);
	p.h.attempt = a;
	p.h.src = 8;
	encode(p, PollMsg{ 1, -1, 6, -1, false, false, false, PollData{} });
	n.message(2 * S, std::move(p));
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	CHECK(fetching(n, c));
	uint64_t counter = 0;
	auto tell = [&](uint64_t t, int x, int32_t q, const std::vector<ValueName> &no = {}) {	// x's record (and its "no")
		NodeRecord r;
		r.shard = q;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, a, 6, true } };
		Msg m = make_msg(MsgKind::record, no.empty() ? 0 : 1, 0, 0, 0);
		m.h.flags = no.empty() ? rec_told : rec_no;
		m.h.attempt = a;
		m.h.src = x;
		m.data = record_data(r, no);
		n.message(t, std::move(m));
	};
	for (int x : { 0, 3, 7 })
		tell(2 * S + 1, x, x == 0 ? 0 : 3);
	const ValueName x6{ v_checkpoint, 0, 0, 6 };
	std::vector<ValueName> names;
	auto asked = [&]() {		// whom it asked for the checkpoint since the last look
		std::set<int> to;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::pull && pulled_names(m, names) && names == std::vector<ValueName>{ x6 })
				to.insert(x);
		io.forget_sent();
		return to;
	};
	uint64_t t = 2 * S + 1;
	std::set<int> first;
	for (; t < 4 * S && first.empty(); t += n.tick_ns()) {
		n.tick(t);
		first = asked();
	}
	CHECK(first == (std::set<int>{ 0 }));
	tell(t, 0, 0, { ValueName{ (uint8_t)(v_checkpoint | name_in_flight), 0, 0, 6 } });
	Snapshot sv;
	sv.M = 1;
	sv.last = 7;
	sv.n_past = 26;
	sv.blob = std::vector<char>(6000, 6);
	Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
	m.h.attempt = a;
	m.h.src = 0;
	m.h.to = 0;
	m.h.step = 6;
	m.data = pack_snapshot(sv);
	const std::vector<Msg> ps = datagrams(m, default_link.piece_max());
	n.message(t += ns_per_ms, Msg(ps[0]));
	CHECK(ps.size() > 2 && d.receiving.incoming(x6));
	bool dropped = false;
	std::set<int> again;
	for (; t < 9 * S && again.empty(); t += n.tick_ns()) {
		n.tick(t);
		if (t % S < n.tick_ns())	// their records go on, as each period
			for (int x : { 0, 3, 7 })
				tell(t, x, x == 0 ? 0 : 3);
		dropped = dropped || !d.receiving.incoming(x6);
		const std::set<int> s = asked();
		if (dropped)
			again = s;
	}
	CHECK(dropped && again == (std::set<int>{ 0 }) && fetching(n, c));
}

// The KV cache is asked of the nodes of the shard as a checkpoint is of its locations: one more each time (one whose
// record says it has a KV cache of use first), those asked before again, twice as long after the last, up to a poll
// period; taking one, it starts over. Node 8 on shard 0, with nodes 0 and 4, with no KV cache in an attempt from a step
// whose checkpoint it has not.
TEST(kv_cache_asked_one_at_a_time)
{
	Layout layout = ring_layout(2, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().shard() == 0);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t A = make_attempt(2, 2);	// an attempt from step 2, whose checkpoint the node has not: it pulls it too
	n.message(2 * S, request_msg(q, A, 12));
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int x, int32_t done, bool can_progress) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, A, done, can_progress } };
		n.message(t, record_msg(r, x));
	};
	told(2 * S + 10 * ns_per_ms, 0, -1, false);
	told(2 * S + 20 * ns_per_ms, 4, 3, true);	// node 4 has a KV cache that can progress, node 0 none
	n.kv_cache_lost(2 * S + 30 * ns_per_ms, n.assignment().load_epoch(), 1, c.kv_cache().version());
	CHECK(!c.kv_cache().held());
	auto asked = [&]() {	// whom it asked for the KV cache, once the link up has taken all
		io.settle();
		std::set<int> to;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::kv_cache_ask)
				to.insert(x);
		io.forget_sent();
		return to;
	};
	io.forget_sent();
	const uint64_t t0 = 2 * S + 100 * ns_per_ms;
	n.tick(t0);
	CHECK(asked() == std::set<int>{ 4 });
	n.tick(t0 + 499 * ns_per_ms);
	CHECK(asked().empty());
	n.tick(t0 + 500 * ns_per_ms);
	CHECK(asked() == (std::set<int>{ 0, 4 }));
	n.tick(t0 + 1499 * ns_per_ms);
	CHECK(asked().empty());
	n.tick(t0 + 1500 * ns_per_ms);
	CHECK(asked() == (std::set<int>{ 0, 4 }));
	n.message(t0 + 1600 * ns_per_ms, kv_cache_from(4, 0, A, 3, Snapshot{ 1, 7, 0, {} }));
	CHECK(c.kv_cache().held() && c.kv_cache().done() == 3 && d.transfer.tried().empty() && d.transfer.gap() == 0);
	// a new attempt: a KV cache given in the one before is of no use (In flight forgets it), one asked for starts over.
	// Node 0 asks for this node's KV cache and is given it; then the compute side loses it, and this node asks again
	Msg ask0 = make_msg(MsgKind::kv_cache_ask, 1, (uint32_t)no_step, 0, 0);
	ask0.h.attempt = A;
	ask0.h.src = 0;
	ask0.h.from = 0;
	n.message(t0 + 1610 * ns_per_ms, std::move(ask0));
	n.snapshot_ready(t0 + 1620 * ns_per_ms, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), { 9, 8 });
	n.kv_cache_lost(t0 + 1630 * ns_per_ms, n.assignment().load_epoch(), 1, c.kv_cache().version());
	io.forget_sent();
	n.tick(t0 + 1640 * ns_per_ms);
	CHECK(d.transfer.given_to(0) && asked() == std::set<int>{ 4 } && d.transfer.tried().count(4) && d.transfer.gap() > 0);
	n.message(t0 + 1700 * ns_per_ms, request_msg(q, make_attempt(3, -1), 12));
	CHECK(c.attempt() == make_attempt(3, -1) && !d.transfer.given_to(0) && d.transfer.tried().empty() && d.transfer.gap() == 0);
	CHECK(!io.logged("WRONG"));
}

// The KV cache goes as a checkpoint goes (In flight): word from its giver that it is in flight holds the asker's
// asks to the shard's other nodes until then; its pieces are put together, what is missing of them pulled by piece from
// the giver; whole, it is taken, the KV cache alone. Node 8 on shard 0, with nodes 0 and 4, with no KV cache in an attempt
// from a step whose checkpoint it has not.
TEST(kv_cache_in_pieces)
{
	Layout layout = ring_layout(2, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	const uint64_t A = make_attempt(2, 2);
	n.message(2 * S, request_msg(q, A, 12));
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int x, int32_t done, bool can_progress) {
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, A, done, can_progress } };
		n.message(t, record_msg(r, x));
	};
	told(2 * S + 10 * ns_per_ms, 0, -1, false);
	told(2 * S + 20 * ns_per_ms, 4, 3, true);
	n.kv_cache_lost(2 * S + 30 * ns_per_ms, n.assignment().load_epoch(), 1, c.kv_cache().version());
	CHECK(!c.kv_cache().held());
	auto asked = [&]() {	// whom it asked for the KV cache, once the link up has taken all
		io.settle();
		std::set<int> to;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::kv_cache_ask)
				to.insert(x);
		return to;
	};
	io.forget_sent();
	uint64_t t = 2 * S + 100 * ns_per_ms;
	n.tick(t);
	CHECK(asked() == std::set<int>{ 4 });
	// node 4: in flight, for 3 s more by its link (and missing_timeout_ms): node 0 is not asked meanwhile
	Msg w = kv_cache_from(4, 0, A, 3, Snapshot{});
	w.data.clear();
	w.h.aux = 3001;
	n.message(t + 10 * ns_per_ms, std::move(w));
	CHECK(d.transfer.in_flight(c, d.receiving.all_incoming(), n.assignment().context()));
	io.forget_sent();
	for (uint64_t d : { 500, 1500, 2500 })
		n.tick(t + d * ns_per_ms);
	CHECK(asked().empty());
	// its pieces, three of a datagram: the second dropped, known missing once the third came (the giver sends in order),
	// and pulled at once by piece from node 4 alone
	Snapshot st{ 1, 7, 4, std::vector<char>(2 * default_link.piece_max() + 10, 7) };
	std::vector<Msg> ps = datagrams(kv_cache_from(4, 0, A, 3, st), (size_t)default_link.piece_max());
	CHECK(ps.size() == 3);
	const ValueName z1{ v_kv_cache, 0, 0, 3 };
	t += 2600 * ns_per_ms;
	n.message(t, Msg(ps[0]));
	n.message(t + ns_per_ms, Msg(ps[2]));
	CHECK(!c.kv_cache().held() && d.receiving.incoming(z1) && d.transfer.in_flight(c, d.receiving.all_incoming(), n.assignment().context()));
	int pulled = 0, others = 0;
	for (const auto &[x, m] : io.sent()) {
		std::vector<PullItem> ws;
		if (m.h.type != MsgKind::pull || !read_pull(m, ws))
			continue;
		const bool it = ws.size() == 1 && ws[0].name == z1 && ws[0].how == PullMode::these && ws[0].wants(1) &&
				!ws[0].wants(0) && !ws[0].wants(2);
		pulled += x == 4 && it;
		others += x != 4 && it;
	}
	CHECK(pulled == 1 && others == 0);
	// node 4 says it is in flight (the pull's answer, name_in_flight): waited for
	NodeRecord r4;
	r4.shard = 0;
	r4.ready = true;
	r4.version = 1u << 20;
	r4.counter = ++counter;
	r4.requests = { RequestStatus{ 1, A, 3, true } };
	Msg no = record_msg(r4, 4, rec_no);
	no.h.request_id = 1;
	no.h.attempt = A;
	no.h.aux = 101;
	no.data = record_data(r4, { ValueName{ (uint8_t)(v_kv_cache | name_in_flight), 0, 0, 3 } });
	n.message(t + 2 * ns_per_ms, std::move(no));
	CHECK(c.heard.answers.reply(z1, 4) == PullReply::in_flight);
	// whole: taken, the KV cache alone
	n.message(t + 50 * ns_per_ms, Msg(ps[1]));
	CHECK(c.kv_cache().held() && c.kv_cache().done() == 3 && c.kv_cache().n_past() == 4 && io.restores == 1 && !d.receiving.incoming(z1));
	CHECK(io.blobs.size() == 1 && io.blobs[0] == st.blob && !d.transfer.in_flight(c, d.receiving.all_incoming(), n.assignment().context()));
	// a KV cache of a step not farther on than its own goes, what came of it too
	ps = datagrams(kv_cache_from(0, 0, A, 2, st), (size_t)default_link.piece_max());
	n.message(t + 70 * ns_per_ms, Msg(ps[0]));
	CHECK(!d.receiving.incoming(ValueName{ v_kv_cache, 0, 0, 2 }) && c.kv_cache().done() == 3 && io.restores == 1);
	CHECK(!io.logged("WRONG"));
}

// A checkpoint goes in pieces as a value does (pieces.h), behind everything else its node sends (In flight): unasked,
// the pushing node's first pieces (a millisecond of its link) wait while its link up is busy, as it reckons, and go a
// millisecond of them at a time once it is (nearly) free, the node woken for that (NodeNetwork::wake_at); a message
// sent meanwhile goes in turn with what else it sends, ahead of them. Pulled while they wait, it says the checkpoint is
// in flight and for how long, and does not read it. A node that stores the shard puts the pieces together under the checkpoint's name, of one node's copy
// (another node's pieces are not taken), and asks the rest of that node alone, at its own pace: never more asked and
// not come than its window, a piece known missing (one asked after it came) asked again first, those missing at the end
// once nothing came for missing_timeout_ms and as long as the giver's answer takes (Downlink::answer_time). The giver
// sends the pieces asked from its bytes, reading nothing.
TEST(checkpoint_pieces)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	set.checkpoint_every = 2;
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);	// shard 0 (stage 0); the storage locations of shard 0 off it: 3 and 7
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	NodeRecord r0;
	r0.shard = 0;
	r0.ready = false;
	r0.version = 1u << 20;
	n.message(2 * S, record_msg(r0, 0));	// node 0 is on shard 0, not ready: no storage location off it, nor sending
	NodeRecord r6 = r0;	// node 6, of stage 1's rank 0: it hands its steps' hidden states on to it
	r6.shard = 2;
	r6.ready = true;
	n.message(2 * S, record_msg(r6, 6));
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	const NodeRequest &c = n.requests().at(1).request;
	const uint64_t t = 2 * S + 1;
	step_done(n, t, 1, c.kv_cache().version(), 0, std::vector<char>(62500, 1));	// step 0, a checkpoint step: what it hands
												// on 25 ms of its link up, to node 6
	CHECK(io.snapshots == 1 && c.kv_cache().checkpoint_snapshot_step() == 0);
	n.snapshot_ready(t, n.assignment().load_epoch(), 1, c.kv_cache().version(), c.kv_cache().n_past(), std::vector<char>(60000, 7));
	CHECK(n.uplink.free_at(t) >= t + 25 * ns_per_ms);	// its link up busy with the hidden state, as it reckons
	auto pieces = [&](int to) {	// the checkpoint's pieces let go to node `to` so far, by index
		std::vector<int> v;
		for (const auto &[x, m] : io.sent_so_far())
			if (x == to && m.h.type == MsgKind::checkpoint && m.h.to == 0 && m.h.step == 0 && m.h.part)
				v.push_back((int)(m.h.part & 0xffff));
		return v;
	};
	const int b = n.link.burst_pieces();
	const int count = io.flash.count({ 1, 0, 0 }) ? (int)pieces_in(io.flash.at({ 1, 0, 0 }).size(), default_link.piece_max()) : 0;
	CHECK(b > 1 && count > 4 * b && pieces(3).empty() && pieces(7).empty() && n.counts().checkpoints_pushed == 1);	// to node 3 first
	// pulled meanwhile (by node 3, to which they go): in flight until its last piece to 3 has left, as it says; what it
	// sends meanwhile (the record saying so, its record to its coordinator's poll) goes in turn with the rest, ahead of
	// the pieces; they go once the link is (nearly) free, a millisecond of them at a time
	const ValueName x0{ v_checkpoint, 0, 0, 0 };
	{
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 3;
		m.data = ask_data({ x0 });
		n.message(t + 1, std::move(m));
	}
	n.message(t + 2, poll_msg(1, make_attempt(1, -1)));
	CHECK(io.reads.empty());
	io.settle();
	const auto &out = io.sent_so_far();
	constexpr size_t none = SIZE_MAX;
	size_t r3 = none, r8 = none, p3 = none, p3_last = none, p7 = none;
	int32_t aux = 0;
	for (size_t i = 0; i < out.size(); i++) {
		const auto &[x, m] = out[i];
		NodeRecord r;
		std::vector<ValueName> names;
		if (x == 3 && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, names) &&
		    names == std::vector<ValueName>{ ValueName{ (uint8_t)(v_checkpoint | name_in_flight), 0, 0, 0 } }) {
			r3 = i;
			aux = m.h.aux;
		}
		if (x == 8 && m.h.type == MsgKind::record)
			r8 = i;
		if (m.h.type == MsgKind::checkpoint && m.h.step == 0 && m.h.part) {
			if (x == 3)
				p3_last = p3 == none ? (p3 = i) : i;
			if (x == 7 && p7 == none)
				p7 = i;
		}
		// no datagram let go more than a millisecond (and the one that crosses it) before it leaves the link
		CHECK(io.left_at(i) - io.sent_at(i) <= ns_per_ms + n.link.up_ns(default_link.datagram_max));
	}
	const std::vector<int> all3 = pieces(3), all7 = pieces(7);
	CHECK(r3 < p3 && r8 < p3 && p3_last < p7 && (int)all3.size() == b && (int)all7.size() == b);	// node 7's begun once node 3's had left
	for (int i = 0; i < b; i++)
		CHECK(all3[i] == i);
	// its first piece after the hidden state; in flight for as long as it said: past when its pieces to 3 had left (the
	// test's own reckoning of the link), by no more than the millisecond it rounds up and the records sent after it said
	CHECK(io.left_at(p3) >= t + 25 * ns_per_ms && t + 1 + (uint64_t)aux * ns_per_ms >= io.left_at(p3_last) &&
	      t + 1 + (uint64_t)aux * ns_per_ms <= io.left_at(p3_last) + 2 * ns_per_ms);
	// node 3 stores shard 0: it puts the pieces together, the rest asked of node 4
	std::vector<Msg> to3;
	for (const auto &[x, m] : io.sent_so_far())
		if (x == 3 && m.h.type == MsgKind::checkpoint)
			to3.push_back(m);
	io.forget_sent();
	auto storage_location = [&](FakeIo &o) {
		auto s = std::make_unique<TestNode>(layout, default_link, set, 3, o);
		s->start(1 * S, 1, layout.stores[3]);
		s->loaded(1 * S + 1, s->assignment().load_epoch(), true);
		return s;
	};
	auto asks = [&](FakeIo &o, std::vector<int> *to = nullptr) {	// the pulls of x0 it sent since the last look
		o.settle();
		std::vector<Msg> out;
		for (const auto &[x, m] : o.sent()) {
			std::vector<PullItem> ws;
			if (m.h.type == MsgKind::pull && read_pull(m, ws) && ws.size() == 1 && ws[0].name == x0 && ws[0].how == PullMode::these) {
				out.push_back(m);
				if (to)
					to->push_back(x);
			}
		}
		o.forget_sent();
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
	auto s = storage_location(io3);
	uint64_t t3 = 3 * S;
	int most = 0;		// the most pieces it had asked and not come
	auto in = [&](TestNode &x, const Msg &m) {	// m comes to x a microsecond after the last, or at x's device's time past it
		t3 = std::max(t3 + 1000, x.rt.now);
		x.message(t3, Msg(m));
		if (x.requests().count(1) && x.requests().at(1).receiving.incoming(x0))
			most = std::max(most, x.requests().at(1).receiving.incoming_of(x0)->asked.waiting);
	};
	const int lost = b - 1;	// the last of its first pieces lost on the way: found missing once a later piece comes
	for (int i = 0; i < b; i++)
		if (i != lost)
			in(*s, to3[i]);
	std::vector<int> dst;
	std::vector<Msg> a = asks(io3, &dst);
	const int window = Downlink(default_link, set).window(ms_ns(1));	// no trip from node 4 timed yet: a millisecond (Downlink::trip_of)
	CHECK(s->requests().at(1).receiving.incoming(x0) && !a.empty() && dst == std::vector<int>(a.size(), 4) && wanted(a[0]).front() == b &&
	      window > b && most <= window, std::format("asked of node 4 from piece {} on ({} asks, the first from piece {}), window {}, at most {} asked",
		 b, a.size(), a.empty() ? -1 : wanted(a[0]).front(), window, most));
	Msg other = to3[b - 1];	// the same piece of node 0's copy: not taken
	other.h.src = 0;
	other.h.part = (other.h.part & 0xffff0000u) | (uint32_t)(b + 3);
	in(*s, other);
	CHECK(!s->requests().at(1).receiving.incoming_of(x0)->has(b + 3) && s->counts().pieces_wrong == 1);
	// node 4 answers each ask, from its bytes; node 3 asks on as they come, the lost piece first again, until it has it
	io.forget_sent();
	std::vector<int> again;
	for (int round = 0; round < 1000 && !a.empty(); round++) {
		std::vector<Msg> next;
		for (const Msg &m : a) {
			const std::vector<int> w = wanted(m);
			again.push_back((int)std::count(w.begin(), w.end(), lost));
			n.message(std::max(t3, io.now), Msg(m));	// at its device's time, if past
			io.settle();
			for (const auto &[x, p] : io.sent())
				if (x == 3 && p.h.type == MsgKind::checkpoint)
					in(*s, p);
			io.forget_sent();
			for (const Msg &k : asks(io3))
				next.push_back(k);
		}
		a = std::move(next);
	}
	CHECK(!s->requests().at(1).receiving.incoming(x0) && s->checkpoints().has(1, 0, 0) && io3.flash.at({ 1, 0, 0 }) == io.flash.at({ 1, 0, 0 }) &&
	      io.reads.empty() && most <= window && std::count(again.begin(), again.end(), 1) == 1 && again[0] == 0 && s->counts().repaired == 1);
	// node 3's copy out (its last piece has left node 4); node 7's from the bytes that were here, none read
	CHECK(n.counts().checkpoints_pushed == 2 && io.reads.empty());
	// The last two pieces of the answer to its last ask lost (its first pieces ask, each as it comes, at the link's pace):
	// asked again once nothing came for missing_timeout_ms and a trip, those first
	{
		FakeIo io3b;
		auto s2 = storage_location(io3b);
		t3 = 4 * S;
		uint64_t asked_at = 0;	// when it first asked
		for (int i = 0; i < b; i++) {
			in(*s2, to3[i]);
			for (const auto &[x, m] : io3b.sent())
				asked_at = !asked_at && m.h.type == MsgKind::pull ? t3 : asked_at;
		}
		std::vector<Msg> k = asks(io3b);
		CHECK(!k.empty());
		std::vector<std::vector<Msg>> answers;	// node 4's to each ask: its pieces to node 3
		for (const Msg &q : k) {
			n.message(std::max(t3, io.now), Msg(q));
			io.settle();
			answers.emplace_back();
			for (const auto &[x, p] : io.sent())
				if (x == 3 && p.h.type == MsgKind::checkpoint)
					answers.back().push_back(p);
			io.forget_sent();
		}
		const std::vector<int> w = wanted(k.back());
		const std::vector<Msg> &ps = answers.back();
		CHECK(ps.size() == w.size() && w.size() > 2);
		const uint64_t trip = t3 + 1000 - asked_at;	// from its first ask to the first piece of the answer (Downlink::trip_of)
		for (size_t j = 0; j + 1 < answers.size(); j++)
			for (const Msg &p : answers[j])
				in(*s2, p);
		for (size_t i = 0; i + 2 < ps.size(); i++)
			in(*s2, ps[i]);
		std::vector<Msg> more = asks(io3b);	// asked on as they came: not the two lost
		const uint64_t last = t3, due = last + ms_ns(set.missing_timeout_ms) + trip;
		for (uint64_t u = last + s2->tick_ns(); u < due; u += s2->tick_ns())
			s2->tick(u);
		CHECK(asks(io3b).empty());
		s2->tick(due);
		std::vector<Msg> again = asks(io3b);
		CHECK(!again.empty() && wanted(again[0])[0] == w[w.size() - 2] && wanted(again[0])[1] == w[w.size() - 1]);
	}
	// Node 4 not answering (its answers behind what crosses the network before them): what came is kept. It asks on,
	// a batch a tick while its window has room, so nothing came since it last asked: what it asked is taken for missing
	// ask_after_ms after that (a giver that has not begun to answer may be busy), not missing_timeout_ms and as long as
	// node 4's answer takes after the last piece (none timed: a round trip at the latest); then asked again each
	// ask_after_ms, not each missing_timeout_ms; what came goes once node 4, there (heard from: here a piece it has,
	// again), has sent no piece missing for failure_timeout_ms
	{
		FakeIo io3c;
		auto s3 = storage_location(io3c);
		auto pulls = [&] { return (int)asks(io3c).size(); };
		uint64_t u = 5 * S, asked_at = 0;	// when it last asked
		for (int i = 0; i < b; i++)
			if (i != b - 1) {	// the last of its first pieces lost
				s3->message(u += 1000, Msg(to3[i]));
				asked_at = pulls() ? u : asked_at;
			}
		const uint64_t last = u;
		CHECK(asked_at > 0);
		const uint64_t wait = ms_ns(set.ask_after_ms), failure_timeout = ms_ns(set.failure_timeout_ms);
		auto taken_for_missing = [&] {
			const IncomingValue *k = s3->requests().at(1).receiving.incoming_of(x0);
			return k && k->asked.all_missing;
		};
		uint64_t t1 = 0, asked_before = 0;
		for (u = last + s3->tick_ns(); u < asked_at + wait + 2 * s3->tick_ns() && !t1; u += s3->tick_ns()) {
			s3->tick(u);
			if (taken_for_missing())
				t1 = u, asked_before = asked_at;
			asked_at = pulls() ? u : asked_at;
		}
		CHECK(asked_before > last && t1 >= asked_before + wait && t1 < asked_before + wait + s3->tick_ns(),
		      std::format("taken for missing {:.1f} ms after the last piece, {:.1f} ms after it last asked ({:.1f} ms after the last piece)",
				  (double)(t1 - last) / 1e6, (double)(t1 - asked_before) / 1e6, (double)(asked_before - last) / 1e6));
		auto heard = [&](uint64_t at) {	// node 4 there
			if ((at - last) % (100 * ns_per_ms) < s3->tick_ns())
				s3->message(at, Msg(to3[0]));
		};
		int early = 0, again = 0;	// rounds of asks begun (a round's asks go a batch a tick, in ticks one after another)
		bool kept = true, asking = true;
		for (u = t1 + s3->tick_ns(); u < last + failure_timeout - ns_per_ms; u += s3->tick_ns()) {
			heard(u);
			s3->tick(u);
			const bool asks_now = pulls() > 0;
			(u < t1 + wait ? early : again) += asks_now && !asking;
			asking = asks_now;
			kept = kept && s3->requests().at(1).receiving.incoming(x0);
		}
		const int most_again = (int)((last + failure_timeout - ns_per_ms - t1) / wait);
		CHECK(early == 0 && again >= most_again - 1 && again <= most_again && kept && contacts_of(*s3).alive(4),
		      std::format("asked again {} rounds, {} - {} expected ({} sooner), kept {}", again, most_again - 1, most_again, early, kept));
		uint64_t dropped = 0;	// the tick that finds what came gone (it goes at its time, woken for it): node 4 heard until then
		for (; u < last + failure_timeout + wait && !dropped; u += s3->tick_ns()) {
			s3->tick(u);
			if (!s3->requests().at(1).receiving.incoming(x0))
				dropped = u;
			else
				heard(u);
		}
		CHECK(dropped >= last + failure_timeout && dropped < last + failure_timeout + s3->tick_ns() && contacts_of(*s3).alive(4));
	}
	// One it takes no more, no piece of it coming since (here: the completed checkpoint is past it, as its coordinator's
	// poll says): what came of it goes, nothing more of it is asked
	{
		FakeIo io3d;
		auto s4 = storage_location(io3d);
		uint64_t u = 6 * S;
		for (int i = 0; i < b; i++)
			if (i != 5)
				s4->message(u += 1000, Msg(to3[i]));
		CHECK(s4->requests().at(1).receiving.incoming(x0));
		s4->message(u += 1000, poll_msg(1, make_attempt(1, -1), 2));
		io3d.forget_sent();
		s4->tick(u += ms_ns(set.missing_timeout_ms) + ns_per_ms);
		int pulls = 0;	// of it (the request itself it pulls of its coordinator, now heard of)
		for (const auto &[x, m] : io3d.sent()) {
			std::vector<ValueName> names;
			pulls += m.h.type == MsgKind::pull && pulled_names(m, names) && std::count(names.begin(), names.end(), x0) > 0;
		}
		CHECK(!s4->requests().at(1).receiving.incoming(x0) && pulls == 0);
	}
	auto relayed = [](int src, int pos, const Msg &m) {	// m passed on by node src to node pos
		Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
		w.h.src = src;
		w.h.pos = pos;
		w.data = pack_inner(m);
		return w;
	};
	auto answers = [&](int *through, int *straight) {	// node 4's pieces to node 3 since the last look
		std::set<int> via;
		*straight = 0;
		for (const auto &[x, m] : io.sent()) {
			Msg inner;
			if (m.h.type == MsgKind::relay && m.h.pos == 3 && relay_unwrap(m, inner) && inner.h.type == MsgKind::checkpoint && inner.h.part) {
				via.insert(x);
				through[0]++;
			} else if (x == 3 && m.h.type == MsgKind::checkpoint && m.h.part)
				(*straight)++;
		}
		io.forget_sent();
		through[1] = via.size() == 1 ? *via.begin() : via.empty() ? -1 : -2;
	};
	// Its pieces passed on by node 1 (node 4's datagrams to node 3 do not come straight): the rest asked the way they
	// come, through node 1 alone, one copy of each ask, and so the request, which node 4 told node 3 of first; node 4
	// answers it back through node 1, nothing straight
	{
		FakeIo io3e;
		auto s5 = storage_location(io3e);
		uint64_t u = 8 * S;
		for (int i = 0; i < b; i++)
			s5->message(u += 1000, relayed(1, 3, to3[i]));
		std::vector<Msg> via1;
		int other = 0, request = 0;
		for (const auto &[x, m] : io3e.sent()) {
			Msg inner;
			std::vector<ValueName> names;
			if (x == 1 && m.h.type == MsgKind::relay && m.h.pos == 4 && relay_unwrap(m, inner) && inner.h.type == MsgKind::pull) {
				if (pulled_names(inner, names) && names == std::vector<ValueName>{ ValueName{ v_request, 0, 0, 0 } })
					request++;
				else
					via1.push_back(inner);
			} else
				other += m.h.type == MsgKind::pull || m.h.type == MsgKind::relay;
		}
		CHECK(!via1.empty() && request == 1 && other == 0 && wanted(via1[0]).front() == b);
		io.forget_sent();
		io.wakes.clear();
		int want = 0;
		for (const Msg &q : via1) {
			n.message(u += 1000, relayed(1, 4, q));
			want += (int)wanted(q).size();
		}
		io.give_reads(n, u);	// its bytes read again, if they are no longer kept
		io.settle();
		int through[2] = { 0, -1 }, straight = 0;
		answers(through, &straight);
		CHECK(through[0] == want && through[1] == 1 && straight == 0);
	}
	// Asked straight by node 3, which says it does not hear node 4 though node 4 has sent it pieces for over two periods,
	// the last within them: node 4 answers straight and through one other node too, as it does a value, not through every
	// node a question to node 3 would go through
	{
		FakeIo io3f;
		auto s6 = storage_location(io3f);
		uint64_t u = 9 * S;
		for (int i = 0; i < b; i++)
			s6->message(u += 1000, Msg(to3[i]));
		std::vector<Msg> k = asks(io3f);
		CHECK(!k.empty());
		for (int x : { 0, 2, 5, 6 }) {	// nodes node 4 hears: a question to node 3 would go through four nodes
			NodeRecord rx = r0;
			rx.shard = layout.home(x);
			n.message(u += 1000, record_msg(rx, x));
		}
		for (int x : { 0, 2, 5, 6 })
			CHECK(contacts_of(n).alive(x));
		auto unheard = [&](uint64_t at) {	// node 3 asks, not hearing node 4
			Msg m = k[0];
			m.h.flags = (uint16_t)(m.h.flags & ~heard_flag);
			n.message(std::max(at, io.now), std::move(m));
			io.give_reads(n, at);
			io.settle();
		};
		unheard(u += 1000);	// answered straight: its pieces sent, not heard
		unheard(u += 2 * S);	// two periods on: not yet over two
		io.forget_sent();
		io.wakes.clear();
		unheard(u += S);
		int through[2] = { 0, -1 }, straight = 0;
		answers(through, &straight);
		CHECK(straight == (int)wanted(k[0]).size() && through[0] == straight && through[1] >= 0);
	}
	// Node 4's link up busy for long (what it sends first, its values, goes first: step 1's hidden state, 10 s of the
	// link, once the token of step 0 came from the last stage): what node 3 asks waits there.
	// Asked again, it is not queued again, and node 3 is told it is coming and for how long (name_in_flight); node 3
	// keeps what came, asks nothing more of it before then, and takes node 4 as failed only failure_timeout_ms after that
	{
		io.wakes.clear();
		io.at(14 * S);	// whatever waited before goes
		io.settle();
		FakeIo io3g;
		auto s7 = storage_location(io3g);
		uint64_t u = 15 * S;
		for (int i = 0; i < b; i++)
			s7->message(u += 1000, Msg(to3[i]));
		std::vector<Msg> k = asks(io3g);
		CHECK(!k.empty());
		{
			Msg tk = make_msg(MsgKind::value, 1, 0, 0, 1);
			name_value(tk.h, ValueName{ v_token, 0, 0, 0 });
			tk.h.attempt = make_attempt(1, -1);
			tk.h.aux2 = 1;
			tk.h.src = 6;
			tk.data.resize(4);
			const int32_t tok = 9;
			memcpy(tk.data.data(), &tok, 4);
			n.message(u += 1000, std::move(tk));
			CHECK(c.computing().on() && c.computing().step() == 1);
			step_done(n, u, 1, c.kv_cache().version(), 1, std::vector<char>(25000000, 1));
		}
		io.forget_sent_so_far();
		n.message(u += 1000, Msg(k[0]));	// they come behind it: nothing said
		CHECK(n.uplink.free_at(u) >= u + 2 * S &&
		      std::none_of(io.sent_so_far().begin(), io.sent_so_far().end(), [](const auto &x) { return x.first == 3; }));
		n.message(u += 1000, Msg(k[0]));	// asked again
		// once the link is free they go, once each: not queued again; the record saying they are in flight, and for how
		// long, in turn with the rest (behind the hidden state), ahead of them; for as long as they took to leave the link
		io.settle();
		const auto &out = io.sent_so_far();
		size_t said = 0, went = 0, rec = 0;
		uint64_t last_left = 0;
		for (size_t i = 0; i < out.size(); i++) {
			const auto &[x, m] = out[i];
			NodeRecord r;
			std::vector<ValueName> names;
			if (x == 3 && m.h.type == MsgKind::record && why_of(m) == rec_no && read_record(m, r, names) &&
			    names == (std::vector<ValueName>{ ValueName{ (uint8_t)(v_checkpoint | name_in_flight), 0, 0, 0 } })) {
				said++;
				rec = i;
			}
			if (x == 3 && m.h.type == MsgKind::checkpoint) {
				CHECK(said == 1);
				went++;
				last_left = io.left_at(i);
			}
		}
		CHECK(said == 1 && went == wanted(k[0]).size());
		const Msg in_flight = out[rec].second;
		CHECK(in_flight.h.aux >= 2000 && u + (uint64_t)in_flight.h.aux * ns_per_ms >= last_left);
		const uint64_t told = u + (uint64_t)(in_flight.h.aux - 1) * ns_per_ms;
		s7->message(u += 1000, Msg(in_flight));
		CHECK(s7->requests().at(1).receiving.incoming_of(x0)->asked.told >= told);
		const uint64_t failure_timeout = ms_ns(set.failure_timeout_ms);
		uint64_t heard_t = u;
		int early = 0;
		for (u += s7->tick_ns(); u < told + failure_timeout - ns_per_ms; u += s7->tick_ns()) {
			if (u - heard_t >= 100 * ns_per_ms) {	// node 4 there
				s7->message(u, Msg(to3[0]));
				heard_t = u;
			}
			s7->tick(u);
			if (u < told)
				early += (int)asks(io3g).size();
			if (!s7->requests().at(1).receiving.incoming(x0))
				break;
		}
		CHECK(early == 0 && s7->requests().at(1).receiving.incoming(x0) && contacts_of(*s7).alive(4));
		uint64_t dropped = 0;	// the tick that finds what came gone (it goes at its time, woken for it): node 4 heard until then
		for (; u < told + failure_timeout + 2 * ms_ns(set.missing_timeout_ms) + S && !dropped; u += s7->tick_ns()) {
			s7->tick(u);
			if (!s7->requests().at(1).receiving.incoming(x0))
				dropped = u;
			else if (u - heard_t >= 100 * ns_per_ms) {
				s7->message(u, Msg(to3[0]));
				heard_t = u;
			}
		}
		CHECK(dropped >= told + failure_timeout);
	}
	CHECK(!io.logged("WRONG") && !io3.logged("WRONG"));
}
