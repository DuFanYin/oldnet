// Tests of a checkpoint's copies to its storage locations (protocol/node/delivery/checkpoint_replication.h).
#include "tests/protocol/harness.h"

using namespace protocol;

namespace {

struct PushingNode {
	Layout layout;
	Settings set;
	FakeIo io;
	std::unique_ptr<Node> n;
	std::vector<int> st;
	uint64_t t = 2 * S + 1;
	NodeRecord r0;	// node 0's
	// its link up busy for `busy` from the start: with its step 0's hidden state, handed on
	explicit PushingNode(int every, uint64_t busy = 0)
	{
		layout = ring_layout(2, 2, 8, 3, 0);
		set = settings_for_tests();
		set.checkpoint_every = every;
		n = std::make_unique<Node>(layout, default_link, set, 4, io, io, io, io);
		n->start(1 * S, 1, layout.stores[4]);
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.tokens = { 70, 71, 72, 73, 74 };	// the tokens of steps 0 .. 4: it can compute steps 0 .. 5
		r0.shard = 0;
		r0.ready = true;
		r0.version = 1u << 20;
		n->message(2 * S, record_msg(r0, 0));
		NodeRecord r6;	// node 6, of stage 1's rank 0: it hands its steps' hidden states on to it
		r6.shard = 2;
		r6.ready = true;
		r6.version = 1u << 20;
		n->message(2 * S, record_msg(r6, 6));
		st = n->directory().storage_locations_off(0);
		std::sort(st.begin(), st.end());
		n->message(2 * S, request_msg(q, make_attempt(1, -1), 8));
		step(0, busy);
	}
	const NodeRequest &c() const { return n->requests().at(1); }
	// it computes step k: its hidden state, handed on to node 6, takes `busy` of its link up (none: one byte)
	void step(int32_t k, uint64_t busy = 0)
	{
		CHECK(c().computing.on() && c().computing.step() == k);
		StepResult d;
		d.hidden.assign(busy ? (size_t)((double)busy * default_link.mbit / 8000) : 1, 1);
		n->done(t, n->assignment().load_epoch(), 1, c().kv_cache.version(), k, std::move(d));
		look(t);
	}
	void take(int32_t k)	// its checkpoint at step k: the step computed, then the snapshot for it
	{
		if (c().kv_cache.done() < k)
			step(k);
		CHECK(c().kv_cache.done() == k && c().kv_cache.checkpoint_snapshot_step() == k);
		n->snapshot_ready(t, n->assignment().load_epoch(), 1, c().kv_cache.version(), c().kv_cache.n_past(), std::vector<char>(60000, (char)(7 + k)));
		look(t);
	}
	// the last stage has done step k, as its coordinator's poll says
	void last_stage(int32_t k)
	{
		n->message(t, poll_msg(1, make_attempt(1, -1), -1, k));
		look(t);
	}
	// What it sent, on its link up as the link takes it (Link::ns: each message once, behind those before it): the link
	// free from `free`; each copy's pieces, by (step, storage location), when the last of them left it; the
	// checkpoints' pieces sent since `sent` was cleared: (step, to, index), in the order sent; the messages it passed on
	uint64_t free = 0;
	std::map<std::pair<int, int>, uint64_t> left;
	std::vector<std::tuple<int, int, int>> sent;
	int relayed = 0;
	void look(uint64_t at)	// what it sent at `at`
	{
		for (const auto &[x, m] : io.out) {
			free = std::max(free, at) + default_link.ns(m.data.size());
			relayed += m.h.type == MsgKind::relay;
			if (m.h.type == MsgKind::checkpoint && m.h.to == 0 && m.h.part) {
				sent.emplace_back((int)m.h.step, x, (int)(m.h.part & 0xffff));
				left[{ (int)m.h.step, x }] = free;
			}
		}
		for (const Msg &m : io.mc)
			free = std::max(free, at) + default_link.ns(m.data.size());
		io.out.clear();
		io.mc.clear();
	}
	// The times it asked to be woken at (NodeNetwork::wake_at): the earliest not woken for since
	size_t asked = 0;
	uint64_t wake_due = UINT64_MAX;
	void asked_wakes()
	{
		for (; asked < io.wakes.size(); asked++)
			wake_due = std::min(wake_due, io.wakes[asked]);
	}
	void wake(uint64_t u)	// woken at u if it asked to be by then, as the runtime wakes it
	{
		asked_wakes();
		if (wake_due > u)
			return;
		wake_due = UINT64_MAX;
		n->woken(u);
	}
	// woken when it asks, while anything waits for its link up, the storage reading at once (the steps read, in
	// order); then t: when its link is free. A wake for the link comes when it is free: one asked later than that (by
	// more than a millisecond) is a decision's
	std::vector<int32_t> read;
	void drain()
	{
		for (int i = 0; i < 1000; i++) {
			for (const auto &[r, q, k] : io.reads)
				read.push_back(k);
			io.give_reads(*n, t);
			look(t);
			asked_wakes();
			if (wake_due > std::max(t, free) + ns_per_ms && io.reads.empty())
				break;
			if (wake_due == UINT64_MAX)
				continue;
			const uint64_t w = std::max(wake_due, t);
			wake_due = UINT64_MAX;
			n->woken(w);
			look(w);
		}
		t = std::max(t, free);
	}
	// the copies begun, in order: (step, to) of each first piece
	std::vector<std::pair<int, int>> begun() const
	{
		std::vector<std::pair<int, int>> v;
		for (const auto &[s, x, i] : sent)
			if (i == 0)
				v.emplace_back(s, x);
		return v;
	}
	Msg ask(int src, int32_t step, int first, int count)	// pieces first .. first + count - 1 of a checkpoint
	{
		PullItem w;
		w.name = ValueName{ v_checkpoint, 0, 0, step };
		w.how = PullMode::these;
		w.count = (uint16_t)pieces_in(io.flash.at({ 1, 0, step }).size(), default_link.datagram_max);
		w.first = (uint16_t)first;
		w.pieces.assign((size_t)(count + 7) / 8, 0);
		for (int k = 0; k < count; k++)
			w.pieces[(size_t)k / 8] |= (uint8_t)(1u << (k % 8));
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = src;
		m.h.aux = 1;
		m.data = pull_data({ w });
		return m;
	}
};

}	// namespace

// Where: a pushing node's link serves its copies in the order begun, behind everything else it sends. A copy begins
// once none in flight has pieces waiting (the link has room): while the link is busy, the first waits alone; then each
// storage location's in turn, one after another, none held back by one whose storage location asks nothing. What storage locations ask of copies
// begun before goes ahead of what they ask of those begun after, and an answer to a pull ahead of both. A checkpoint
// taken while the link is busy is not kept for its copy: read again when it begins, it goes as the copy it is
// (pushed), straight to its storage location, not through another node too though the storage location is not heard (no one asked for it)
TEST(push_copies_in_turn)
{
	PushingNode p(1, S);	// the link busy with values for 1 s
	Node &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() >= 3);
	const int b = n.link.burst_pieces();
	p.take(0);
	CHECK(p.c().replication.copies().size() == 1 && p.c().replication.copies()[0].to == st[0] && p.sent.empty());	// it waits
	p.t += S;
	p.drain();
	std::vector<std::pair<int, int>> each;
	for (int x : st)
		each.emplace_back(0, x);
	CHECK(p.begun() == each && p.sent.size() == st.size() * (size_t)b && p.c().replication.copies().size() == st.size());
	for (size_t k = 0; k < p.sent.size(); k++)	// one burst after another
		CHECK(std::get<1>(p.sent[k]) == st[k / (size_t)b]);
	// the link busy again (node 6 pulls step 0's hidden state again, 1 s of it): st[1] asks of its copy, then st[0] of
	// its, then node 5 pulls the whole
	p.sent.clear();
	n.message(p.t, pull_from({ want(ValueName{ v_hidden, 0, 0, 0 }, PullMode::all) }, 6, 0));
	p.look(p.t);
	CHECK(p.free >= p.t + S);
	n.message(p.t, p.ask(st[1], 0, b, 4));
	CHECK(p.io.wakes.back() >= p.t + S);	// behind it
	n.message(p.t, p.ask(st[0], 0, b, 4));
	{
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = ask_data({ ValueName{ v_checkpoint, 0, 0, 0 } });
		n.message(p.t, std::move(m));
	}
	p.look(p.t);
	p.t += S;
	p.drain();
	std::vector<int> to;
	for (const auto &[s, x, i] : p.sent)
		to.push_back(x);
	std::vector<int> want(to.size() - 8, 5);
	want.insert(want.end(), 4, st[0]);
	want.insert(want.end(), 4, st[1]);
	CHECK(to.size() > 8 && to == want);
	// step 1 taken while the link is busy and a copy's pieces wait: its bytes not kept; once there is room, its copy
	// to st[0] begins, read again, and goes straight; node 0 is heard, st[0] never directly
	p.sent.clear();
	p.step(1, S);	// its hidden state 1 s of the link
	n.message(p.t, p.ask(st[2], 0, b, 4));
	p.take(1);
	CHECK(p.io.reads.empty());
	const uint64_t answered = n.counts().checkpoints_answered, pushed = n.counts().checkpoints_pushed_bytes;
	for (uint64_t u = p.t; u <= p.t + 3 * S; u += 100 * ns_per_ms) {
		n.message(u, record_msg(p.r0, 0));
		p.look(u);
	}
	p.t += 3 * S;
	p.relayed = 0;
	p.read.clear();
	p.drain();
	CHECK(std::find(p.begun().begin(), p.begun().end(), std::make_pair(1, st[0])) != p.begun().end() && p.relayed == 0 &&
	      n.counts().checkpoints_answered == answered && n.counts().checkpoints_pushed_bytes > pushed);
	CHECK(std::count(p.read.begin(), p.read.end(), 1) == 1);	// its bytes not kept: read again for its copy
	CHECK(!p.io.logged("WRONG"));
}

// Where: the checkpoint whose copies go next: the newest that can become the completed checkpoint now (up to the
// last stage's step as the pushing node knows it: the coordinator takes a step as completed once it has its token), past those out or
// in flight; else the oldest such; else the newest to more storage locations; the bytes of two checkpoints at most held for the
// copies at once (given lately or being read). Steps 0 to 4 taken while the link is busy (the copy of step 0 to st[0]
// waiting); the last stage at 2; the storage locations ask nothing: once the link is free, step 2 (not 1: older than the newest of
// use) to st[1], then none (0 and 2 given); ask_after_ms after step 0's pieces left, 3 (past the last stage: the oldest
// first) to st[2], then 4 to st[3], and 4 to the others at once, its bytes held already (3's and 4's: two) while 3's are
// still held; step 1 to none
TEST(push_choose)
{
	PushingNode p(1, 5 * S);
	Node &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() == 4);
	for (int32_t step = 0; step <= 4; step++)
		p.take(step);
	CHECK(p.c().replication.copies().size() == 1 && p.c().replication.copies()[0].step == 0);
	p.last_stage(2);
	p.t += 5 * S;
	p.drain();
	CHECK(p.begun() == (std::vector<std::pair<int, int>>{ { 0, st[0] }, { 2, st[1] } }));
	const uint64_t after = ms_ns(n.set.ask_after_ms);
	auto until = [&](int32_t step, int x) {	// when its copy to x left the link up (0: none went)
		auto it = p.left.find({ step, x });
		return it != p.left.end() ? it->second : 0;
	};
	const uint64_t until0 = until(0, st[0]), until2 = until(2, st[1]);
	CHECK(until0 > 0 && until2 >= until0 && until2 + after < until0 + 2 * after);
	p.sent.clear();
	std::vector<uint64_t> at;	// when each copy begun went
	uint64_t until3 = 0;
	bool two = true;
	for (uint64_t u = p.t; u <= p.t + 3 * S; u += 25 * ns_per_ms) {
		n.tick(u);
		p.io.give_reads(n, u);
		p.wake(u);
		p.look(u);
		while (at.size() < p.begun().size())
			at.push_back(u);
		if (!until3)
			until3 = until(3, st[2]);
		std::set<int32_t> held;		// its bytes kept: given lately (ask_after_ms since it left), or read for a copy
		for (const auto &[k, gone] : p.left)
			if (gone + after > u)
				held.insert(k.first);
		for (const auto &c : p.c().replication.copies())
			if (n.checkpoints().read_for_copy_to(1, 0, c.step, c.to))
				held.insert(c.step);
		two = two && held.size() <= 2;
	}
	const std::vector<std::pair<int, int>> v = p.begun();
	CHECK(two && v == (std::vector<std::pair<int, int>>{ { 3, st[2] }, { 4, st[3] }, { 4, st[0] }, { 4, st[1] }, { 4, st[2] } }));
	CHECK(at.size() == 5 && at[0] >= until0 + after && at[0] <= until0 + after + 50 * ns_per_ms && at[4] <= at[0] + 150 * ns_per_ms &&
	      until3 > at[0] && until3 + after > at[4]);
	CHECK(!p.io.logged("WRONG"));
}

// Where: a storage location takes a copy only if its storage has room for it after what waits to be written and the
// copies coming to it. With room for one copy coming: the first's pieces taken and the rest asked; a second's not, nor
// asked for; once the first is whole (put, written at once here), a third taken
TEST(copy_room)
{
	Layout layout = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	FakeIo io;
	Node s(layout, default_link, set, 3, io, io, io, io);	// stores shard 0, off it; node 4, on it, pushes
	s.start(1 * S, 1, layout.stores[3]);
	s.loaded(1 * S + 1, s.assignment().load_epoch(), true);
	const size_t bytes = 60000, max = (size_t)default_link.datagram_max;
	io.flash_room = pieces_in(bytes, max) * max;
	auto copy = [&](int32_t step) {	// node 4's copy of X(0, step), in pieces
		Msg m = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 4;
		name_value(m.h, ValueName{ v_checkpoint, 0, 0, step });
		m.data.assign(bytes, (char)(1 + step));
		return datagrams(m, max);
	};
	auto asked = [&](int32_t step) {	// pulls of X(0, step) sent since the last look
		bool any = false;
		for (const auto &[x, m] : io.out) {
			std::vector<PullItem> ws;
			if (m.h.type == MsgKind::pull && read_pull(m, ws))
				for (const PullItem &w : ws)
					any = any || w.name == ValueName{ v_checkpoint, 0, 0, step };
		}
		return any;
	};
	const std::vector<Msg> a = copy(0), b = copy(2), d = copy(4);
	CHECK(a.size() > 2 && a[0].h.part >> 16 == a.size());
	uint64_t t = 3 * S;
	s.message(t += ns_per_ms, Msg(a[0]));
	s.message(t += ns_per_ms, Msg(b[0]));
	for (int i = 0; i < 40; i++)
		s.woken(t += 25 * ns_per_ms);
	const NodeRequest &c = s.requests().at(1);
	CHECK(c.values.incoming(ValueName{ v_checkpoint, 0, 0, 0 }) && !c.values.incoming(ValueName{ v_checkpoint, 0, 0, 2 }) &&
	      s.counts().copies_refused == 1 && asked(0) && !asked(2));
	for (size_t i = 1; i < a.size(); i++)
		s.message(t += ns_per_ms, Msg(a[i]));
	CHECK(!c.values.incoming(ValueName{ v_checkpoint, 0, 0, 0 }) && io.flash.count({ 1, 0, 0 }) && io.flash.at({ 1, 0, 0 }).size() == bytes);
	s.message(t += ns_per_ms, Msg(d[0]));
	CHECK(c.values.incoming(ValueName{ v_checkpoint, 0, 0, 4 }) && s.counts().copies_refused == 1);
	CHECK(!io.logged("WRONG"));
}

// Where: a copy whose pieces waited behind the values is in flight until its storage location has asked nothing of it
// for failure_timeout_ms after the last of it left, though what is in flight is forgotten ask_after_ms after it left; then it ends
TEST(push_copy_clock)
{
	const uint64_t busy = 5 * S;	// the link up has values to send for that long
	PushingNode p(1, busy);
	Node &n = *p.n;
	const uint64_t begun = p.t;
	p.take(0);
	const int x = p.st[0];
	auto on = [&] {
		return std::any_of(p.c().replication.copies().begin(), p.c().replication.copies().end(), [&](const auto &k) { return k.to == x; });
	};
	CHECK(on());
	uint64_t u = p.t, left = 0;
	for (; u <= begun + busy + 2 * ms_ns(n.set.failure_timeout_ms) && on(); u += 25 * ns_per_ms) {
		n.tick(u);
		p.wake(u);
		p.look(u);
		if (!left && std::any_of(p.sent.begin(), p.sent.end(), [&](const auto &e) { return std::get<1>(e) == x; }))
			left = u;
	}
	CHECK(left >= begun + busy && !on() && u >= left + ms_ns(n.set.failure_timeout_ms) && u <= left + ms_ns(n.set.failure_timeout_ms) + S);
	CHECK(!p.io.logged("WRONG"));
}

// Where: a node that becomes its shard's pushing node (the node ahead of it, which pushed, failed) sends the newest
// checkpoint it holds up to the last stage's step to each storage location in turn, though it takes none then
TEST(push_new_pusher)
{
	PushingNode p(1);
	Node &n = *p.n;
	const NodeRequest &c = p.c();
	p.r0.counter++;		// node 0, on the shard too, did step 4 as it told it; this node, at step 0, is late from its
	p.r0.requests = { RequestStatus{ 1, c.attempt, 4, true } };	// next record on, by its own reckoning as by node 0's:
	p.r0.requests[0].done_ago_ms = 0;				// node 0 pushes
	n.message(p.t, record_msg(p.r0, 0));
	p.t += 30 * ns_per_ms;
	n.tick(p.t);
	p.look(p.t);
	CHECK(c.kv_cache.late_ms() == 30);
	for (int32_t step = 0; step <= 2; step++)
		p.take(step);
	p.drain();
	CHECK(!pushes_by_record(n, c, n.id, true) && p.sent.empty() && c.replication.copies().empty());
	p.last_stage(2);
	const uint64_t until = p.t + 4 * ms_ns(n.set.poll_ms);
	for (uint64_t u = p.t; u <= until; u += 25 * ns_per_ms) {	// node 0 heard of no more
		n.tick(u);
		p.io.give_reads(n, u);
		p.wake(u);
		p.look(u);
	}
	CHECK(pushes_by_record(n, c, n.id, true));
	const std::vector<std::pair<int, int>> v = p.begun();
	CHECK(v.size() == p.st.size());
	for (size_t k = 0; k < v.size() && k < p.st.size(); k++)
		CHECK(v[k] == std::make_pair(2, p.st[k]));
	CHECK(!p.io.logged("WRONG"));
}
