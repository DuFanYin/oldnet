// Tests of a request's delivery (protocol/node/delivery/request_delivery.h): a KV cache from a node of the shard
// (KvCacheTransfer), a checkpoint's copies to its storage locations (CheckpointReplication).
#include "tests/protocol/harness.h"

using namespace protocol;

// ---- KV cache transfer

// KV cache transfer's second hint: a node that waits, its KV cache gone on by no step for a poll period, while a node
// of its shard is farther on asks for that node's KV cache and takes it; its own KV cache stays able to progress all
// along.
TEST(takes_farther_kv_cache)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);	// shard 2 (stage 1 of three), with node 2
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	Msg rq = request_msg(q, make_attempt(1, -1), 12);
	n.message(2 * S, std::move(rq));
	const NodeRequest &c = n.requests().at(1).request;
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1 && can_progress(n, c));	// it waits for stage 0's hidden state of step 0
	uint32_t counter = 0;
	auto told = [&](uint64_t t, int32_t done) {
		NodeRecord r;
		r.shard = 2;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests = { RequestStatus{ 1, make_attempt(1, -1), done, true } };
		Msg m = record_msg(r, 2);
		n.message(t, std::move(m));
	};
	auto asked = [&]() {	// the KV cache asked of node 2 since the last look, the link up having taken all
		io.settle();
		int k = 0;
		for (const auto &[to, m] : io.sent())
			k += m.h.type == MsgKind::kv_cache_ask && to == 2;
		io.forget_sent();
		return k;
	};
	n.tick(2 * S + 50 * ns_per_ms);		// from here it waits
	told(2 * S + 100 * ns_per_ms, 3);		// node 2 has done step 3, and this node has not waited long
	n.tick(2 * S + 900 * ns_per_ms);
	CHECK(asked() == 0 && !n.policies().catch_up_due(c));
	told(2 * S + 950 * ns_per_ms, -1);		// node 2 only as far, before this node has waited a poll period
	n.tick(3 * S + 200 * ns_per_ms);		// it has (at 3 s, woken then): nothing to take
	CHECK(asked() == 0 && !n.policies().catch_up_due(c));
	told(3 * S + 300 * ns_per_ms, 3);
	n.tick(3 * S + 400 * ns_per_ms);
	CHECK(asked() == 1 && n.policies().catch_up_due(c) && can_progress(n, c));
	n.message(3 * S + 500 * ns_per_ms, kv_cache_from(2, 2, make_attempt(1, -1), 3, Snapshot{ 1, 7, 0, {} }));
	CHECK(io.restores == 1 && c.kv_cache().done() == 3 && can_progress(n, c) && io.logged("one less far"));
	CHECK(!io.logged("WRONG"));
}

// The hint counts from when the KV cache last went on (it was taken, or did a step), not from when the wait began:
// what it waits for changes as some of it comes (here one of stage 0's partial sums of the handoff of step 0; on a stage
// before the last, the head's input of each step), and the wait begins again each time, while its KV cache stays where
// it was. Node 8 (shard 2, stage 1 of three, with node 2) holds the empty KV cache from 2 s.
TEST(catch_up_by_kv_cache)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 8, io);
	n.start(1 * S, 1, layout.stores[8]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 12));
	const NodeRequest &c = n.requests().at(1).request;
	n.tick(2 * S + 50 * ns_per_ms);
	const ValueName h{ v_partial, handoff_allreduce, 0, 0 };
	const uint64_t held_from = c.kv_cache().went_on_at();
	CHECK(c.kv_cache().held() && c.kv_cache().done() == -1 && held_from > 0 && held_from <= 2 * S + 50 * ns_per_ms && c.wait().waits_for(h));
	NodeRecord r;
	r.shard = 2;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	r.requests = { RequestStatus{ 1, make_attempt(1, -1), 3, true } };
	n.message(2 * S + 100 * ns_per_ms, record_msg(r, 2));	// node 2 has done step 3
	n.message(2 * S + 600 * ns_per_ms, handoff_from(0, 0, 0, 1, 0));	// shard 0's partial sum of the handoff: the wait begins again
	n.tick(2 * S + 600 * ns_per_ms);
	CHECK(!c.wait().waits_for(h) && !c.wait().values().empty() && c.wait().began() >= 2 * S + 600 * ns_per_ms && c.kv_cache().went_on_at() == held_from);
	io.forget_sent();
	n.tick(held_from + ms_ns(set.poll_ms) - 1);
	CHECK(!n.policies().catch_up_due(c));
	n.tick(held_from + ms_ns(set.poll_ms));
	int asked = 0;
	for (const auto &[to, m] : io.sent())
		asked += m.h.type == MsgKind::kv_cache_ask && to == 2;
	CHECK(n.policies().catch_up_due(c) && asked == 1 && can_progress(n, c));
	CHECK(!io.logged("WRONG"));
}

// A node that takes a KV cache begins to catch up and tells its neighbours its record as news at the tick's end, which
// says what it holds once the KV cache is in place: the KV cache at that step, able to progress (it waited at a lost
// value, and does no longer), catching up, no KV cache coming; and the other node of its shard pushes in its place. Node 4 (shard 4, the last stage of three,
// with node 10), at a lost value, takes node 10's KV cache after step 3.
TEST(record_after_kv_cache)
{
	Layout layout = ring_layout(3, 2, 12, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	CHECK(n.assignment().shard() == 4 && layout.last_stage(4));
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 12));
	NodeRecord r;
	r.shard = 4;
	r.ready = true;
	r.version = 1u << 20;
	r.counter = 1;
	r.requests = { RequestStatus{ 1, make_attempt(1, -1), -1, true } };
	n.message(2 * S + 1, record_msg(r, 10));	// node 10, level with it: this node, the lower-numbered, first
	const RequestDelivery &d = n.requests().at(1);
	const NodeRequest &c = d.request;
	CHECK(groups_of(n, d).pool(4) == std::vector<int>({ 4, 10 }));
	// at a lost value, it would take a KV cache now: of its step 0's input, pulled, the nodes that make it (2, 8, on
	// shard 2) say they are beyond it, node 10 that it has it not; its coordinator (12) polls every period
	std::map<int, uint32_t> counter{ { 10, 1 } };
	auto say = [&](uint64_t t, int x, const std::vector<ValueName> &no) {
		NodeRecord rx;
		rx.shard = layout.home(x);
		rx.ready = true;
		rx.version = 1u << 20;
		rx.counter = ++counter[x];
		rx.requests = { RequestStatus{ 1, make_attempt(1, -1), x == 10 ? -1 : 2, true } };
		Msg m = record_msg(rx, x, no.empty() ? rec_told : rec_no, 1);
		m.h.attempt = make_attempt(1, -1);
		m.data = record_data(rx, no);
		n.message(std::max(t, io.now), std::move(m));	// as it comes: the device's time, once what it answers has left
	};
	uint64_t t = 2 * S + 2;
	for (; t < 6 * S && !c.wait().lost(); t += n.tick_ns()) {
		if (t % S < n.tick_ns()) {
			for (int x : { 2, 8, 10 })
				say(t, x, {});
			n.message(t, poll_msg(1, make_attempt(1, -1), -1, -1, {}, 12));
		}
		n.tick(t);
		io.deliver([&](int x, const Msg &p) {
			std::vector<PullItem> ws;
			if (p.h.type != MsgKind::pull || !read_pull(p, ws))
				return;
			std::vector<ValueName> no;
			for (const PullItem &w : ws) {
				ValueName said = w.name;
				if (x != 10)	// a maker
					said.kind |= name_beyond;
				no.push_back(said);
			}
			say(t, x, no);
		}, t + n.tick_ns() - 1);	// what leaves before the next tick
	}
	CHECK(c.kv_cache().held() && c.wait().lost() && !can_progress(n, c));
	io.settle();
	io.forget_sent();
	n.message(t = std::max(t, io.now), kv_cache_from(10, 4, make_attempt(1, -1), 3, Snapshot{ 1, 7, 4, {} }));
	CHECK(io.restores == 1 && c.kv_cache().done() == 3 && can_progress(n, c) && io.logged("one it could not progress from"));
	CHECK(groups_of(n, d).pool(4).front() == 10);	// catching up: after the other node of its shard
	n.tick(t = std::max(t, io.now) + 1);
	io.settle();
	const std::vector<RequestStatus> told = told_status(io, 10);
	CHECK(!told.empty() && n.counts().catch_ups == 1);
	CHECK(told.back().done == 3 && told.back().can_progress && told.back().catching);
}

// ---- Checkpoint replication

namespace {

// Node 4 on shard 0, the shard's one node ready (node 0 is on it, not ready, heard from): it sends every copy of its
// shard's checkpoints
struct PushingNode {
	Layout layout;
	Settings set;
	FakeIo io;
	std::unique_ptr<TestNode> n;
	std::vector<int> st;
	uint64_t t = 2 * S + 1;
	NodeRecord r0;	// node 0's
	// its link up busy for `busy` from the start: with its step 0's hidden state, handed on
	explicit PushingNode(int every, uint64_t busy = 0)
	{
		layout = ring_layout(2, 2, 8, 3);
		set = settings_for_tests();
		set.checkpoint_every = every;
		n = std::make_unique<TestNode>(layout, default_link, set, 4, io);
		n->start(1 * S, 1, layout.stores[4]);
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.tokens = { 70, 71, 72, 73, 74 };	// the tokens of steps 0 .. 4: it can compute steps 0 .. 5
		r0.shard = 0;
		r0.ready = false;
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
	const RequestDelivery &d() const { return n->requests().at(1); }
	const NodeRequest &c() const { return d().request; }
	// it computes step k: its hidden state, handed on to node 6, takes `busy` of its link up (none: one byte)
	void step(int32_t k, uint64_t busy = 0)
	{
		CHECK(c().computing().on() && c().computing().step() == k);
		step_done(*n, t, 1, c().kv_cache().version(), k, std::vector<char>(busy ? (size_t)((double)busy * default_link.up_mbit / 8000) : 1, 1));
		look();
	}
	void take(int32_t k)	// its checkpoint at step k: the step computed, then the snapshot for it
	{
		if (c().kv_cache().done() < k)
			step(k);
		CHECK(c().kv_cache().done() == k && c().kv_cache().checkpoint_snapshot_step() == k);
		n->snapshot_ready(t, n->assignment().load_epoch(), 1, c().kv_cache().version(), c().kv_cache().n_past(), std::vector<char>(60000, (char)(7 + k)));
		look();
	}
	// the last stage has done step k, as its coordinator's poll says
	void last_stage(int32_t k)
	{
		n->message(t, poll_msg(1, make_attempt(1, -1), -1, k));
		look();
	}
	// What it sent, as its link up took it (TestRuntime::left_at: the test's own reckoning of the link, not the node's):
	// each copy's pieces, by (step, storage location), when the last of them left it; the copies begun, (step, storage
	// location, when its first piece was let go), in order; the checkpoints' pieces sent since `sent` was cleared: (step,
	// to, index), in the order sent; the messages it passed on
	std::map<std::pair<int, int>, uint64_t> left;
	std::vector<std::tuple<int, int, uint64_t>> begins;
	std::vector<std::tuple<int, int, int>> sent;
	int relayed = 0;
	void look()	// what it let go since the last look
	{
		const auto &out = io.sent_so_far();
		for (size_t i = 0; i < out.size(); i++) {
			const auto &[x, m] = out[i];
			relayed += m.h.type == MsgKind::relay;
			if (m.h.type == MsgKind::checkpoint && m.h.to == 0 && m.h.part) {
				const int step = (int)m.h.step, k = (int)(m.h.part & 0xffff);
				sent.emplace_back(step, x, k);
				if (k == 0)
					begins.emplace_back(step, x, io.sent_at(i));
				left[{ step, x }] = io.left_at(i);
			}
		}
		io.forget_sent_so_far();
	}
	// woken as it asks while anything waits for its link up, the storage reading at once (the steps read, in order);
	// then t: when its link is free
	std::vector<int32_t> read;
	void drain()
	{
		for (int i = 0;; i++) {
			CHECK(i < 100000);
			for (const auto &[r, q, k] : io.reads)
				read.push_back(k);
			io.give_reads(*n, io.now);
			look();
			if (io.waiting())
				CHECK(io.next());
			else if (io.reads.empty())
				break;
			look();
		}
		t = std::max({ t, io.now, io.link_free() });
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
		w.count = (uint16_t)pieces_in(io.flash.at({ 1, 0, step }).size(), default_link.piece_max());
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

// Where: a node's link serves its copies in the order begun, behind everything else it sends. A copy begins
// once none in flight has pieces waiting (the link has room): while the link is busy, the first waits alone; then each
// storage location's in turn, one after another, none held back by one whose storage location asks nothing. What storage locations ask of copies
// begun before goes ahead of what they ask of those begun after, and an answer to a pull ahead of both. A checkpoint
// taken while the link is busy is not kept for its copy: read again when it begins, it goes as the copy it is
// (pushed), straight to its storage location, not through another node too though the storage location is not heard (no one asked for it)
TEST(push_copies_in_turn)
{
	PushingNode p(1, S);	// the link busy with values for 1 s
	TestNode &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() >= 3);
	const int b = n.link.burst_pieces();
	p.take(0);
	CHECK(p.d().replication.copies().size() == 1 && p.d().replication.copies()[0].to == st[0] && p.sent.empty());	// it waits
	p.t += S;
	p.drain();
	std::vector<std::pair<int, int>> each;
	for (int x : st)
		each.emplace_back(0, x);
	CHECK(p.begun() == each && p.sent.size() == st.size() * (size_t)b && p.d().replication.copies().size() == st.size());
	for (size_t k = 0; k < p.sent.size(); k++)	// one burst after another
		CHECK(std::get<1>(p.sent[k]) == st[k / (size_t)b]);
	// the link busy again (node 6 pulls step 0's hidden state again, 1 s of it): st[1] asks of its copy, then st[0] of
	// its, then node 5 pulls the whole
	p.sent.clear();
	const uint64_t busy_from = p.t;
	n.message(p.t, pull_from({ want(ValueName{ v_hidden, 0, 0, 0 }, PullMode::all) }, 6, 0));
	p.look();
	CHECK(n.uplink.free_at(p.t) >= p.t + S);	// its link up busy for a second, as it reckons
	n.message(p.t, p.ask(st[1], 0, b, 4));
	n.message(p.t, p.ask(st[0], 0, b, 4));
	{
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = ask_data({ ValueName{ v_checkpoint, 0, 0, 0 } });
		n.message(p.t, std::move(m));
	}
	p.look();
	CHECK(p.sent.empty());	// behind it
	p.t += S;
	p.drain();
	std::vector<int> to;
	for (const auto &[s, x, i] : p.sent)
		to.push_back(x);
	std::vector<int> want(to.size() - 8, 5);
	want.insert(want.end(), 4, st[0]);
	want.insert(want.end(), 4, st[1]);
	CHECK(to.size() > 8 && to == want && p.left.at({ 0, 5 }) >= busy_from + S);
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
		p.look();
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
// last stage's step as the node knows it: the coordinator takes a step as completed once it has its token), past those out or
// in flight; else the oldest such; else the newest to more storage locations; the bytes of two checkpoints at most held for the
// copies at once (given lately or being read). Steps 0 to 4 taken while the link is busy (the copy of step 0 to st[0]
// waiting); the last stage at 2; the storage locations ask nothing: once the link is free, step 2 (not 1: older than the newest of
// use) to st[1], then none (0 and 2 given); ask_after_ms after step 0's pieces left, 3 (past the last stage: the oldest
// first) to st[2], then 4 to st[3], and 4 to the others at once, its bytes held already (3's and 4's: two) while 3's are
// still held; step 1 to none
TEST(push_choose)
{
	PushingNode p(1, 5 * S);
	TestNode &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() == 4);
	for (int32_t step = 0; step <= 4; step++)
		p.take(step);
	CHECK(p.d().replication.copies().size() == 1 && p.d().replication.copies()[0].step == 0);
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
		p.io.at(u);
		p.look();
		while (at.size() < p.begun().size())
			at.push_back(u);
		if (!until3)
			until3 = until(3, st[2]);
		std::set<int32_t> held;		// its bytes kept: given lately (ask_after_ms since it left), or read for a copy
		for (const auto &[k, gone] : p.left)
			if (gone + after > u)
				held.insert(k.first);
		for (const auto &c : p.d().replication.copies())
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
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode s(layout, default_link, set, 3, io);	// stores shard 0, off it; node 4, on it, pushes
	s.start(1 * S, 1, layout.stores[3]);
	s.loaded(1 * S + 1, s.assignment().load_epoch(), true);
	const size_t bytes = 60000, max = (size_t)default_link.piece_max();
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
		for (const auto &[x, m] : io.sent()) {
			std::vector<PullItem> ws;
			if (m.h.type == MsgKind::pull && read_pull(m, ws))
				for (const PullItem &w : ws)
					any = any || w.name == ValueName{ v_checkpoint, 0, 0, step };
		}
		return any;
	};
	const std::vector<Msg> a = copy(0), b = copy(2), e = copy(4);
	CHECK(a.size() > 2 && a[0].h.part >> 16 == a.size());
	uint64_t t = 3 * S;
	s.message(t += ns_per_ms, Msg(a[0]));
	s.message(t += ns_per_ms, Msg(b[0]));
	for (int i = 0; i < 40; i++)	// a second goes on: woken as it asks
		io.at(t += 25 * ns_per_ms);
	const RequestDelivery &d = s.requests().at(1);
	CHECK(d.receiving.incoming(ValueName{ v_checkpoint, 0, 0, 0 }) && !d.receiving.incoming(ValueName{ v_checkpoint, 0, 0, 2 }) &&
	      s.counts().copies_refused == 1 && asked(0) && !asked(2));
	for (size_t i = 1; i < a.size(); i++)
		s.message(t += ns_per_ms, Msg(a[i]));
	CHECK(!d.receiving.incoming(ValueName{ v_checkpoint, 0, 0, 0 }) && io.flash.count({ 1, 0, 0 }) && io.flash.at({ 1, 0, 0 }).size() == bytes);
	s.message(t += ns_per_ms, Msg(e[0]));
	CHECK(d.receiving.incoming(ValueName{ v_checkpoint, 0, 0, 4 }) && s.counts().copies_refused == 1);
	CHECK(!io.logged("WRONG"));
}

// Where: a copy whose pieces waited behind the values is in flight until its storage location has asked nothing of it
// for failure_timeout_ms after the last of it left, though what is in flight is forgotten ask_after_ms after it left; then it ends
TEST(push_copy_clock)
{
	const uint64_t busy = 5 * S;	// the link up has values to send for that long
	PushingNode p(1, busy);
	TestNode &n = *p.n;
	const uint64_t begun = p.t;
	p.take(0);
	const int x = p.st[0];
	auto on = [&] {
		return std::any_of(p.d().replication.copies().begin(), p.d().replication.copies().end(), [&](const auto &k) { return k.to == x; });
	};
	CHECK(on());
	uint64_t u = p.t, left = 0;
	for (; u <= begun + busy + 2 * ms_ns(n.set.failure_timeout_ms) && on(); u += 25 * ns_per_ms) {
		n.tick(u);
		p.io.at(u);
		p.look();
		if (!left && std::any_of(p.sent.begin(), p.sent.end(), [&](const auto &e) { return std::get<1>(e) == x; }))
			left = u;
	}
	CHECK(left >= begun + busy && !on() && u >= left + ms_ns(n.set.failure_timeout_ms) && u <= left + ms_ns(n.set.failure_timeout_ms) + S);
	CHECK(!p.io.logged("WRONG"));
}

// Where: the shard's nodes share its storage locations out, each by its place among those ready and alive by number:
// with node 0 ready and alive too, node 4, the second, sends to the second and the fourth (by number); node 0 silent,
// of its shard, is asked for its record two poll periods on and does not answer within failure_timeout_ms: failed, node
// 4 sends the checkpoint whose copies go now to the others too
TEST(push_share_taken_over)
{
	PushingNode p(1);
	TestNode &n = *p.n;
	p.r0.ready = true;	// node 0 ready: its record of a new version
	p.r0.version++;
	p.r0.counter++;
	const uint64_t heard0 = p.t;	// node 0 last heard of
	n.message(p.t, record_msg(p.r0, 0));
	for (int32_t step = 0; step <= 2; step++)
		p.take(step);
	p.last_stage(2);
	p.drain();
	CHECK(!p.begins.empty());
	const uint64_t timeout = ms_ns(n.set.failure_timeout_ms), poll = ms_ns(n.set.poll_ms);
	uint64_t failed = 0;
	for (uint64_t u = p.t; u <= heard0 + timeout + 4 * poll; u += 25 * ns_per_ms) {	// node 0 heard of no more
		n.tick(u);
		p.io.give_reads(n, u);
		p.look();
		if (!failed && !contacts_of(n).alive(0))
			failed = u;
	}
	CHECK(failed > heard0 + 2 * poll + timeout && failed <= heard0 + 3 * poll + timeout + 25 * ns_per_ms);
	// with node 0 there, its share: the second and the fourth; once node 0 is taken to have failed, the checkpoint
	// whose copies go now (step 2) to the others too: each storage location given one copy of it
	std::map<std::pair<int, int>, int> copies;
	for (const auto &[s, x, w] : p.begins) {
		CHECK(w >= failed ? s == 2 : x == p.st[1] || x == p.st[3]);
		copies[{ s, x }]++;
	}
	for (int x : p.st)
		CHECK(copies[std::make_pair(2, x)] == 1);
	CHECK(!p.io.logged("WRONG"));
}
