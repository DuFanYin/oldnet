// Tests of a checkpoint's copies to its storers (protocol/node/delivery/checkpoint_replication.h).
#include "tests/protocol/harness.h"

using namespace base;
using namespace protocol;

namespace {

struct Pusher {
	Layout lay;
	Settings set;
	FakeIo io;
	std::unique_ptr<Node> n;
	std::vector<int> st;
	uint64_t t = 2 * S + 1;
	NodeRecord r0;	// node 0's
	explicit Pusher(int every)
	{
		lay = ring_layout(2, 2, 8, 3, 0);
		set = settings_for_tests();
		set.assign_guard = false;
		set.checkpoint_every = every;
		n = std::make_unique<Node>(lay, default_link, set, 4, io, io);
		n->start(1 * S, 1, lay.stores[4]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		r0.shard = 0;
		r0.ready = true;
		r0.version = 1u << 20;
		n->message(2 * S, record_msg(r0, 0));
		st = n->directory().storers_off(0);
		std::sort(st.begin(), st.end());
		n->message(2 * S, request_msg(q, make_attempt(1, -1), 8));
		StepResult d;
		d.hidden = { 1 };
		n->done(t, n->membership().load_epoch(), 1, c().state.version(), 0, std::move(d));
		io.out.clear();
	}
	NodeRequest &c() { return ProtocolTest::requests(*n).at(1); }
	void take(int32_t step)	// its checkpoint at that step
	{
		ProtocolTest::done(c().state) = step;
		ProtocolTest::saving(c().state) = step;
		n->snapshot_ready(t, n->membership().load_epoch(), 1, c().state.version(), c().state.n_past(), std::vector<char>(60000, (char)(7 + step)));
	}
	// the checkpoints' pieces sent since the last look: (step, to, index), in the order sent
	std::vector<std::tuple<int, int, int>> sent;
	void look()
	{
		for (const auto &[x, m] : io.out)
			if (m.h.type == K_CHECKPOINT && m.h.to == 0 && m.h.part)
				sent.emplace_back((int)m.h.step, x, (int)(m.h.part & 0xffff));
		io.out.clear();
	}
	void drain()	// the link free until nothing waits, the storage reading at once
	{
		for (int i = 0; i < 1000 && (!n->transport().up.queued().empty() || !io.reads.empty()); i++) {
			io.give_reads(*n, t);
			if (!n->transport().up.queued().empty())
				n->woken(std::max(n->transport().up.free_at(), t));
			look();
		}
		t = std::max(t, n->transport().up.free_at());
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
		w.name = ValueName{ V_CHECKPOINT, 0, 0, step };
		w.how = WANT_THESE;
		w.count = (uint16_t)pieces_in(io.flash.at({ 1, 0, step }).size(), default_link.datagram_max);
		w.first = (uint16_t)first;
		w.pieces.assign((size_t)(count + 7) / 8, 0);
		for (int k = 0; k < count; k++)
			w.pieces[(size_t)k / 8] |= (uint8_t)(1u << (k % 8));
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = src;
		m.h.aux = 1;
		m.data = pull_data({ w });
		return m;
	}
};

}	// namespace

// Take and keep: a pusher's link serves its copies in the order begun, behind everything else it sends. A copy begins
// once none on its way has pieces waiting (the link has room): while the link is busy, the first waits alone; then each
// storer's in turn, one after another, none held back by one whose storer asks nothing. What storers ask of copies
// begun before goes ahead of what they ask of those begun after, and an answer to a pull ahead of both. A checkpoint
// taken while the link is busy is not kept for its copy: read again when it begins, it goes as the copy it is
// (pushed), straight to its storer, not through another node too though the storer is not heard (no one asked for it)
void test_push_copies_in_turn()
{
	Pusher p(1);
	Node &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() >= 3);
	const int b = n.link.burst_pieces();
	ProtocolTest::transport(n).up.set_free_at(p.t + 5 * S);	// the link busy with values for 5 s
	p.take(0);
	CHECK(p.c().replication.copies().size() == 1 && p.c().replication.copies()[0].to == st[0] && n.transport().up.queued().size() == (size_t)b);
	p.t += 5 * S;
	p.drain();
	std::vector<std::pair<int, int>> each;
	for (int x : st)
		each.emplace_back(0, x);
	CHECK(p.begun() == each && p.sent.size() == st.size() * (size_t)b && p.c().replication.copies().size() == st.size());
	for (size_t k = 0; k < p.sent.size(); k++)	// one burst after another
		CHECK(std::get<1>(p.sent[k]) == st[k / (size_t)b]);
	// the link busy again: st[1] asks of its copy, then st[0] of its, then node 5 pulls the whole
	p.sent.clear();
	ProtocolTest::transport(n).up.set_free_at(p.t + S);
	n.message(p.t, p.ask(st[1], 0, b, 4));
	n.message(p.t, p.ask(st[0], 0, b, 4));
	{
		Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 5;
		m.data = ask_data({ ValueName{ V_CHECKPOINT, 0, 0, 0 } });
		n.message(p.t, std::move(m));
	}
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
	// to st[0] begins, read again, and goes straight; node 0 is heard, st[0] never directly (direct_both_ways)
	p.set.direct_both_ways = true;
	p.sent.clear();
	ProtocolTest::transport(n).up.set_free_at(p.t + S);
	n.message(p.t, p.ask(st[2], 0, b, 4));
	p.take(1);
	CHECK(!n.transport().up.bytes(1, ValueName{ V_CHECKPOINT, 0, 0, 1 }) && p.io.reads.empty());
	const uint64_t answered = n.counts().checkpoints_answered, pushed = n.counts().checkpoints_pushed_bytes;
	for (uint64_t u = p.t; u <= p.t + 3 * S; u += 100 * MS)
		n.message(u, record_msg(p.r0, 0));
	p.t += 3 * S;
	int relayed = 0;
	for (int i = 0; i < 1000 && (!n.transport().up.queued().empty() || !p.io.reads.empty()); i++) {
		p.io.give_reads(n, p.t);
		if (!n.transport().up.queued().empty())
			n.woken(std::max(n.transport().up.free_at(), p.t));
		for (const auto &[x, m] : p.io.out)
			relayed += m.h.type == K_RELAY;
		p.look();
	}
	CHECK(std::find(p.begun().begin(), p.begun().end(), std::make_pair(1, st[0])) != p.begun().end() && relayed == 0 &&
	      n.counts().checkpoints_answered == answered && n.counts().checkpoints_pushed_bytes > pushed);
	p.set.direct_both_ways = false;
	CHECK(!p.io.logged("WRONG"));
}

// Take and keep: the checkpoint whose copies go next: the newest that can become the common checkpoint now (up to the
// last stage's step as the pusher knows it: the client takes a step as common once it has its token), past those out or
// on their way; else the oldest such; else the newest to more storers; the bytes of two checkpoints at most held for the
// copies at once (given lately or being read). Steps 0 to 4 taken while the link is busy (the copy of step 0 to st[0]
// waiting); the last stage at 2; the storers ask nothing: once the link is free, step 2 (not 1: older than the newest of
// use) to st[1], then none (0 and 2 given); ask_after_ms after step 0's pieces left, 3 (past the last stage: the oldest
// first) to st[2], then 4 to st[3], and 4 to the others at once, its bytes held already (3's and 4's: two) while 3's are
// still held; step 1 to none
void test_push_choose()
{
	Pusher p(1);
	Node &n = *p.n;
	const std::vector<int> &st = p.st;
	CHECK(st.size() == 4);
	ProtocolTest::transport(n).up.set_free_at(p.t + 5 * S);
	for (int32_t step = 0; step <= 4; step++)
		p.take(step);
	CHECK(p.c().replication.copies().size() == 1 && p.c().replication.copies()[0].step == 0);
	p.c().peers.heard_top(2);	// the last stage has done step 2
	p.t += 5 * S;
	p.drain();
	CHECK(p.begun() == (std::vector<std::pair<int, int>>{ { 0, st[0] }, { 2, st[1] } }));
	const uint64_t after = ms_ns(n.set.ask_after_ms);
	auto until = [&](int32_t step, int x) {
		const Uplink::OutgoingBulk *o = n.transport().up.going_of({ 1, ValueName{ V_CHECKPOINT, 0, 0, step }, x });
		return o ? o->until : 0;
	};
	const uint64_t until0 = until(0, st[0]), until2 = until(2, st[1]);
	CHECK(until0 > 0 && until2 >= until0 && until2 + after < until0 + 2 * after);
	p.sent.clear();
	std::vector<uint64_t> at;	// when each copy begun went
	uint64_t until3 = 0;
	bool two = true;
	for (uint64_t u = p.t; u <= p.t + 3 * S; u += 25 * MS) {
		n.tick(u);
		p.io.give_reads(n, u);
		if (n.transport().up.free_at() <= u)
			n.woken(u);
		p.look();
		while (at.size() < p.begun().size())
			at.push_back(u);
		if (!until3)
			until3 = until(3, st[2]);
		std::set<int32_t> held = n.transport().up.checkpoints_given(1, 0, u, after);
		for (const auto &c : p.c().replication.copies())
			if (n.checkpoints().read_for_copy_to(1, 0, c.step, c.to))
				held.insert(c.step);
		two = two && held.size() <= 2;
	}
	const std::vector<std::pair<int, int>> v = p.begun();
	CHECK(two && v == (std::vector<std::pair<int, int>>{ { 3, st[2] }, { 4, st[3] }, { 4, st[0] }, { 4, st[1] }, { 4, st[2] } }));
	CHECK(at.size() == 5 && at[0] >= until0 + after && at[0] <= until0 + after + 50 * MS && at[4] <= at[0] + 150 * MS &&
	      until3 > at[0] && until3 + after > at[4]);
	CHECK(!p.io.logged("WRONG"));
}

// Take and keep: a storer takes a copy only if its storage has room for it after what waits to be written and the
// copies coming to it. With room for one copy coming: the first's pieces taken and the rest asked; a second's not, nor
// asked for; once the first is whole (put, written at once here), a third taken
void test_copy_room()
{
	Layout lay = ring_layout(2, 2, 8, 2, 0);
	Settings set = settings_for_tests();
	set.assign_guard = false;
	FakeIo io;
	Node s(lay, default_link, set, 3, io, io);	// stores shard 0, off it; node 4, on it, pushes
	s.start(1 * S, 1, lay.stores[3]);
	s.loaded(1 * S + 1, s.membership().load_epoch(), true);
	const size_t bytes = 60000, max = (size_t)default_link.datagram_max;
	io.flash_room = pieces_in(bytes, max) * max;
	auto copy = [&](int32_t step) {	// node 4's copy of X(0, step), in pieces
		Msg m = make_msg((uint16_t)K_CHECKPOINT, 1, 0, 0, 0);
		m.h.attempt = make_attempt(1, -1);
		m.h.src = 4;
		name_value(m.h, ValueName{ V_CHECKPOINT, 0, 0, step });
		m.data.assign(bytes, (char)(1 + step));
		return pieces_of(std::move(m), max);
	};
	auto asked = [&](int32_t step) {	// pulls of X(0, step) sent since the last look
		bool any = false;
		for (const auto &[x, m] : io.out) {
			std::vector<PullItem> ws;
			if (m.h.type == K_PULL && read_pull(m, ws))
				for (const PullItem &w : ws)
					any = any || w.name == ValueName{ V_CHECKPOINT, 0, 0, step };
		}
		return any;
	};
	const std::vector<Msg> a = copy(0), b = copy(2), d = copy(4);
	CHECK(a.size() > 2 && a[0].h.part >> 16 == a.size());
	uint64_t t = 3 * S;
	s.message(t += MS, Msg(a[0]));
	s.message(t += MS, Msg(b[0]));
	for (int i = 0; i < 40; i++)
		s.woken(t += 25 * MS);
	const NodeRequest &c = s.requests().at(1);
	CHECK(c.values.coming(ValueName{ V_CHECKPOINT, 0, 0, 0 }) && !c.values.coming(ValueName{ V_CHECKPOINT, 0, 0, 2 }) &&
	      s.counts().copies_refused == 1 && asked(0) && !asked(2));
	for (size_t i = 1; i < a.size(); i++)
		s.message(t += MS, Msg(a[i]));
	CHECK(!c.values.coming(ValueName{ V_CHECKPOINT, 0, 0, 0 }) && io.flash.count({ 1, 0, 0 }) && io.flash.at({ 1, 0, 0 }).size() == bytes);
	s.message(t += MS, Msg(d[0]));
	CHECK(c.values.coming(ValueName{ V_CHECKPOINT, 0, 0, 4 }) && s.counts().copies_refused == 1);
	CHECK(!io.logged("WRONG"));
}

// Take and keep: a copy whose pieces waited behind the values is on its way until its storer has asked nothing of it
// for gone_ms after the last of it left, though what is on its way is forgotten ask_after_ms after it left; then it ends
void test_push_copy_clock()
{
	Pusher p(1);
	Node &n = *p.n;
	const uint64_t busy = 5 * S;	// the link up has values to send for that long
	ProtocolTest::transport(n).up.set_free_at(p.t + busy);
	const uint64_t begun = p.t;
	p.take(0);
	const int x = p.st[0];
	auto on = [&] {
		return std::any_of(p.c().replication.copies().begin(), p.c().replication.copies().end(), [&](const auto &k) { return k.to == x; });
	};
	CHECK(on());
	uint64_t u = p.t, left = 0;
	for (; u <= begun + busy + 2 * ms_ns(n.set.gone_ms) && on(); u += 25 * MS) {
		n.tick(u);
		if (n.transport().up.free_at() <= u)
			n.woken(u);
		p.look();
		if (!left && std::any_of(p.sent.begin(), p.sent.end(), [&](const auto &e) { return std::get<1>(e) == x; }))
			left = u;
	}
	CHECK(left >= begun + busy && !on() && u >= left + ms_ns(n.set.gone_ms) && u <= left + ms_ns(n.set.gone_ms) + S);
	CHECK(!n.transport().up.pushed({ 1, ValueName{ V_CHECKPOINT, 0, 0, 0 }, x }));
	CHECK(!p.io.logged("WRONG"));
}

// Take and keep: a node that becomes its shard's pusher (the node ahead of it, which pushed, gone) sends the newest
// checkpoint it holds up to the last stage's step to each storer in turn, though it takes none then
void test_push_new_pusher()
{
	Pusher p(1);
	Node &n = *p.n;
	NodeRequest &c = p.c();
	PeerStatus ahead;	// node 0, on the shard too, two steps ahead: it pushes
	ahead.attempt = c.attempt;
	ahead.usable = true;
	ahead.done = 4;
	ahead.at = p.t;
	c.peers.record_in(0, ahead);
	for (int32_t step = 0; step <= 2; step++)
		p.take(step);
	p.drain();
	CHECK(!pushes_by_record(n, c, n.id, true) && p.sent.empty() && c.replication.copies().empty());
	c.peers.heard_top(2);	// the last stage has done step 2
	const uint64_t until = p.t + 4 * ms_ns(n.set.poll_ms);
	for (uint64_t u = p.t; u <= until; u += 25 * MS) {	// node 0 heard of no more
		n.tick(u);
		p.io.give_reads(n, u);
		if (n.transport().up.free_at() <= u)
			n.woken(u);
		p.look();
	}
	CHECK(pushes_by_record(n, c, n.id, true));
	const std::vector<std::pair<int, int>> v = p.begun();
	CHECK(v.size() == p.st.size());
	for (size_t k = 0; k < v.size() && k < p.st.size(); k++)
		CHECK(v[k] == std::make_pair(2, p.st[k]));
	CHECK(!p.io.logged("WRONG"));
}
