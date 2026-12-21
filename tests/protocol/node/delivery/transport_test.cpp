// Tests of a node's questions through third nodes (protocol/node/delivery/transport.h).
#include "tests/protocol/harness.h"
#include "protocol/order.h"

using namespace protocol;

// A node asks a node through others too when that one does not hear it, as it shows: a question to it unanswered
// directly for two poll periods, or its direct message saying it does not hear this node though sent to for two
// periods; silence alone, and what others pass on from it (it says the other hears them, not that it hears this node),
// do not count. Then each question while relaying is shown to reach it (a message from it came through another within
// failure_timeout_ms), else once in failure_timeout_ms.
namespace {

// A node's transport (Transport) on its own: node 4's, of 2 stages of 2 shards and 8 nodes, started at 1 s; what it heard
// of the others taken as a node takes it from a message (Node::handle): straight, or passed on by another node, which
// is heard straight then
struct Rig {
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	NodeClock clock;
	Contacts contacts{ layout, set };
	Directory directory{ layout, 4 };
	int shard = 0;
	Uplink up{ default_link };
	Transport transport{ layout, default_link, set, 4, io, up, clock, contacts, directory, shard };
	Rig()
	{
		clock.event_at(1 * S);
		clock.start();
		io.attach(this, [this](uint64_t t) { clock.event_at(t); transport.pace(); }, up, default_link);	// woken, as a node is
	}
	~Rig() { io.detach(this); }
	Rig(const Rig &) = delete;
	Rig &operator=(const Rig &) = delete;
	// the transport's part of an event at t, as the device's runtime gives it (TestRuntime::at), and its end: what waits
	// for the link up goes at both, as at a node's event's (Node::Event)
	void at(uint64_t t)
	{
		clock.event_at(io.at(t));
		contacts.judge(clock.now());
		transport.pace();
	}
	void end() { transport.pace(); }
	// what the transport sent has gone, and is forgotten: what it sends next is what a test looks at
	void fresh()
	{
		io.settle();
		io.forget_sent();
	}
	// node x heard at t, which hears this node, passed on by `via` (-1: straight)
	void heard(uint64_t t, int x, int via)
	{
		at(t);
		if (via >= 0)
			contacts.heard_from(ReturnPath{ via, -1 }, false, t);
		contacts.heard_from(ReturnPath{ x, via }, true, t);
	}
};

}	// namespace

TEST(relay_direct)
{
	Rig g;
	auto relayed = [&](uint64_t t) {	// asks node 1 at t: sent through others too?
		g.fresh();
		g.at(t);
		Msg q = make_msg(MsgKind::pull, 1, 0, 0, 0);
		q.data = ask_data({ ValueName{ v_partial, 0, 1, 3 } });
		g.transport.ask_to(1, std::move(q));
		g.end();
		g.io.settle();
		bool through = false, straight = false;
		for (const auto &[to, m] : g.io.sent()) {
			through = through || (m.h.type == MsgKind::relay && m.h.pos == 1 && (to == 2 || to == 3));
			straight = straight || (m.h.type == MsgKind::pull && to == 1);
		}
		CHECK(straight);
		return through;
	};
	// nodes 1, 2, 3 heard directly at 2 s, saying they hear this node; then 2 and 3 every second, 1 only through 2
	for (int x : { 1, 2, 3 })
		g.heard(2 * S, x, -1);
	CHECK(!relayed(2 * S + 2));			// asked directly: its answer not yet due
	for (uint64_t t = 3; t <= 6; t++) {
		g.heard(t * S, 2, -1);
		g.heard(t * S, 3, -1);
		g.heard(t * S + 1, 1, 2);
		if (t == 3)
			CHECK(!relayed(3 * S + 2));	// unanswered directly a period
	}
	CHECK(g.contacts.alive(1) && g.contacts.of(1).heard == 6 * S + 1);
	CHECK(relayed(6 * S + 2));			// unanswered directly four periods, heard through 2 since: each question
	// nothing at all from node 1 after 6 s
	std::vector<bool> got;
	for (uint64_t t = 7; t <= 16; t++) {
		g.heard(t * S, 2, -1);
		g.heard(t * S, 3, -1);
		got.push_back(relayed(t * S + 2));
	}
	// asked at 7 s, not heard from since for failure_timeout_ms: failed
	CHECK(!g.contacts.alive(1));
	// heard through node 2 until 6 s + 1: through others at 7, 8, 9; then once in failure_timeout_ms (4 s) after the last
	// time, at 13
	CHECK(got == (std::vector<bool>{ true, true, true, false, false, false, true, false, false, false }));
}

// A question to a coordinator goes through others as one to a node does. A node that hears a coordinator only
// through other nodes asks it through others too (a node of stage 0 cut from the coordinator pulls the
// request); a coordinator not heard of for Settings::expire_s is forgotten.
TEST(relay_coordinator)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	const int cl = layout.N;	// the coordinator
	auto poll = [&](uint64_t t, int via) {	// a poll from the coordinator, which hears this node, directly or through `via`
		Msg m = make_msg(MsgKind::poll, 1, 0, -1, 0);
		m.h.src = cl;
		set_heard(m.h, true);
		if (via >= 0) {
			Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
			w.h.src = via;
			w.h.pos = 4;
			w.data = pack_inner(m);
			n.message(t, std::move(w));
		} else
			n.message(t, std::move(m));
	};
	auto node = [&](uint64_t t, int x) {
		NodeRecord r;
		r.shard = layout.home(x);
		r.ready = true;
		n.message(t, record_msg(r, x, 0));
	};
	auto relayed = [&](uint64_t t) {	// a period at t: it asks the coordinator for the request it lacks. Through others too?
		io.settle();
		io.forget_sent();
		n.tick(t);
		io.settle();
		bool through = false, straight = false;
		for (const auto &[to, m] : io.sent()) {
			through = through || (m.h.type == MsgKind::relay && m.h.pos == cl && (to == 2 || to == 3));
			straight = straight || (m.h.type == MsgKind::pull && to == cl);
		}
		CHECK(straight);
		return through;
	};
	// nodes 2 and 3 heard directly every second; the coordinator directly at 2 s, then only through node 2
	poll(2 * S, -1);
	for (uint64_t t = 2; t <= 6; t++) {
		node(t * S, 2);
		node(t * S, 3);
		if (t > 2)
			poll(t * S + 1, 2);
		if (t == 3)
			CHECK(!relayed(3 * S + 2));	// asked now: its answer not yet due
	}
	CHECK(contacts_of(n).of(cl).heard && contacts_of(n).of(cl).direct == 2 * S && contacts_of(n).of(cl).heard == 6 * S + 1);
	CHECK(relayed(6 * S + 2));	// asked at 3 s, unanswered directly since, heard through 2
	// heard directly again: directly only
	poll(7 * S, -1);
	CHECK(!relayed(7 * S + 2));
	// not heard of for expire_s: forgotten at the next period
	const uint64_t later = 7 * S + (uint64_t)(set.expire_s * 1e9);
	n.tick(later);
	CHECK(contacts_of(n).of(cl).heard);
	n.tick(later + 2 * S);
	CHECK(!contacts_of(n).of(cl).heard);
}

// That a node is heard directly says nothing of whether it hears this one. A node asks another through
// others too when what it asked it directly for two poll periods has not been heard, as far as the other said
// (heard_flag in what it sent directly; what others pass on from it does not count). What a node sends to a node or
// a coordinator says whether it heard that one directly within two periods; heard_flag is taken off a message before
// anything looks at its flags.
TEST(relay_heard)
{
	{
		Layout layout = ring_layout(2, 2, 8, 2);
		Settings set = settings_for_tests();
		FakeIo io;
		TestNode n(layout, default_link, set, 4, io);
		n.start(1 * S, 1, layout.stores[4]);
		n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
		std::map<int, uint32_t> counter;
		auto from = [&](uint64_t t, int x, bool heard_you, int via) {	// a record of node x, through via (-1: directly)
			NodeRecord r;
			r.shard = layout.home(x);
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter[x];
			Msg m = record_msg(r, x, 0);
			if (heard_you)
				m.h.flags |= heard_flag;
			if (via >= 0) {
				Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
				w.h.src = via;
				w.h.pos = 4;
				w.h.flags = heard_flag;	// node via hears this node
				w.data = pack_inner(m);
				n.message(t, std::move(w));
			} else
				n.message(t, std::move(m));
		};
		bool heard = false, heard_relays = true;	// what the question said: heard node 0, ... the relays
		auto relayed = [&](uint64_t t) {	// a period at t: it asks node 0, of its shard, for the request it lacks.
							// Through others too?
			io.settle();
			io.forget_sent();
			n.tick(t);
			io.settle();
			bool through = false, straight = false;
			for (const auto &[to, m] : io.sent())
				if (m.h.type == MsgKind::relay && m.h.pos == 0 && (to == 2 || to == 5)) {
					through = true;
					heard_relays = heard_relays && (m.h.flags & heard_flag);
				} else if (m.h.type == MsgKind::pull && to == 0) {
					straight = true;
					heard = (m.h.flags & heard_flag) != 0;
				}
			CHECK(straight);
			return through;
		};
		for (int x : { 0, 2, 5 })
			from(2 * S, x, true, -1);
		{	// node 2 pulls request 1, which this node lacks
			Msg q = make_msg(MsgKind::pull, 1, 0, 0, 0);
			q.h.src = 2;
			q.h.flags = heard_flag;
			q.data = ask_data({ ValueName{ v_request, 0, 0, 0 } });
			n.message(2 * S + 1, std::move(q));
		}
		CHECK(contacts_of(n).of(0).unheard == 0);
		CHECK(!relayed(2 * S + 2) && heard && contacts_of(n).of(0).unheard == 2 * S + 2);
		// from 3 s on node 0 is heard directly every second, but it does not hear this node, and says so
		for (uint64_t t = 3; t <= 5; t++) {
			for (int x : { 2, 5 })
				from(t * S, x, true, -1);
			from(t * S, 0, false, -1);
			if (t == 4)
				CHECK(!relayed(4 * S + 2));	// two periods after the first message to it: not past them
		}
		CHECK(contacts_of(n).of(0).unheard == 2 * S + 2 && contacts_of(n).of(0).direct == 5 * S);
		CHECK(relayed(5 * S + 2) && heard);	// past them: through others too, while heard directly
		// node 0 says it heard this node: directly only
		from(6 * S, 0, true, -1);
		CHECK(contacts_of(n).of(0).unheard == 0 && !relayed(6 * S + 2) && contacts_of(n).of(0).unheard == 6 * S + 2);
		// what node 2 passes on from node 0, saying it heard this node, does not count
		for (uint64_t t = 7; t <= 9; t++) {
			from(t * S, 0, false, -1);
			from(t * S + 1, 0, true, 2);
		}
		CHECK(contacts_of(n).of(0).unheard == 6 * S + 2 && contacts_of(n).of(0).direct == 9 * S);
		// relaying shown to reach it (node 2 passed on from it): through others, by node 2, heard directly within two
		// periods (at 9 s + 1, as the relay), which what it sends says (heard_flag); not node 5, heard at 5 s, failure_timeout_ms
		// ago and more: not one to ask through
		CHECK(relayed(9 * S + 2) && heard_relays);
		// a pull that came directly from node 0, which does not say it hears this node: the answer (not here) goes
		// directly and through others too; from node 2, which says so, directly only
		auto pulled = [&](uint64_t t, int x) {	// x pulls directly at t: answers to x, directly and through others
			Msg q = make_msg(MsgKind::pull, 1, 0, 0, 0);
			q.h.src = x;
			q.h.flags = x == 2 ? heard_flag : 0;
			q.data = ask_data({ ValueName{ v_partial, 0, 1, 3 } });
			io.settle();
			io.forget_sent();
			n.message(t, std::move(q));
			io.settle();
			std::pair<int, int> k{ 0, 0 };
			for (const auto &[to, m] : io.sent()) {
				k.first += to == x && m.h.type == MsgKind::record;
				k.second += m.h.type == MsgKind::relay && m.h.pos == x;
			}
			return k;
		};
		CHECK(pulled(9 * S + 4, 0) == std::make_pair(1, 1));
		CHECK(pulled(9 * S + 4 + ns_per_ms, 2) == std::make_pair(1, 0));	// once the first's answers have gone
		// a coordinator: its poll heard directly, the answer says so; two periods later (the request it lacks asked of
		// it), not
		Msg poll = make_msg(MsgKind::poll, 1, 0, 0, 0);
		poll.h.src = 8;
		poll.h.step = 1;
		io.settle();
		io.forget_sent();
		n.message(10 * S, std::move(poll));
		io.settle();
		CHECK(io.sent().size() == 1 && io.sent()[0].first == 8 && why_of(io.sent()[0].second) == rec_poll &&
		      (io.sent()[0].second.h.flags & heard_flag));
		io.settle();
		io.forget_sent();
		n.tick(12 * S + 1);
		io.settle();
		int to8 = 0, flagged8 = 0;
		for (const auto &[x, m] : io.sent())
			if (x == 8) {
				to8++;
				flagged8 += (m.h.flags & heard_flag) != 0;
			}
		CHECK(to8 >= 1 && flagged8 == 0);
		// heard_flag is taken off before the flags are looked at: records passed on, with it, are taken as such
		Msg of = passed_on_msg({ { 6, 2, true, (uint64_t)5 << 32 } }, 2);
		of.h.flags |= heard_flag;
		n.message(13 * S, std::move(of));
		CHECK(n.directory().version_of(6, n.assignment().version()) == (uint64_t)5 << 32 && n.directory()[6].shard == 2);
	}
}

// A coordinator heard back: a node asks a coordinator through others too while the coordinator, heard directly, does not
// say it hears this node; the coordinator says whether it hears a node in what it sends it
TEST(relay_heard_coordinator)
{
	{
		Layout layout = ring_layout(2, 2, 8, 2);
		Settings set = settings_for_tests();
		FakeIo io;
		TestNode n(layout, default_link, set, 4, io);
		n.start(1 * S, 1, layout.stores[4]);
		n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
		const int cl = layout.N;
		auto poll = [&](uint64_t t, bool heard_you) {	// a poll from the coordinator, directly
			Msg m = make_msg(MsgKind::poll, 1, 0, -1, 0);
			m.h.src = cl;
			if (heard_you)
				m.h.flags |= heard_flag;
			n.message(t, std::move(m));
		};
		auto relayed = [&](uint64_t t) {	// a period at t: it asks the coordinator for the request it lacks. Through others
							// too?
			io.settle();
			io.forget_sent();
			n.tick(t);
			io.settle();
			bool through = false, straight = false;
			for (const auto &[to, m] : io.sent()) {
				through = through || (m.h.type == MsgKind::relay && m.h.pos == cl);
				straight = straight || (m.h.type == MsgKind::pull && to == cl);
			}
			CHECK(straight);
			return through;
		};
		auto nodes = [&](uint64_t t) {	// nodes 2 and 3 heard directly, hearing this node
			for (int x : { 2, 3 }) {
				NodeRecord r;
				r.shard = layout.home(x);
				r.ready = true;
				Msg m = record_msg(r, x, 0);
				m.h.flags |= heard_flag;
				n.message(t, std::move(m));
			}
		};
		nodes(2 * S);
		poll(2 * S + 1, true);	// answered directly: unheard from then
		CHECK(contacts_of(n).of(cl).unheard == 2 * S + 1 && !relayed(2 * S + 2));
		// heard directly every second from 3 s on, but the coordinator does not say it hears this node
		for (uint64_t t = 3; t <= 5; t++) {
			nodes(t * S);
			poll(t * S + 1, false);
		}
		CHECK(contacts_of(n).of(cl).direct == 5 * S + 1 && contacts_of(n).of(cl).unheard == 2 * S + 1);
		CHECK(relayed(5 * S + 2));
		nodes(6 * S);
		poll(6 * S + 1, true);	// it says it does (the poll's answer starts a new count): directly only
		CHECK(contacts_of(n).of(cl).unheard == 6 * S + 1 && !relayed(6 * S + 2));
	}
	// the coordinator's messages say whether it heard the node directly within two periods
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestCoordinator c(layout, set, io, 8, coordinator_start(set, 1, { 5, 5 }, 4));
	c.start(1 * S);
	NodeRecord r;
	r.shard = layout.home(1);
	r.ready = true;
	c.message(2 * S, record_msg(r, 1));
	auto said = [&](uint64_t t) {	// the coordinator's question to node 1 in its period at t (the tokens it lacks) says it
					// heard node 1?
		io.settle();
		io.forget_sent();
		c.tick(t);
		io.settle();
		for (const auto &[to, m] : io.sent())
			if (to == 1 && m.h.type == MsgKind::pull)
				return (m.h.flags & heard_flag) != 0;
		CHECK(false);
		return false;
	};
	CHECK(said(3 * S));
	CHECK(!said(5 * S));
}

// The relay feature in the middle: a message for another node is passed on as this node's (its
// receiver answers through this node; a runtime would otherwise take this node's address for the
// asker's); one for this node is handled as if it came from the node inside, and the answer goes
// back the way it came; a relay inside a relay is not. A checkpoint or a KV cache passed on goes behind what else
// this node sends (In flight)
TEST(relay_middle)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	Request q;
	q.n_gen = 8;
	q.prompt.assign(1, 5);
	NodeRecord r2;	// node 2, of stage 1's rank 0: this node hands its steps' hidden states on to it
	r2.shard = 2;
	r2.ready = true;
	r2.version = 1u << 20;
	n.message(2 * S, record_msg(r2, 2));
	n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
	Msg pull = make_msg(MsgKind::pull, 1, 0, 0, 0);
	pull.h.attempt = make_attempt(1, -1);
	pull.h.src = 0;
	pull.data = ask_data({ ValueName{ v_request, 0, 0, 0 } });
	auto relayed = [&](int pos, const Msg &inner) {	// node 1 passes inner on to this node, for node pos
		Msg w = make_msg(MsgKind::relay, 0, 0, 0, 0);
		w.h.src = 1;
		w.h.pos = pos;
		w.data = pack_inner(inner);
		return w;
	};
	auto relay = [&](int pos, const Msg &inner) {	// ... at 3 s, or the device's time past it: what it sends, gone
		io.settle();
		io.forget_sent();
		n.message(std::max(3 * S, io.now), relayed(pos, inner));
		io.settle();
	};
	relay(6, pull);			// for node 6: passed on to it
	CHECK(io.sent().size() == 1 && io.sent()[0].first == 6 && io.sent()[0].second.h.type == MsgKind::relay && io.sent()[0].second.h.pos == 6 &&
	      io.sent()[0].second.h.src == 4 && io.sent()[0].second.data == pack_inner(pull));
	relay(4, pull);			// for this node: node 0 pulls the request, through node 1
	Msg inner;
	CHECK(io.sent().size() == 1 && io.sent()[0].first == 1 && io.sent()[0].second.h.type == MsgKind::relay && io.sent()[0].second.h.pos == 0);
	CHECK(unpack_inner(io.sent()[0].second.data, inner) && inner.h.type == MsgKind::request && inner.h.src == 4 &&
	      inner.h.bytes == inner.data.size());
	CHECK(contacts_of(n).of(0).heard == 3 * S && contacts_of(n).of(0).direct == 0 && contacts_of(n).of(1).direct == 3 * S);
	Msg twice = make_msg(MsgKind::relay, 0, 0, 0, 0);
	twice.h.src = 0;
	twice.h.pos = 4;
	twice.data = pack_inner(pull);
	relay(4, twice);
	CHECK(io.sent().empty());
	// a piece of a checkpoint or a KV cache passed on goes behind what else this node sends (In flight): with its link
	// up busy (what it sent before: its step 0's hidden state, 1.25 MB handed on to node 2, half a second of it), once all
	// that has left; a small message passed on goes in turn with the rest (lane now), ahead of such a piece though it came
	// after it
	step_done(n, 3 * S, 1, n.requests().at(1).request.kv_cache().version(), 0, std::vector<char>(1250000, 1));
	auto to6 = [&](const Msg &inner) {	// when what it passed on to node 6 left (0: not yet), and how many went before it
		const auto &out = io.sent_so_far();
		for (size_t i = 0; i < out.size(); i++)
			if (out[i].first == 6 && out[i].second.data == pack_inner(inner))
				return std::make_pair(io.sent_at(i), i);
		return std::make_pair(uint64_t{ 0 }, out.size());
	};
	for (MsgKind k : { MsgKind::checkpoint, MsgKind::kv_cache }) {
		Msg big = make_msg(k, 1, 0, 0, 0);
		big.h.src = 0;
		big.data.assign(default_link.piece_max(), 1);	// a piece's (every message is one datagram)
		const uint64_t from = io.now;
		io.forget_sent_so_far();
		n.message(from, relayed(6, big));
		CHECK(to6(big).first == 0);	// it waits for the link
		io.settle();
		const auto [left, before] = to6(big);
		CHECK(left >= from + 400 * ns_per_ms && before + 1 == io.sent_so_far().size());	// the last, the hidden state gone
		for (size_t i = 0; i < before; i++)
			CHECK(io.sent_so_far()[i].first == 2 && io.sent_so_far()[i].second.h.type == MsgKind::value);
		// busy again: node 2 pulls it, once it has left the link (else it is said to be in flight)
		n.message(std::max(io.now, io.link_free()), pull_from({ want(ValueName{ v_hidden, 0, 0, 0 }, PullMode::all) }, 2, 0));
	}
	{
		Msg big = make_msg(MsgKind::checkpoint, 1, 0, 0, 0);
		big.h.src = 0;
		big.data.assign(default_link.piece_max(), 2);
		io.forget_sent_so_far();
		n.message(io.now, relayed(6, big));
		n.message(io.now, relayed(6, pull));
		io.settle();
		CHECK(to6(pull).first > 0 && to6(pull).second + 1 == to6(big).second);	// the pull ahead of the piece
		io.forget_sent();
	}
	set.relay = false;		// the feature off
	relay(6, pull);
	CHECK(io.sent().empty());
}
