// The protocol's tests (main.cpp): multicast messages in pieces, and partial sums across access switches.
#include "tests/protocol/harness.h"

// A message larger than multicast_max goes in pieces, put together whatever order they come in; one lost, or of
// another message, leaves nothing; they wait a while and within a budget
void test_pieces()
{
	Msg m = make_msg((uint16_t)K_VALUE, 7, 3, 0, 8);
	m.h.src = 2;
	m.h.to = 5;
	m.h.attempt = 9;
	m.data.resize(250);
	for (size_t i = 0; i < m.data.size(); i++)
		m.data[i] = (char)i;
	CHECK(pieces_of(Msg(m), 250).size() == 1 && pieces_of(Msg(m), 250)[0].h.part == 0);
	const std::vector<Msg> ps = pieces_of(Msg(m), 100);
	CHECK(ps.size() == 3 && ps[0].h.part == (3u << 16) && ps[2].h.part == (3u << 16 | 2) && ps[2].data.size() == 50);
	CHECK(ps[1].h.req_id == 7 && ps[1].h.src == 2 && ps[1].data[0] == 100);
	auto whole = [&](const std::optional<Msg> &w) {
		return w && w->data == m.data && w->h.part == 0 && w->h.bytes == 250 && w->h.req_id == 7 && w->h.src == 2 && w->h.to == 5 &&
		       w->h.attempt == 9;
	};
	{
		Pieces p;
		CHECK(!p.add(1, Msg(ps[2])) && !p.add(2, Msg(ps[0])) && !p.add(3, Msg(ps[0])));	// out of order, doubled
		CHECK(p.messages() == 1 && p.bytes() == 150);
		CHECK(whole(p.add(4, Msg(ps[1]))) && p.messages() == 0 && p.bytes() == 0 && p.whole == 1);
		Msg w = m;
		w.h.bytes = 250;
		CHECK(whole(p.add(5, std::move(w))) && p.whole == 1);	// a whole message: as it is
	}
	{	// one lost: given up after KEEP_NS
		Pieces p;
		CHECK(!p.add(1, Msg(ps[0])) && !p.add(2, Msg(ps[1])) && p.messages() == 1 && p.bytes() == 200);
		Msg other = ps[0];
		other.h.req_id = 8;
		CHECK(!p.add(Pieces::KEEP_NS + 1, Msg(other)) && p.given_up == 0 && p.messages() == 2);
		CHECK(!p.add(Pieces::KEEP_NS + 2, Msg(other)) && p.given_up == 1 && p.messages() == 1 && p.bytes() == 100);
	}
	{	// pieces of another message under the same name (its header otherwise not the same): the first's go
		Pieces p;
		Msg a = ps[0];
		a.h.aux2 = 10;
		CHECK(!p.add(1, std::move(a)) && !p.add(2, Msg(ps[1])) && p.given_up == 1 && !p.add(3, Msg(ps[2])));
		CHECK(whole(p.add(4, Msg(ps[0]))));
	}
	{	// pieces that do not fit: none given
		Pieces p;
		Msg beyond = ps[0], alone = ps[0];
		beyond.h.part = 3u << 16 | 3;
		alone.h.part = 1u << 16;
		CHECK(!p.add(1, std::move(beyond)) && !p.add(2, std::move(alone)) && p.wrong == 2 && p.messages() == 0);
		std::vector<Msg> qs = pieces_of(Msg(m), 100);
		qs[1].data.resize(90);	// a middle piece shorter
		CHECK(!p.add(3, Msg(qs[0])) && !p.add(4, Msg(qs[1])) && !p.add(5, Msg(qs[2])) && p.wrong == 3 && p.messages() == 0 && p.bytes() == 0);
	}
	{	// over the budget: the oldest message's pieces go; the last piece of one needs no room
		Pieces p;
		std::vector<std::vector<Msg>> big;
		for (uint32_t r = 0; r < 4; r++) {
			Msg b = m;
			b.h.req_id = r;
			b.data.assign(Pieces::BUDGET / 2, (char)r);
			big.push_back(pieces_of(std::move(b), Pieces::BUDGET / 4 + 1));
		}
		for (int r = 0; r < 3; r++)
			CHECK(!p.add(1 + r, Msg(big[r][0])));
		CHECK(p.messages() == 3 && p.given_up == 0);
		CHECK(!p.add(4, Msg(big[3][0])) && p.messages() == 3 && p.given_up == 1 && p.bytes() == 3 * (Pieces::BUDGET / 4 + 1));
		CHECK(!p.add(5, Msg(big[0][1])) && p.given_up == 2 && p.messages() == 3);	// its first piece gone: the next oldest's go
		const std::optional<Msg> w = p.add(6, Msg(big[2][1]));
		CHECK(w && w->h.req_id == 2 && w->data == std::vector<char>(Pieces::BUDGET / 2, 2) && p.given_up == 2);
	}
	{	// a node: its partial sum multicast in pieces of multicast_max; the other shard's put together
		Layout lay = layout_of(2, 2, 8, 2, 0);
		lay.set.guard = false;
		lay.set.multicast_max = 2;
		FakeIo io;
		NodeProtocol n(lay, 4, io);	// shard 0: stage 0, with shard 1
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.have = { 70 };
		n.message(2 * S, request_msg(q, make_attempt(1, -1), 8));
		RequestState &c = n.requests.at(1);
		CHECK(c.computing.on && c.computing.step == 0);
		n.partial_out(2 * S + 1, n.load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		CHECK(io.mc.size() == 2 && io.mc[0].data == (std::vector<char>{ 3, 1 }) && io.mc[1].data == std::vector<char>{ 1 });
		CHECK(io.mc[1].h.part == (2u << 16 | 1) && n.counts.pushed == 1 && n.counts.pushed_bytes == 3);
		Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
		set_name(v.h, Name{ V_PARTIAL, 0, 1, 0 });
		v.h.attempt = make_attempt(1, -1);
		v.h.src = 5;
		v.data = { 4, 1, 1 };
		const std::vector<Msg> vs = pieces_of(std::move(v), 2);
		n.message(2 * S + 2, Msg(vs[1]));
		CHECK(io.adds.empty() && n.pieces.messages() == 1);
		n.message(2 * S + 3, Msg(vs[0]));
		CHECK(io.adds.size() == 1 && io.adds[0].partials == (std::vector<std::vector<char>>{ { 3, 1, 1 }, { 4, 1, 1 } }) && n.pieces.whole == 1);
	}
}

// The access switches do not route multicast (push.cpp): a partial sum is multicast only when a node of the
// stage is under the sender's switch, and the same datagrams go to each node of the stage under another; a
// multicast still on its way keeps an answer only from the nodes under the sender's switch. 2 stages of 2
// shards, 8 nodes: node 4 (shard 0, stage 0) under switch 1 with stage 1's nodes, stage 0's others under
// switch 0.
void test_push_across_switches()
{
	Layout lay = layout_of(2, 2, 8, 2, 0);
	lay.set.guard = false;
	lay.set.multicast_max = 2;
	lay.leaf = { 0, 0, 1, 1, 1, 0, 1, 1 };
	for (const bool three : { false, true }) {	// node 3 (switch 1) on shard 1 too
		FakeIo io;
		NodeProtocol n(lay, 4, io);
		n.start(1 * S, 1, lay.stores[4]);
		n.loaded(1 * S + 1, n.load_epoch, true);
		CHECK(n.switches);
		uint64_t t = 2 * S;
		uint32_t counter = 0;
		auto told = [&](int x, int shard) {
			Record r;
			r.shard = shard;
			r.ready = true;
			r.version = 1u << 20;
			r.counter = ++counter;
			n.message(++t, record_msg(r, x));
		};
		told(0, 0);
		told(1, 1);
		told(5, 1);
		if (three)
			told(3, 1);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.have = { 70 };
		n.message(++t, request_msg(q, make_attempt(1, -1), 8));
		RequestState &c = n.requests.at(1);
		CHECK(c.computing.on && c.computing.step == 0);
		io.out.clear();
		n.partial_out(++t, n.load_epoch, 1, c.state.version, 0, 0, { 3, 1, 1 });
		// without node 3 no node of the stage is under this node's switch: not multicast
		CHECK(io.mc.size() == (three ? 2u : 0u));
		CHECK(io.out.size() == 4 && io.out[0].first == 1 && io.out[1].first == 1 && io.out[2].first == 5 && io.out[3].first == 5);
		CHECK(io.out[0].second.data == (std::vector<char>{ 3, 1 }) && io.out[1].second.data == std::vector<char>{ 1 });
		CHECK(io.out[1].second.h.part == (2u << 16 | 1) && io.out[3].second.h.src == 4);
		CHECK(n.counts.pushed == (three ? 3u : 2u) && n.counts.pushed_bytes == (three ? 9u : 6u));
		CHECK(n.counts.pushed_away == 2 && n.counts.pushed_away_bytes == 6);
		// what a node of shard 1 sends of its partial sum: a multicast (node 0 is under its switch), and to this node
		CHECK(n.partial_fan(1) == 2);
		auto pull = [&](int x) {
			Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
			m.h.attempt = make_attempt(1, -1);
			m.h.src = x;
			m.data = pack_names({ Name{ V_PARTIAL, 0, 0, 0 } });
			io.out.clear();
			n.message(++t, std::move(m));
			return io.out.size() == 1 && io.out[0].first == x && value_name(io.out[0].second.h) == Name{ V_PARTIAL, 0, 0, 0 };
		};
		CHECK(!pull(5) && io.out.empty());	// its copy is on its way
		CHECK(pull(0));			// switch 0: neither a copy nor the multicast
		CHECK(pull(7) == !three);	// switch 1: the multicast (when there was one) on its way
	}
}
