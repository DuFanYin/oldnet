// Tests of pulling a shard's weights into a node's storage (protocol/node/delivery/shard_pulling.h) and of giving them
// (BulkGiving::give_shard_range).
#include "tests/protocol/harness.h"

using namespace protocol;

namespace {

// range r of shard q, pieces [from, to) of its `count`, asked by piece (PullMode::these), as a taker asks
PullItem range_pieces(int q, int r, int count, int from, int to)
{
	PullItem w;
	w.name = ValueName{ v_shard, 0, q, r };
	w.how = PullMode::these;
	w.count = (uint16_t)count;
	w.first = (uint16_t)from;
	w.pieces.assign((size_t)(to - from + 7) / 8, 0);
	for (int i = from; i < to; i++)
		w.pieces[(size_t)(i - from) / 8] |= (uint8_t)(1u << ((i - from) % 8));
	return w;
}

int pieces_wanted(const PullItem &w)
{
	int n = 0;
	for (int i = w.first; i < w.count; i++)
		n += w.wants(i);
	return n;
}

// 1 stage of 2 shards, 14 nodes: node n on shard n mod 2, its storage holding that shard alone. Node 1 (shard 1) is to
// load shard 0, which the seven even nodes hold: on links of 20 Mbit up and 100 down it pulls of five at once
// (Link::bulk_holders). Its records say the holders it hears are there
struct Pull {
	Layout layout = ring_layout(1, 2, 14, 1);
	Settings set = settings_for_tests();
	FakeIo io;
	TestNode n{ layout, default_link, set, 1, io };
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	int ranges;

	explicit Pull(int ranges_, std::vector<int> holders = { 0, 2, 4, 6, 8, 10, 12 }) : ranges(ranges_)
	{
		io.shard_size = (uint64_t)ranges * default_link.shard_range_bytes() - 1000;	// the last range a little short
		n.start(1 * S, 1, layout.stores[1]);
		n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
		for (int x : holders)
			heard(x);
	}
	uint64_t next() { return t = std::max(t, io.now) + 1; }
	void heard(int x)	// holder x's record: on shard 0, ready
	{
		NodeRecord r;
		r.shard = 0;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		n.message(next(), record_msg(r, x));
	}
	void assigned() { n.message(next(), assign_msg(0, n.assignment().version(), layout.N, {})); }	// node 0's coordinator endpoint's
	void tick(uint64_t at)
	{
		t = std::max(t, at);
		n.tick(next());
	}
	// the ranges coming, by the holder each is begun of
	std::map<int, std::vector<int>> coming() const
	{
		std::map<int, std::vector<int>> out;
		for (int r = 0; r < ranges; r++)
			if (const int x = n.shard_pulling().holder_of(r); x >= 0)
				out[x].push_back(r);
		return out;
	}
	// what was asked of the holders since the last look: (holder, item) of each pull of a range
	std::vector<std::pair<int, PullItem>> asks()
	{
		io.settle();
		std::vector<std::pair<int, PullItem>> out;
		for (const auto &[x, m] : io.sent())
			if (m.h.type == MsgKind::pull && !m.h.request_id) {
				std::vector<PullItem> items;
				CHECK(read_pull(m, items));
				for (const PullItem &w : items)
					if (w.name.kind == v_shard)
						out.push_back({ x, w });
			}
		io.forget_sent();
		return out;
	}
	// range r of shard 0, whole, from holder x: its pieces as a holder sends them
	void range(int x, int r)
	{
		const uint64_t range = default_link.shard_range_bytes(), bytes = r + 1 < ranges ? range : io.shard_size - (uint64_t)r * range;
		Msg h = make_msg(MsgKind::shard, 0, 0, 0, 0);
		encode(h.h, BulkHeader{ ValueName{ v_shard, 0, 0, r } });
		h.h.src = x;
		for (Msg &p : pieces_of(h.h, std::vector<char>(bytes, 'w'), default_link.piece_max()))
			n.message(next(), std::move(p));
	}
	// holder x gives none of range r now: why (not_stored; queued, given in its turn in about wait_ms)
	void none(int x, int r, int32_t why, uint32_t wait_ms = 0)
	{
		Msg m = make_msg(MsgKind::shard, 0, 0, 0, 0);
		encode(m, NotGiven{ ValueName{ v_shard, 0, 0, r }, why, wait_ms });
		m.h.src = x;
		n.message(next(), std::move(m));
	}
};

std::vector<int> all_of(const std::map<int, std::vector<int>> &m)
{
	std::vector<int> v;
	for (const auto &[k, rs] : m)
		v.insert(v.end(), rs.begin(), rs.end());
	std::sort(v.begin(), v.end());
	return v;
}

}	// namespace

// A shard a node's storage does not hold, pulled of the nodes that hold it before it loads: a range of each of five of
// the seven at once (its link down takes five links up), every range of one node, begun as the pull begins. A range
// whole goes to the storage and, at once, not at a tick, the next is begun, while fewer than two wait to be written; as
// one is written, the next. The shard is loaded only once every range is written, and its storage holds it then
TEST(shard_pulled_of_several)
{
	Pull p(8);
	p.assigned();
	CHECK(p.n.assignment().shard() == 0 && !p.n.assignment().ready() && p.io.loaded_shards == (std::vector<int>{ 1 }));
	const auto first = p.coming();
	CHECK(first.size() == 5 && all_of(first) == (std::vector<int>{ 0, 1, 2, 3, 4 }));
	for (const auto &[x, rs] : first)
		CHECK(x % 2 == 0 && rs.size() == 1);
	for (const auto &[x, rs] : first)
		p.range(x, rs[0]);
	// the first whole began range 5 (one waited to be written); from the second on two did
	CHECK(p.io.range_writes.size() == 5 && p.io.loaded_shards == (std::vector<int>{ 1 }) && all_of(p.coming()) == (std::vector<int>{ 5 }));
	p.tick(3 * S);
	CHECK(all_of(p.coming()) == (std::vector<int>{ 5 }));	// five wait to be written
	for (const auto &[q, r] : p.io.range_writes)
		p.n.shard_written(p.next(), q, r);
	const auto then = p.coming();
	CHECK(all_of(then) == (std::vector<int>{ 5, 6, 7 }) && then.size() == 3);
	for (const auto &[x, rs] : then)
		p.range(x, rs[0]);
	CHECK(p.io.range_writes.size() == 8 && p.coming().empty());
	for (size_t i = 5; i < p.io.range_writes.size(); i++) {
		CHECK(p.io.loaded_shards == (std::vector<int>{ 1 }) && !p.io.shards_stored.count(0));
		const auto [q, r] = p.io.range_writes[i];
		p.n.shard_written(p.next(), q, r);
	}
	CHECK(p.io.loaded_shards == (std::vector<int>{ 1, 0 }) && p.io.shards_stored == (std::set<int>{ 0 }) && p.n.assignment().stores(0) &&
	      p.io.logged("pulled shard 0") && p.n.counts().shard_ranges_pulled == 8);
	p.n.loaded(p.next(), p.n.assignment().load_epoch(), true);
	CHECK(p.n.assignment().ready() && p.n.assignment().shard() == 0);
}

// A range begun is asked by piece from its first (its pieces known: no burst of its holder's waited for), of the holder it
// is begun of, as much at once as the node's link down's window lets be asked and not come
TEST(shard_range_asked_by_piece)
{
	Pull p(8);
	p.assigned();
	const auto first = p.coming();
	const auto asks = p.asks();
	const int count = (int)pieces_in(default_link.shard_range_bytes(), default_link.piece_max());
	std::map<int, int> began;	// by range: the first piece its first ask wants
	int pieces = 0;
	for (const auto &[x, w] : asks) {
		CHECK(w.how == PullMode::these && w.count == count && first.count(x) && first.at(x) == std::vector<int>{ w.name.step },
		      std::format("range {} of {}: {} pieces from {}", w.name.step, x, w.count, w.first));
		if (began.try_emplace(w.name.step, w.first).second)
			CHECK(w.first == 0 && w.wants(0), std::format("range {} first asked from {}", w.name.step, w.first));
		pieces += pieces_wanted(w);
	}
	CHECK(began.size() >= 2 && pieces < 5 * count, std::format("{} ranges asked, {} pieces", began.size(), pieces));
}

// The holders change: one that does not hold the shard is not asked again, its range begun of another. One that gives its
// range in its turn keeps it: neither asked more of it nor taken for failed till the time it told. A range whose holder
// sends nothing for failure_timeout_ms since its pieces were asked (or since the time told) is begun again (of any that
// holds the shard, itself too: a pull or an answer may be lost)
TEST(shard_pulled_holders_change)
{
	Pull p(6);
	p.assigned();
	const auto first = p.coming();
	CHECK(first.size() == 5);
	auto it = first.begin();
	const int a = it->first, ra = it->second[0];
	++it;
	const int b = it->first, rb = it->second[0];
	p.asks();
	p.none(a, ra, not_stored);
	p.none(b, rb, queued, 2000);
	CHECK(p.n.counts().shard_ranges_dropped == 1);
	p.tick(3 * S);
	const auto then = p.coming();
	std::map<int, std::vector<int>> fresh;	// of the holders not giving at first
	for (const auto &[x, rs] : then)
		if (!first.count(x))
			fresh[x] = rs;
	CHECK(all_of(fresh) == std::vector<int>{ ra } && !then.count(a) && then.count(b) && then.at(b) == std::vector<int>{ rb });
	for (const auto &[x, w] : p.asks())
		CHECK(x != b && x != a);
	// nothing comes: at failure_timeout_ms from their asks, every range whose pieces were asked is begun again (the
	// holders heard all along, just before), never of a; b's not yet, its time counted from the time it told
	p.asks();
	p.t = std::max(p.t, 3 * S + ms_ns(p.set.failure_timeout_ms));
	for (int x = 0; x < p.layout.N; x += 2)
		p.heard(x);
	p.tick(3 * S + ms_ns(p.set.failure_timeout_ms) + 100000000);
	const auto again = p.coming();
	CHECK(p.n.counts().shard_ranges_dropped >= 1 + 3 && !again.count(a) && all_of(again).size() == 5 && again.count(b) &&
	      std::count(again.at(b).begin(), again.at(b).end(), rb) == 1,
	      std::format("{} dropped, coming {}", p.n.counts().shard_ranges_dropped, all_of(again).size()));
	for (const auto &[x, w] : p.asks())
		CHECK(x != a);
}

// No node that holds the shard is there: none is asked, and after failure_timeout_ms the node goes back to its home shard,
// as when a load fails
TEST(shard_not_pulled)
{
	Pull p(2, {});
	p.assigned();
	CHECK(p.coming().empty() && p.asks().empty() && p.n.assignment().shard() == 0 && p.io.loads == 1);
	p.tick(3 * S + ms_ns(p.set.failure_timeout_ms) + 1);
	CHECK(p.n.assignment().shard() == 1 && p.io.loaded_shards == (std::vector<int>{ 1, 1 }) && p.io.logged("could not load shard 0"));
}

// Giving: a range of a shard the storage holds is read, then the pieces asked of it given; a node gives at most
// shard_ranges_in_turn ranges at once, being read or with pieces of it not yet left its link up (one being read, or
// held, is given to whoever asks it meanwhile); another waits its turn, its taker told about how long, and asked again
// keeps its place; one of a shard it does not hold, word that it does not store it. A range is given until each of its
// pieces has left (the taker asks them as its window lets it): then its bytes go (read again if pieces are asked again),
// and the one waiting first is read, not asked again
TEST(shard_range_given)
{
	Pull p(20);	// node 1 asks; the giver is node 0, which holds shard 0
	FakeIo io;
	TestNode g(p.layout, default_link, p.set, 0, io);
	g.start(1 * S, 1, p.layout.stores[0]);
	g.loaded(1 * S + 1, g.assignment().load_epoch(), true);
	io.shard_size = p.io.shard_size;
	uint64_t t = 2 * S;
	const uint64_t range = default_link.shard_range_bytes();
	const int count = (int)pieces_in(range, default_link.piece_max()), half = count / 2;
	auto pull = [&](int asker, int q, int r, int from, int to) {
		Msg m = make_msg(MsgKind::pull, 0, 0, 0, 0);
		encode(m, PullMsg{ -1, { range_pieces(q, r, count, from, to) } });
		m.h.src = asker;
		g.message(t = std::max(t, io.now) + 1, std::move(m));
	};
	static_assert(shard_ranges_in_turn == 2);
	pull(1, 0, 3, 0, half);		// the first half of range 3
	pull(1, 0, 4, 0, count);
	CHECK(io.range_reads == (std::vector<std::tuple<int, int, size_t>>{ { 0, 3, (size_t)range }, { 0, 4, (size_t)range } }));
	pull(5, 0, 4, 0, count);	// being read: no read more
	pull(3, 0, 5, 0, count);	// a third: its turn waited for
	pull(3, 1, 0, 0, count);	// a shard it does not hold
	CHECK(io.range_reads.size() == 2);
	io.settle();
	std::map<int, NotGiven> why;	// by shard: the word given node 3
	for (const auto &[x, m] : io.sent())
		if (NotGiven none; m.h.type == MsgKind::shard && decode(m, none))
			why[none.name.at] = none;
	CHECK(why.size() == 2 && why[0].why == queued && why[0].wait_ms > 0 && why[1].why == not_stored);
	io.forget_sent();
	g.shard_read_done(t = std::max(t, io.now) + 1, 0, 3, true, std::vector<char>(range, 'g'));
	io.settle();
	int pieces = 0;
	for (const auto &[x, m] : io.sent())
		if (m.h.type == MsgKind::shard) {
			CHECK(x == 1 && bulk_header(m.h).name == (ValueName{ v_shard, 0, 0, 3 }) && (m.h.part >> 16) == (uint32_t)count &&
			      (int)(m.h.part & 0xffff) < half);
			pieces++;
		}
	CHECK(pieces == half && g.counts().shard_ranges_read == 1);
	io.forget_sent();
	pull(3, 0, 5, 0, count);	// range 3's first half has left, the rest not asked yet: it waits still, its place kept
	io.settle();
	NotGiven still;
	CHECK(io.range_reads.size() == 2 && io.sent().size() == 1 && decode(io.sent()[0].second, still) && still.why == queued);
	pull(1, 0, 3, half, count);	// node 1 asks the rest of range 3: given of the bytes held, no read more
	CHECK(io.range_reads.size() == 2);
	io.settle();	// each of range 3's pieces has left: the one waiting is read as the link up frees, not asked again
	CHECK(io.range_reads.size() == 3 && std::get<1>(io.range_reads.back()) == 5);
}
