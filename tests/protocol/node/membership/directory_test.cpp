// Tests of a node's directory (protocol/node/membership/directory.h): its lists, the records' versions, a storage wiped, the anti-entropy by digests.
#include "tests/protocol/harness.h"

using namespace protocol;

// the digest node n tells in the directory's anti-entropy
static Msg digest_msg(const Node &n)
{
	WireWriter w;
	for (int g = 0; g < n.directory().groups(); g++)
		w.put<uint64_t>(n.directory().digest(g, n.assignment().version()));
	Msg m = make_msg(MsgKind::record, 0, 0, 0, 0);
	m.h.flags = rec_digest;
	m.h.src = n.id;
	m.data = std::move(w.d);
	return m;
}

// the groups a rec_versions or rec_versions2 holds
static std::vector<int> groups_in(const Msg &m)
{
	WireReader r(m.data);
	std::vector<int> gs;
	const int32_t k = r.get<int32_t>();
	for (int i = 0; i < k && r.ok; i++) {
		const int32_t g = r.get<int32_t>();
		gs.push_back(g);
		for (int x = 0; x < digest_group && r.left >= 8; x++)
			r.get<uint64_t>();
	}
	return gs;
}

// Its lists, kept by shard, are what a scan of every entry gives, in the same order, whatever records
// it takes (newer ones only), and it never lists itself.
TEST(directory)
{
	const Layout layout = ring_layout(3, 4, 29, 2);	// 12 shards, 29 nodes
	const int self = 5;
	Directory d(layout, self);
	auto scan = [&](auto in) {
		std::vector<int> out;
		for (int n = 0; n < layout.N; n++)
			if (n != self && in(n, d[n]))
				out.push_back(n);
		return out;
	};
	auto check = [&] {
		for (int q = 0; q < layout.S; q++) {
			const int g = layout.stage(q), k = layout.rank(q);
			auto neighbour = [&](int s) {	// (the stages before and after: every shard, the handoff; across the
							// ring's ends, the same rank's; the head's: the stage's partner, or the shards whose partner q is)
				return s >= 0 && (layout.stage(s) == g || std::abs(layout.stage(s) - g) == 1 || s == layout.shard(g + 1, k) ||
						  s == layout.shard(g - 1, k) ||
						  (!layout.last_stage(q) && s == layout.head_from(g)) || layout.head_serves(q, s));
			};
			CHECK(d.ready_on(q) == scan([&](int, const DirectoryEntry &e) { return e.shard == q && e.ready; }));
			CHECK(d.neighbours(q) == scan([&](int n, const DirectoryEntry &e) { return neighbour(e.shard) || neighbour(layout.home(n)); }));
			CHECK(d.checkpoint_sources(q) ==
			      scan([&](int n, const DirectoryEntry &e) { return e.shard == q || layout.stores[n].count(q); }));
			CHECK(d.storage_locations_off(q) == scan([&](int n, const DirectoryEntry &e) { return e.shard != q && layout.stores[n].count(q); }));
		}
		CHECK(d.neighbours(-1).empty() && d.neighbours(layout.S).empty());	// no shard, no neighbours
		for (int g = 0; g < layout.G; g++)
			CHECK(d.ready_on_stage(g) ==
			      scan([&](int, const DirectoryEntry &e) { return e.shard >= 0 && layout.stage(e.shard) == g && e.ready; }));
	};
	check();
	uint64_t rng = 7;
	auto draw = [&](uint64_t m) {
		rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
		return (int)((rng >> 33) % m);
	};
	for (int i = 0; i < 2000; i++) {
		const int n = draw(layout.N);
		const DirectoryEntry was = d[n];
		const uint64_t v = was.version + (uint64_t)draw(3);	// a third of them not newer: not taken
		const int32_t q = draw(layout.S + 1) - 1;		// -1 now and then: on no shard
		const bool ready = draw(2);
		d.learn(n, q, ready, v);
		if (n != self && v > was.version)
			CHECK(d[n].shard == q && d[n].ready == ready && d[n].version == v);
		else
			CHECK(d[n].shard == was.shard && d[n].ready == was.ready && d[n].version == was.version);
		check();
	}
	CHECK(d.ready_on(-1).empty() && d.ready_on(layout.S).empty() && d.ready_on_stage(layout.G).empty());
	// a telling of a record is taken once, at its version
	d.learn(3, 2, true, 1u << 21);
	CHECK(d[3].counter == 0 && !d.told(3, 1u << 20, 4) && d.told(3, 1u << 21, 4) && !d.told(3, 1u << 21, 4) && d.told(3, 1u << 21, 5));
	CHECK(d[3].counter == 5);
}

// A record's version is the node's incarnation and a count of the record's changes: a later incarnation's
// is newer, however many restarts there were; so it is in the directories and in their exchange
TEST(record_versions)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io, io0, io5;
	TestNode n(layout, default_link, set, 4, io);
	n.start(1 * S, 1, layout.stores[4]);
	n.loaded(1 * S + 1, n.assignment().load_epoch(), true);
	TestNode before(layout, default_link, set, 0, io0);	// node 0 at its 4095th start, then at its 4096th
	before.start(2 * S, 4095, layout.stores[0]);
	before.loaded(2 * S + 1, before.assignment().load_epoch(), true);
	n.message(3 * S, record_msg(before.own_record().record(false), 0));
	CHECK(n.directory()[0].ready && n.directory().version_of(0, n.assignment().version()) == before.assignment().version());
	TestNode after(layout, default_link, set, 0, io0);
	after.start(4 * S, 4096, layout.stores[0]);
	CHECK(after.assignment().version() > before.assignment().version());
	n.message(5 * S, record_msg(after.own_record().record(false), 0));
	CHECK(!n.directory()[0].ready && n.directory().version_of(0, n.assignment().version()) == after.assignment().version());
	// node 5 learns it in the exchange: node 4's versions (of the one group); back, the record node 4 lacks
	// (node 5's own) and node 5's versions, as it has older ones; then the records node 5 lacks
	TestNode m(layout, default_link, set, 5, io5);
	m.start(6 * S, 1, layout.stores[5]);
	Msg v = make_msg(MsgKind::record, 0, 0, 0, 0);
	encode(v, VersionsMsg{ false, n.directory().versions({ 0 }, n.assignment().version()) });
	v.h.src = 4;
	m.message(7 * S, std::move(v));
	CHECK(io5.sent().size() == 2 && io5.sent()[0].first == 4 && why_of(io5.sent()[0].second) == rec_of &&
	      io5.sent()[1].first == 4 && why_of(io5.sent()[1].second) == rec_versions2);
	io.forget_sent();
	n.message(8 * S, Msg(io5.sent()[0].second));
	CHECK(n.directory().version_of(5, n.assignment().version()) == m.assignment().version() && n.directory()[5].shard == 1 && !n.directory()[5].ready);
	n.message(8 * S, Msg(io5.sent()[1].second));
	CHECK(io.sent().size() == 1 && io.sent()[0].first == 5 && why_of(io.sent()[0].second) == rec_of);
	m.message(9 * S, Msg(io.sent()[0].second));
	CHECK(m.directory().version_of(0, m.assignment().version()) == after.assignment().version() && m.directory()[0].shard == 0 && !m.directory()[0].ready);
	CHECK(m.directory().version_of(4, m.assignment().version()) == n.assignment().version() && m.directory()[4].shard == 0 && m.directory()[4].ready);
}

// A node's storage wiped, its incarnation starts again from 1. A node with a record of it newer than the one it
// tells, or of its version but not the same, does not take it and tells it the one it has (rec_of, with the
// counter, once a poll period at most); the node, told so or seeing it in the exchange of versions, takes the
// incarnation after that one, keeps it in its storage and tells its neighbours. A record told twice or late in
// the same life is not taken for one of an earlier life.
TEST(storage_wiped)
{
	Layout layout = ring_layout(2, 2, 8, 2);
	Settings set = settings_for_tests();
	FakeIo io4;
	TestNode m(layout, default_link, set, 4, io4);
	m.start(1 * S, 1, layout.stores[4]);
	m.loaded(1 * S + 1, m.assignment().load_epoch(), true);
	auto rec = [&](int32_t shard, bool ready, uint64_t version, uint32_t counter) {
		NodeRecord r;
		r.shard = shard;
		r.ready = ready;
		r.version = version;
		r.counter = counter;
		return record_msg(r, 5);
	};
	auto told = [&](NodeRecord &r, uint64_t &attempt) {	// the rec_of node 4 sent node 5, with node 5's record
		int k = 0;
		for (auto &[to, msg] : io4.sent())
			if (to == 5 && msg.h.type == MsgKind::record && why_of(msg) == rec_of) {
				WireReader rd(msg.data);
				k += rd.get<int32_t>() == 1 && rd.get<int32_t>() == 5;
				r.shard = rd.get<int32_t>();
				r.ready = rd.get<uint32_t>() != 0;
				r.version = rd.get<uint64_t>();
				attempt = msg.h.attempt;
			}
		return k;
	};
	const uint64_t old = 3ull << 32 | 2;	// node 5's record in an earlier life: incarnation 3
	m.message(2 * S, rec(1, true, old, 10));
	CHECK(m.directory().version_of(5, m.assignment().version()) == old && m.directory()[5].ready && m.directory()[5].counter == 10);
	NodeRecord r;
	uint64_t a = 0;
	io4.forget_sent();
	m.message(3 * S, rec(1, false, 1ull << 32, 1));	// the storage wiped: incarnation 1
	CHECK(m.directory().version_of(5, m.assignment().version()) == old && m.directory()[5].counter == 10 && told(r, a) == 1);
	CHECK(r.shard == 1 && r.ready && r.version == old && a == 11 && m.counts().told_older == 1);
	io4.forget_sent();
	m.message(3 * S + 1, rec(1, true, 1ull << 32 | 1, 2));	// once a poll period at most
	CHECK(told(r, a) == 0 && m.directory()[5].counter == 10);
	m.message(5 * S, rec(2, true, old, 11));	// its version, not the same: not taken
	CHECK(told(r, a) == 1 && m.directory()[5].shard == 1 && m.directory()[5].counter == 10);
	io4.forget_sent();
	m.message(7 * S, rec(1, true, old, 12));	// the same: taken, nobody told
	CHECK(told(r, a) == 0 && m.directory()[5].counter == 12);
	m.message(9 * S, rec(1, true, old, 12));	// told twice, nothing taken for a period: not taken, told
	CHECK(told(r, a) == 1 && a == 13 && m.directory()[5].counter == 12);
	io4.forget_sent();
	const uint64_t n_told = m.counts().told_older;
	m.message(11 * S, rec(1, true, old, 13));	// taken
	m.message(11 * S + S / 2, rec(1, true, old, 12));	// late or told twice, among ones taken: not told
	m.message(11 * S + S / 2 + 1, rec(1, true, old - 1, 9));	// one from before its last change, late: not told
	CHECK(told(r, a) == 0 && m.counts().told_older == n_told && m.directory()[5].counter == 13 && m.directory().version_of(5, m.assignment().version()) == old);
	m.message(11 * S + S / 2 + 2, rec(2, true, old, 14));	// its version, not the same: told at once
	CHECK(told(r, a) == 1 && m.directory()[5].shard == 1);
	// node 5's side
	auto wiped = [&](FakeIo &io) {
		auto n = std::make_unique<TestNode>(layout, default_link, set, 5, io);
		n->start(1 * S, 1, layout.stores[5]);
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		n->tick(2 * S);		// it tells its record every poll period: twice
		n->tick(3 * S);
		io.forget_sent();
		return n;
	};
	auto of = [&](int32_t shard, bool ready, uint64_t version, uint64_t attempt) {	// node 4 tells node 5 its record
		WireWriter w;
		w.put<int32_t>(1);
		w.put<int32_t>(5);
		w.put<int32_t>(shard);
		w.put<uint32_t>(ready);
		w.put<uint64_t>(version);
		Msg x = make_msg(MsgKind::record, 0, 0, 0, 0);
		x.h.flags = rec_of;
		x.h.src = 4;
		x.h.attempt = attempt;
		x.data = std::move(w.d);
		return x;
	};
	auto said = [&](FakeIo &io) {	// its record told its neighbours, after the change
		int k = 0;
		for (auto &[to, msg] : io.sent())
			k += msg.h.type == MsgKind::record && why_of(msg) == rec_periodic;
		return k;
	};
	{	// a newer one (passed on, no counter)
		FakeIo io;
		auto n = wiped(io);
		CHECK(n->assignment().version() == (1ull << 32 | 1) && n->own_record().counter() >= 2);
		n->message(4 * S, of(1, true, old, 0));
		CHECK((n->assignment().version() >> 32) == 4 && n->assignment().version() == 4ull << 32 && io.incarnation == 4 && said(io) > 0);
		CHECK(io.logged("earlier life") && n->counts().incarnations_learnt == 1);
		NodeRecord t = n->own_record().record(false);
		CHECK(t.version > old);
		io.forget_sent();
		n->message(5 * S, of(1, true, old, 0));	// learnt once
		CHECK((n->assignment().version() >> 32) == 4 && said(io) == 0);
	}
	{	// its own version, told as here: as often as it told it, or less (late, twice): nothing changes
		FakeIo io;
		auto n = wiped(io);
		const uint64_t v = n->assignment().version();
		const uint32_t c = n->own_record().counter();	// told as often as this life told it (attempt: counter + 1), or less
		n->message(4 * S, of(1, true, v, c + 1));
		n->message(4 * S, of(1, true, v, 1));
		n->message(4 * S, of(1, true, v, 0));
		CHECK((n->assignment().version() >> 32) == 1 && n->assignment().version() == v && io.incarnation == 0 && said(io) == 0);
		n->message(4 * S, of(1, true, v - 1, 0));	// an older one: nothing either
		CHECK((n->assignment().version() >> 32) == 1 && n->assignment().version() == v);
		n->message(5 * S, of(1, true, v, c + 2));	// told more often than this life told it: an earlier life's
		CHECK((n->assignment().version() >> 32) == 2 && n->assignment().version() == 2ull << 32 && io.incarnation == 2 && said(io) > 0);
	}
	{	// its version, not the same: an earlier life's
		FakeIo io;
		auto n = wiped(io);
		n->message(4 * S, of(3, true, n->assignment().version(), 0));
		CHECK((n->assignment().version() >> 32) == 2 && io.incarnation == 2);
	}
	{	// in the exchange of versions: another's version of it, newer
		FakeIo io;
		auto n = wiped(io);
		FakeIo zio;	// another node 4, on a device of its own
		TestNode z(layout, default_link, set, 4, zio);
		z.start(1 * S, 1, layout.stores[4]);
		z.message(2 * S, rec(1, true, old, 10));
		Msg v = make_msg(MsgKind::record, 0, 0, 0, 0);
		encode(v, VersionsMsg{ false, z.directory().versions({ 0 }, z.assignment().version()) });
		v.h.src = 4;
		n->message(4 * S, std::move(v));
		CHECK((n->assignment().version() >> 32) == 4 && io.incarnation == 4);
		// its versions back carry the new one
		bool back = false;
		for (auto &[to, msg] : io.sent())
			if (to == 4 && why_of(msg) == rec_versions2) {
				WireReader rd(msg.data);
				rd.get<int32_t>();
				rd.get<int32_t>();
				for (int x = 0; x < 5; x++)	// nodes 0 to 4, then node 5's
					rd.get<uint64_t>();
				back = rd.get<uint64_t>() == 4ull << 32;
			}
		CHECK(back && !zio.logged("WRONG"));
	}
	CHECK(!io4.logged("WRONG"));
}

// The directory's anti-entropy by digests: nodes whose directories agree exchange a digest only; one
// newer entry costs its group's versions and its record; when more groups differ than a datagram holds,
// an answer takes some and the next begins elsewhere; the records passed on are as many as a datagram
// holds; two nodes that know nothing of each other's directories come to agree, every message a datagram.
TEST(directory_digest)
{
	Layout layout = ring_layout(2, 2, 200, 2);
	Settings set = settings_for_tests();	// 7 groups of 32 nodes, the last of 8
	CHECK(layout.N == 200);
	FakeIo ia, ib, ic;
	TestNode a(layout, default_link, set, 0, ia), b(layout, default_link, set, 1, ib), c(layout, default_link, set, 2, ic);
	a.start(1 * S, 1, layout.stores[0]);
	b.start(1 * S, 1, layout.stores[1]);
	c.start(1 * S, 1, layout.stores[2]);
	CHECK(a.directory().groups() == 7 && digest_msg(a).data.size() == 56);
	// a and b know only themselves: their digests differ in group 0 alone
	b.message(2 * S, digest_msg(a));
	CHECK(ib.sent().size() == 1 && ib.sent()[0].first == 0 && why_of(ib.sent()[0].second) == rec_versions &&
	      groups_in(ib.sent()[0].second) == std::vector<int>{ 0 });
	a.message(2 * S, Msg(ib.sent()[0].second));
	ib.forget_sent();
	CHECK(ia.sent().size() == 2 && why_of(ia.sent()[0].second) == rec_of && why_of(ia.sent()[1].second) == rec_versions2);
	b.message(3 * S, Msg(ia.sent()[0].second));
	b.message(3 * S, Msg(ia.sent()[1].second));
	ia.forget_sent();
	CHECK(b.directory().version_of(0, b.assignment().version()) == a.assignment().version() && ib.sent().size() == 1 && why_of(ib.sent()[0].second) == rec_of);
	a.message(4 * S, Msg(ib.sent()[0].second));
	ib.forget_sent();
	CHECK(a.directory().version_of(1, a.assignment().version()) == b.assignment().version() && ia.sent().empty());
	b.message(5 * S, digest_msg(a));	// they agree: nothing comes back
	CHECK(ib.sent().empty());
	// c has the records of every node: all of b's groups differ from c's; an answer holds 4 (a datagram of
	// 1200 bytes), each answer starting one group further on (b has answered once already, a's digest: from
	// group 1, then from group 2)
	std::vector<RecordOf> all;
	for (int x = 3; x < layout.N; x++)
		all.push_back({ x, layout.home(x), true, ((uint64_t)1 << 32) + 1 });
	c.message(6 * S, passed_on_msg(all, 3));
	c.message(6 * S, passed_on_msg({ { 0, layout.home(0), false, a.assignment().version() }, { 1, layout.home(1), false, b.assignment().version() } }, 3));
	b.message(7 * S, digest_msg(c));
	b.message(7 * S, digest_msg(c));
	CHECK(ib.sent().size() == 2 && groups_in(ib.sent()[0].second) == (std::vector<int>{ 1, 2, 3, 4 }) &&
	      groups_in(ib.sent()[1].second) == (std::vector<int>{ 2, 3, 4, 5 }) &&
	      ib.sent()[0].second.data.size() <= (size_t)default_link.datagram_max);
	c.message(8 * S, Msg(ib.sent()[0].second));
	ib.forget_sent();
	CHECK(ic.sent().size() == 1 && why_of(ic.sent()[0].second) == rec_of && ic.sent()[0].second.data.size() <= (size_t)default_link.datagram_max &&
	      ic.sent()[0].second.data.size() + 20 > (size_t)default_link.datagram_max);
	ic.forget_sent();
	// b and c exchange until they agree: every message a datagram, a few exchanges
	std::map<int, std::pair<TestNode *, FakeIo *>> at{ { 1, { &b, &ib } }, { 2, { &c, &ic } } };
	int exchanges = 0;
	bool small = true;
	for (; exchanges < 40; exchanges++) {
		bool agree = true;
		for (int g = 0; g < b.directory().groups(); g++)
			agree = agree && b.directory().digest(g, b.assignment().version()) == c.directory().digest(g, c.assignment().version());
		if (agree)
			break;
		(exchanges % 2 ? b : c).message((9 + exchanges) * S, digest_msg(exchanges % 2 ? c : b));
		for (bool moved = true; moved;) {
			moved = false;
			for (auto &[id, nio] : at) {
				nio.second->settle();
				std::vector<std::pair<int, Msg>> out = nio.second->sent();
				nio.second->forget_sent();
				for (auto &[to, m] : out) {
					small = small && m.data.size() <= (size_t)default_link.datagram_max;
					if (at.count(to)) {	// at its device's time, if that has gone on past the exchange's
						at[to].first->message(std::max<uint64_t>((9 + exchanges) * S, at[to].second->now), std::move(m));
						moved = true;
					}
				}
			}
		}
	}
	CHECK(exchanges > 2 && exchanges < 20 && small);
	CHECK(b.directory().version_of(199, b.assignment().version()) == ((uint64_t)1 << 32) + 1 && c.directory().version_of(1, c.assignment().version()) == b.assignment().version());
}
