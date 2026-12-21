// Tests of the messages' wire as the one list of each kind's fields writes and reads it (protocol/msg.cpp, wire): every
// kind read back as it was written; any data read without harm, what is read of it written and read back the same; the
// bytes each kind goes as, pinned (a change of them is a change of the protocol: msg_version).
#include <random>

#include "tests/protocol/harness.h"

using namespace protocol;

namespace {

// Random messages, each field anywhere it may be: what a message can say, not what a run says
struct Gen {
	std::mt19937_64 r;
	explicit Gen(uint64_t seed) : r(seed) {}
	template <class T> T any() { return (T)r(); }
	int32_t in(int32_t lo, int32_t hi) { return std::uniform_int_distribution<int32_t>(lo, hi)(r); }
	bool coin() { return r() & 1; }
	int64_t ms() { return coin() ? -1 : in(0, INT32_MAX - 1); }
	template <class T> std::vector<T> some(int most, auto &&one)
	{
		std::vector<T> v((size_t)in(0, most));
		for (T &x : v)
			x = one();
		return v;
	}
	std::vector<int32_t> ints(int most) { return some<int32_t>(most, [&] { return any<int32_t>(); }); }

	// as a header carries it: the kind in four bits, at under 2^24 and the slice under 128 (or at below 0, of no slice)
	ValueName head_name()
	{
		ValueName n{ (uint8_t)in(0, 15), any<uint8_t>(), in(0, (1 << 24) - 1), any<int32_t>(), (uint8_t)in(0, 127) };
		if (coin() && coin()) {
			n.at = in(INT32_MIN, -1);
			n.slice = 0;
		}
		return n;
	}
	ValueName name() { return ValueName{ any<uint8_t>(), any<uint8_t>(), any<int32_t>(), any<int32_t>(), any<uint8_t>() }; }
	PullItem item()
	{
		PullItem x;
		x.name = name();
		x.how = (PullMode)in(0, 3);
		if (x.how == PullMode::these) {
			x.count = any<uint16_t>();
			x.first = (uint16_t)in(0, x.count);
			x.pieces = some<uint8_t>(std::min((x.count - x.first + 7) / 8, 40), [&] { return any<uint8_t>(); });
		}
		return x;
	}
	RequestStatus status(bool whole)
	{
		RequestStatus s;
		s.attempt = any<uint64_t>();
		s.done = any<int32_t>();
		s.can_progress = coin(), s.has_input = coin(), s.catching = coin(), s.over = coin();
		if (whole) {
			s.request_id = any<uint32_t>();
			s.tokens = any<int32_t>();
			s.retained_stages = ints(4);
		}
		return s;
	}
	NodeRecord record()
	{
		NodeRecord rec{ any<int32_t>(), coin(), any<uint64_t>(), any<uint32_t>(), ints(5), {}, {}, {} };
		rec.checkpoints = some<CheckpointEntry>(4, [&] { return CheckpointEntry{ any<uint32_t>(), any<int32_t>(), any<int32_t>(), coin() }; });
		rec.requests = some<RequestStatus>(3, [&] { return status(true); });
		rec.heard = some<NeighbourReport>(3, [&] {
			NeighbourReport h{ any<int32_t>(), any<int32_t>(), any<int32_t>(), coin(), any<uint64_t>(), any<uint32_t>(), coin(), {} };
			h.said = status(false);
			return h;
		});
		return rec;
	}
	RecordMsg record_msg()
	{
		return RecordMsg{ (uint16_t)in(0, 9), any<uint32_t>(), any<int32_t>(), ms(), record(), some<ValueName>(6, [&] { return name(); }) };
	}
	RecordsOfMsg records_of()
	{
		return RecordsOfMsg{ coin() ? -1 : in(0, INT32_MAX), coin(),
				     some<RecordOf>(6, [&] { return RecordOf{ any<int32_t>(), any<int32_t>(), coin(), any<uint64_t>() }; }) };
	}
	VersionsMsg versions(int N)
	{
		const int groups = (N + digest_group - 1) / digest_group;
		VersionsMsg v{ coin(), {} };
		v.groups = some<GroupVersions>(std::min(groups, 3), [&] {
			GroupVersions g{ in(0, groups - 1), {} };
			for (int x = g.group * digest_group; x < std::min(N, (g.group + 1) * digest_group); x++)
				g.versions.push_back(any<uint64_t>());
			return g;
		});
		return v;
	}
	PollMsg poll()
	{
		PollMsg p{ any<uint32_t>(), any<int32_t>(), any<int32_t>(), in(-1, INT32_MAX - 1), coin(), coin(), coin(), {} };
		p.data = PollData{ any<int32_t>(), in(0, INT32_MAX), ints(8), {}, {} };
		p.data.about = some<int>(5, [&] { return any<int>(); });
		p.data.locations = some<int>(5, [&] { return any<int>(); });
		return p;
	}
	AssignMsg assign()
	{
		return AssignMsg{ any<int32_t>(), any<uint64_t>(), some<NodeProgress>(3, [&] {
			return NodeProgress{ any<uint32_t>(), any<int32_t>(), any<uint64_t>(), any<int32_t>() };
		}) };
	}
	RowsAsk rows_ask()
	{
		RowsAsk a;
		a.what = item();
		a.what.name.kind = v_rows;
		a.T = in(1, 8);
		a.tokens.resize((size_t)in(a.T, a.T + 4));
		for (int32_t &t : a.tokens)
			t = any<int32_t>();
		return a;
	}
	ValueHeader value_header()
	{
		ValueHeader v;
		v.name = head_name();
		v.step = ValueStep{ any<int32_t>(), any<int32_t>(), coin(), coin() };
		if (coin())
			v.in_turn_ms = in(0, INT32_MAX - 1);
		else
			v.allreduces_done = any<int32_t>();
		if (v.name.kind == v_token)
			v.made_in_attempt = coin();
		else
			v.last_stage_step = in(-1, INT32_MAX - 1);
		return v;
	}
	Request request()
	{
		return Request{ any<uint64_t>(), any<int32_t>(), any<int32_t>(), any<int32_t>(), ints(20), ints(10) };
	}
	Snapshot snapshot() { return Snapshot{ any<int32_t>(), any<int32_t>(), any<int32_t>(), some<char>(64, [&] { return any<char>(); }) }; }
};

constexpr int N = 70;	// the nodes the versions are of (three groups, the last of six)

// Each kind: a random one (gen), written into a message (put) and read out of one (get: false when not whole or sound)
template <class T> struct Kind {
	const char *name;
	T (*gen)(Gen &);
	void (*put)(Msg &, const T &);
	bool (*get)(const Msg &, T &);
};

template <class T> Kind<T> body(const char *name, T (*gen)(Gen &))
{
	return { name, gen, [](Msg &m, const T &x) { encode(m, x); }, [](const Msg &m, T &x) { return decode(m, x); } };
}

const auto pull = body<PullMsg>("pull", [](Gen &g) { return PullMsg{ g.ms(), g.some<PullItem>(6, [&] { return g.item(); }) }; });
const auto record = body<RecordMsg>("record", [](Gen &g) { return g.record_msg(); });
const auto records_of = body<RecordsOfMsg>("records_of", [](Gen &g) { return g.records_of(); });
const auto poll = body<PollMsg>("poll", [](Gen &g) { return g.poll(); });
const auto assign = body<AssignMsg>("assign", [](Gen &g) { return g.assign(); });
const auto not_given = body<NotGiven>("not_given", [](Gen &g) { return NotGiven{ g.head_name(), g.any<int32_t>(), g.any<uint32_t>() }; });
const auto rows_ask = body<RowsAsk>("rows_ask", [](Gen &g) { return g.rows_ask(); });
const Kind<VersionsMsg> versions{ "versions", [](Gen &g) { return g.versions(N); }, [](Msg &m, const VersionsMsg &x) { encode(m, x); },
				  [](const Msg &m, VersionsMsg &x) { return decode(m, N, x); } };
const Kind<DigestMsg> digest{ "digest", [](Gen &g) { return DigestMsg{ g.some<uint64_t>(0, [&] { return g.any<uint64_t>(); }) }; },
			      [](Msg &m, const DigestMsg &x) { encode(m, x); }, [](const Msg &m, DigestMsg &x) { return decode(m, 0, x); } };
const Kind<DigestMsg> digest3{ "digest of 3 groups",
			       [](Gen &g) { return DigestMsg{ { g.any<uint64_t>(), g.any<uint64_t>(), g.any<uint64_t>() } }; },
			       [](Msg &m, const DigestMsg &x) { encode(m, x); }, [](const Msg &m, DigestMsg &x) { return decode(m, 3, x); } };
const Kind<KvCacheAskMsg> kv_cache_ask_kind{ "kv_cache_ask", [](Gen &g) { return KvCacheAskMsg{ g.any<int32_t>() }; },
					     [](Msg &m, const KvCacheAskMsg &x) { encode(m, x); },
					     [](const Msg &m, KvCacheAskMsg &x) {
						     x = kv_cache_ask(m);
						     return true;
					     } };
const Kind<ValueHeader> value{ "value's header", [](Gen &g) { return g.value_header(); },
			       [](Msg &m, const ValueHeader &x) { encode(m.h, x); },
			       [](const Msg &m, ValueHeader &x) {
				       x = value_header(m.h);
				       return true;
			       } };
const Kind<BulkHeader> bulk{ "bulk header", [](Gen &g) { return BulkHeader{ g.head_name(), g.ms() }; },
			     [](Msg &m, const BulkHeader &x) { encode(m.h, x); },
			     [](const Msg &m, BulkHeader &x) {
				     x = bulk_header(m.h);
				     return true;
			     } };
const Kind<RelayHeader> relay{ "relay header",
			       [](Gen &g) { return RelayHeader{ g.any<int32_t>(), NetworkAddress{ g.any<int32_t>(), g.any<uint32_t>() } }; },
			       [](Msg &m, const RelayHeader &x) { encode(m.h, x); },
			       [](const Msg &m, RelayHeader &x) {
				       x = relay_header(m.h);
				       return true;
			       } };
const Kind<Request> request{ "request", [](Gen &g) { return g.request(); }, [](Msg &m, const Request &x) { m.data = pack_request(x); },
			     [](const Msg &m, Request &x) { return unpack_request(m.data, x); } };
const Kind<Snapshot> snapshot{ "snapshot", [](Gen &g) { return g.snapshot(); }, [](Msg &m, const Snapshot &x) { m.data = pack_snapshot(x); },
			       [](const Msg &m, Snapshot &x) { return unpack_snapshot(m.data, x); } };

// f(kind) for every kind
template <class F> void each_kind(F &&f)
{
	f(pull), f(record), f(records_of), f(poll), f(assign), f(not_given), f(rows_ask), f(versions), f(digest), f(digest3),
		f(kv_cache_ask_kind), f(value), f(bulk), f(relay), f(request), f(snapshot);
}

Msg fresh()
{
	Msg m = make_msg(MsgKind::value, 0, 0, 0, 0);
	m.h.flags = 0;
	return m;
}

uint64_t fnv(const Msg &m)
{
	uint64_t h = 1469598103934665603ull;
	auto add = [&](const char *p, size_t n) {
		for (size_t i = 0; i < n; i++)
			h = (h ^ (uint8_t)p[i]) * 1099511628211ull;
	};
	add((const char *)&m.h, sizeof m.h);
	add(m.data.data(), m.data.size());
	return h;
}

}	// namespace

// Every kind, random ones of all it may say: read back as written (==), heard_flag left as it was
TEST(wire_read_back)
{
	each_kind([](const auto &k) {
		Gen g(7);
		for (int i = 0; i < 2000; i++) {
			const auto x = k.gen(g);
			Msg m = fresh();
			set_heard(m.h, i & 1);
			k.put(m, x);
			std::remove_const_t<decltype(x)> y;
			CHECK(k.get(m, y) && y == x, std::format("{} #{}", k.name, i));
			CHECK(((m.h.flags & heard_flag) != 0) == (bool)(i & 1), k.name);
		}
	});
}

// Any data, any header: read without harm (nothing past the data's end: run under ASan), and what is read of it written
// and read back the same. Of three sorts: bytes at random; a message written, then cut short; a message written, then a
// byte of it (a count, most likely, among the first) set at random
TEST(wire_any_data)
{
	each_kind([](const auto &k) {
		using T = std::remove_const_t<decltype(k.gen(std::declval<Gen &>()))>;
		Gen g(11);
		auto read_any = [&](const Msg &m, int i) {
			T y;
			if (!k.get(m, y))
				return;
			Msg again = fresh();
			k.put(again, y);
			T z;
			CHECK(k.get(again, z) && z == y, std::format("{} #{}", k.name, i));
		};
		for (int i = 0; i < 3000; i++) {
			Msg m = fresh();
			for (size_t b = 0; b < sizeof m.h; b++)
				((char *)&m.h)[b] = g.any<char>();
			m.data = g.some<char>(300, [&] { return g.any<char>(); });
			read_any(m, i);
		}
		for (int i = 0; i < 300; i++) {
			Msg whole = fresh();
			k.put(whole, k.gen(g));
			for (size_t cut = 0; cut < whole.data.size(); cut++) {
				Msg m = whole;
				m.data.resize(cut);
				read_any(m, i);
			}
			if (!whole.data.empty()) {
				Msg m = whole;
				m.data[(size_t)g.in(0, std::min<int>((int)m.data.size(), 16) - 1)] = g.any<char>();
				read_any(m, i);
			}
		}
	});
}

// The bytes each kind goes as, of random ones of each: as they were before the fields were listed once (a change of them
// is a change of the protocol, and of msg_version)
TEST(wire_bytes)
{
	std::vector<uint64_t> seen;
	each_kind([&](const auto &k) {
		Gen g(13);
		uint64_t h = 0;
		for (int i = 0; i < 50; i++) {
			Msg m = fresh();
			k.put(m, k.gen(g));
			h = h * 31 + fnv(m);
		}
		seen.push_back(h);
	});
	const std::vector<uint64_t> known = {
		0x6fadcebb7c9193f5, 0x6cac88b33510a1ed, 0x55122f8f50b7ecf3, 0x264a3bf7bd1a6afd, 0x8667f3c6c2ad5d43,
		0x51230c6eefbc4fa2, 0x8cbf2988dd601fb4, 0xbeca98a380dcc04a, 0x21968f3835c96860, 0xaa13842dd2b6e54e,
		0x71a7bee3b66818d, 0x8fda4ee46c7c4cdb, 0x842869a91bcd155a, 0xb6d545294a5a844f, 0xe5ff013e01c93a9a,
		0xd85d1cdb45c8bea6
	};
	std::string all;
	for (uint64_t h : seen)
		all += std::format(" {:#x},", h);
	CHECK(seen == known, "the bytes:" + all);
}
