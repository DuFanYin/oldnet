#include "protocol/msg.h"

#include <algorithm>
#include <limits>
#include <type_traits>

namespace protocol {

// ---- What each message says, declared once
//
// Each kind of message, and each struct one carries, lists its fields once, in the order they go (wire(io, x), below):
// those of the header the kind gives a meaning (aux, aux2, pos, to, step, attempt, part, the flags) and those of its
// data, plain little-endian numbers. The one list writes a message (Writer), reads one (Reader: false when the data is
// not whole or not sound, nothing read past its end) and counts the least bytes a struct takes (Sizer: a count in the
// data is checked against what is left before anything is made of it). Each io does each step its own way:
//   io(x)                 a number as it is, or a struct by its own list
//   io.u8(x), io.u32(x)   a bool or a small enum as a uint8 or a uint32; io.pad8() a byte of nothing
//   io.bits(a, b, ...)    bools in a uint32, a bit each from the lowest
//   io.vec(v)             int32 how many, then each; io.as_far(v): ... read as far as the data goes
//   io.counts(v, w, ...)  int32 how many of each, then each's
//   io.each_n(v, n)       each, n of them (n known to the reader, not said); io.rest(v): the bytes to the end
//   io.pieces(x)          a pull's item's pieces wanted (PullMode::these)
//   io.check(c)           the reader's: what was read is sound
//   io.head(f, x), io.plus1(f, x), io.ms(f, x)   header field f: x, 1 + x (0: -1), a duration (1 + its ms, 0: not said)
//   io.why(c), io.flag(b, x)   the flags: c besides heard_flag; bit b set when x
//   io.name(n)            a value's name in the header (put_name); io.whole(): not a piece (part 0); io.no_data()
// A writer only reads what it writes: it is given the value as the reader's list takes it (const_cast in write_to).

namespace {

template <class T> constexpr bool is_number = std::is_arithmetic_v<T> || std::is_enum_v<T>;
template <class V> using elem_t = typename std::remove_cvref_t<V>::value_type;

// A duration in a header field: 1 + whole milliseconds, 0 when not said (-1). How the milliseconds are rounded is the
// sender's.
int32_t ms_field(int64_t ms)
{
	return ms < 0 ? 0 : (int32_t)std::min<int64_t>(ms, INT32_MAX - 1) + 1;
}
int32_t ms_said(int32_t field)
{
	return field > 0 ? field - 1 : -1;
}

// a value's name: flags = kind (0xf) | all-reduce << 4 (0xff0); to = at, the name's slice in its top byte (at < 2^24);
// step. heard_flag as it is; the rest of flags the kind's
void put_name(MsgHeader &h, const ValueName &n)
{
	h.flags = (uint16_t)((h.flags & heard_flag) | n.kind | n.allreduce << 4);
	h.to = n.at < 0 ? n.at : (int32_t)((uint32_t)(n.at & 0xffffff) | (uint32_t)n.slice << 24);
	h.step = (uint32_t)n.step;
}

// a PullMode::these item's bitmap as it goes: from its first piece, as far as the value goes
int bitmap_bytes(const PullItem &x)
{
	const int first = std::min<int>(x.first, x.count);
	return std::min<int>((int)x.pieces.size(), (x.count - first + 7) / 8);
}

template <class E, class... A> size_t least(const A &...a);

struct Writer {
	static constexpr bool reads = false;
	MsgHeader &h;
	std::vector<char> d;
	bool data = false;	// it says the message's data (else that is left as it is)
	explicit Writer(MsgHeader &h) : h(h) {}

	template <class T> void put(const T &x)
	{
		data = true;
		const size_t at = d.size();
		d.resize(at + sizeof(T));
		memcpy(d.data() + at, &x, sizeof(T));
	}
	template <class T, class... A> void operator()(const T &x, const A &...a)
	{
		if constexpr (is_number<T>)
			put(x);
		else
			wire(*this, const_cast<T &>(x), a...);
	}
	template <class T> void u8(const T &x) { put((uint8_t)x); }
	template <class T> void u32(const T &x) { put((uint32_t)x); }
	void pad8() { put(uint8_t{ 0 }); }
	template <class... B> void bits(const B &...b)
	{
		uint32_t w = 0, i = 0;
		((w |= (b ? 1u : 0u) << i++), ...);
		put(w);
	}
	template <class V, class... A> void vec(const V &v, const A &...a)
	{
		put((int32_t)v.size());
		for (const auto &e : v)
			(*this)(e, a...);
	}
	template <class V> void as_far(const V &v) { vec(v); }
	template <class... V> void counts(const V &...v)
	{
		(put((int32_t)v.size()), ...);
		((each_n(v, 0)), ...);
	}
	template <class V> void each_n(const V &v, int)
	{
		data = true;
		for (const auto &e : v)
			(*this)(e);
	}
	void rest(const std::vector<char> &v)
	{
		data = true;
		d.insert(d.end(), v.begin(), v.end());
	}
	void pieces(const PullItem &x)
	{
		const int bytes = bitmap_bytes(x);
		put(x.count);
		put((uint16_t)std::min<int>(x.first, x.count));
		put((uint16_t)bytes);
		for (int i = 0; i < bytes; i++)
			put(x.pieces[(size_t)i]);
	}
	void check(bool) {}

	template <class F, class X> void head(F MsgHeader::*f, const X &x) { h.*f = (F)x; }
	template <class F, class X> void plus1(F MsgHeader::*f, const X &x) { h.*f = (F)((uint64_t)(int64_t)x + 1); }	// -1: 0
	template <class F> void ms(F MsgHeader::*f, int64_t x) { h.*f = ms_field(x); }
	void why(uint16_t c) { h.flags = (uint16_t)((h.flags & heard_flag) | c); }
	void flag(uint16_t b, bool x)
	{
		if (x)
			h.flags |= b;
	}
	void name(const ValueName &n) { put_name(h, n); }
	void whole() { h.part = 0; }
	void no_data() { data = true; }
};

struct Reader {
	static constexpr bool reads = true;
	const MsgHeader &h;
	const char *p = nullptr;
	size_t left = 0;
	bool ok = true;
	Reader(const MsgHeader &h, const std::vector<char> &d) : h(h), p(d.data()), left(d.size()) {}
	explicit Reader(const MsgHeader &h) : h(h) {}

	void fail()
	{
		ok = false;
		left = 0;
	}
	template <class T> T get()
	{
		T x{};
		if (left < sizeof(T)) {
			fail();
			return x;
		}
		memcpy(&x, p, sizeof(T));
		p += sizeof(T);
		left -= sizeof(T);
		return x;
	}
	template <class T, class... A> void operator()(T &x, const A &...a)
	{
		if constexpr (is_number<T>)
			x = get<T>();
		else
			wire(*this, x, a...);
	}
	template <class T> void u8(T &x) { x = (T)get<uint8_t>(); }
	template <class T> void u32(T &x) { x = (T)get<uint32_t>(); }
	void pad8() { get<uint8_t>(); }
	template <class... B> void bits(B &...b)
	{
		const uint32_t w = get<uint32_t>();
		uint32_t i = 0;
		((b = (w >> i++ & 1) != 0), ...);
	}
	// k things of at least `each` bytes: sound if the data holds them
	bool room(int64_t k, size_t each)
	{
		if (!ok || k < 0 || (uint64_t)k * each > left) {
			fail();
			return false;
		}
		return true;
	}
	template <class V, class... A> void vec(V &v, const A &...a)
	{
		const int32_t k = get<int32_t>();
		v.clear();
		if (!room(k, least<elem_t<V>>(a...)))
			return;
		v.assign((size_t)k, elem_t<V>{});
		for (auto &e : v)
			(*this)(e, a...);
	}
	template <class V> void as_far(V &v)
	{
		v.clear();
		if (left < sizeof(int32_t))	// not even how many: none
			return;
		const int32_t k = get<int32_t>();
		const size_t each = least<elem_t<V>>();
		for (int32_t i = 0; i < k && ok && left >= each; i++)
			(*this)(v.emplace_back());
	}
	template <class... V> void counts(V &...v)
	{
		const int32_t k[] = { (void(v), get<int32_t>())... };
		uint64_t bytes = 0;
		bool sound = ok;
		size_t i = 0;
		((sound = sound && k[i] >= 0, bytes += (uint64_t)std::max(k[i], 0) * least<elem_t<V>>(), i++), ...);
		(v.clear(), ...);
		if (!sound || bytes > left)
			return fail();
		i = 0;
		(v.assign((size_t)k[i++], elem_t<V>{}), ...);
		(each_read(v), ...);
	}
	template <class V> void each_read(V &v)
	{
		for (auto &e : v)
			(*this)(e);
	}
	template <class V> void each_n(V &v, int n)
	{
		v.clear();
		if (!room(n, least<elem_t<V>>()))
			return;
		v.assign((size_t)n, elem_t<V>{});
		each_read(v);
	}
	void rest(std::vector<char> &v)
	{
		v.assign(p, p + left);
		p += left;
		left = 0;
	}
	void pieces(PullItem &x)
	{
		x.count = get<uint16_t>();
		x.first = get<uint16_t>();
		const uint16_t bytes = get<uint16_t>();
		if (!ok || x.first > x.count || bytes > (x.count - x.first + 7) / 8 || bytes > left)
			return fail();
		x.pieces.assign(bytes, 0);
		for (uint8_t &b : x.pieces)
			b = get<uint8_t>();
	}
	void check(bool c)
	{
		if (!c)
			fail();
	}

	template <class F, class X> void head(F MsgHeader::*f, X &x) { x = (X)(h.*f); }
	template <class F, class X> void plus1(F MsgHeader::*f, X &x)
	{
		const uint64_t v = (uint64_t)(h.*f);	// 0: not said
		x = v ? (X)std::min<uint64_t>(v - 1, (uint64_t)std::numeric_limits<X>::max()) : (X)-1;
	}
	template <class F> void ms(F MsgHeader::*f, int64_t &x) { x = ms_said(h.*f); }
	void why(uint16_t &c) { c = (uint16_t)(h.flags & ~heard_flag); }
	void flag(uint16_t b, bool &x) { x = (h.flags & b) != 0; }
	void name(ValueName &n) { n = name_of(h); }
	void whole() { check(h.part == 0); }
	void no_data() { check(left == 0); }
};

// what a struct takes on the wire at least: its fields at their least (no element of a count, nothing of a rest)
struct Sizer {
	static constexpr bool reads = false;
	size_t n = 0;
	template <class T, class... A> void operator()(T &x, const A &...a)
	{
		if constexpr (is_number<T>)
			n += sizeof(T);
		else
			wire(*this, x, a...);
	}
	template <class T> void u8(T &) { n += 1; }
	template <class T> void u32(T &) { n += 4; }
	void pad8() { n += 1; }
	template <class... B> void bits(B &...) { n += 4; }
	template <class V, class... A> void vec(V &, const A &...) { n += 4; }
	template <class V> void as_far(V &) { n += 4; }
	template <class... V> void counts(V &...) { n += 4 * sizeof...(V); }
	template <class V> void each_n(V &, int) {}
	void rest(std::vector<char> &) {}
	void pieces(PullItem &) { n += 6; }
	void check(bool) {}
	template <class F, class X> void head(F MsgHeader::*, X &) {}
	template <class F, class X> void plus1(F MsgHeader::*, X &) {}
	template <class F> void ms(F MsgHeader::*, int64_t &) {}
	void why(uint16_t &) {}
	void flag(uint16_t, bool &) {}
	void name(ValueName &) {}
	void whole() {}
	void no_data() {}
};

template <class E, class... A> size_t least(const A &...a)
{
	if constexpr (is_number<E>) {
		return sizeof(E);
	} else {
		Sizer s;
		E e{};
		wire(s, e, a...);
		return s.n;
	}
}

// ---- the structs messages carry

// a name in a record's "no" (put in a list of names): uint8 the kind, uint8 the all-reduce, uint8 the slice, a byte of
// nothing, int32 at, int32 step
template <class Io> void wire(Io &io, ValueName &n)
{
	io(n.kind);
	io(n.allreduce);
	io(n.slice);
	io.pad8();
	io(n.at);
	io(n.step);
}

// a pull's item: uint8 the kind, uint8 the all-reduce, uint8 how (PullMode), uint8 the slice, int32 at, int32 step; for
// PullMode::these its pieces (count, the first its bitmap is of, the bitmap's bytes and the bitmap: Writer::pieces)
template <class Io> void wire(Io &io, PullItem &x)
{
	io(x.name.kind);
	io(x.name.allreduce);
	io.u8(x.how);
	io(x.name.slice);
	io(x.name.at);
	io(x.name.step);
	io.check(x.how <= PullMode::say);
	if (x.how == PullMode::these)
		io.pieces(x);
}

template <class Io> void wire(Io &io, CheckpointEntry &s)
{
	io(s.request_id);
	io(s.shard);
	io(s.step);
	io.u8(s.written);
}

// a request's part of a record: its flags in one word (1 it can progress, 2 it holds its next step's input, 4 it is
// catching up, 8 the request is over there)
template <class Io> void wire(Io &io, RequestStatus &s)
{
	io(s.request_id);
	io(s.attempt);
	io(s.done);
	io.bits(s.can_progress, s.has_input, s.catching, s.over);
	io(s.tokens);
	io.vec(s.retained_stages);
}

// of the request's part as last told: its attempt, its last step done, its flags (as a RequestStatus's)
template <class Io> void wire(Io &io, NeighbourReport &h)
{
	io(h.node);
	io(h.ago_ms);
	io(h.shard);
	io.u32(h.ready);
	io(h.version);
	io(h.counter);
	io.u32(h.has_said);
	io(h.said.attempt);
	io(h.said.done);
	io.bits(h.said.can_progress, h.said.has_input, h.said.catching, h.said.over);
}

template <class Io> void wire(Io &io, NodeRecord &rec)
{
	io(rec.shard);
	io.u32(rec.ready);
	io(rec.version);
	io(rec.counter);
	io.vec(rec.stores);
	io.vec(rec.checkpoints);
	io.vec(rec.requests);
	io.vec(rec.heard);
}

template <class Io> void wire(Io &io, RecordOf &r)
{
	io(r.node);
	io(r.shard);
	io.u32(r.ready);
	io(r.version);
}

// of the N nodes' groups (digest_group a group), one: its number, then a version by node of it
template <class Io> void wire(Io &io, GroupVersions &g, int N)
{
	io(g.group);
	io.check(g.group >= 0 && g.group < (N + digest_group - 1) / digest_group);
	io.each_n(g.versions, (int)std::clamp<int64_t>((int64_t)N - (int64_t)g.group * digest_group, 0, digest_group));
}

template <class Io> void wire(Io &io, PollData &p)
{
	io(p.place);
	io(p.tokens_from);
	io.check(p.tokens_from >= 0);
	io.vec(p.tokens);
	io.vec(p.about);
	io.vec(p.locations);
}

template <class Io> void wire(Io &io, NodeProgress &k)
{
	io(k.request_id);
	io(k.node);
	io(k.attempt);
	io(k.done);
}

// the request: its key, requester, tokens to generate, chunk length, then how many of the prompt and of the tokens
// generated, then each
template <class Io> void wire(Io &io, Request &q)
{
	io(q.key);
	io(q.requester);
	io(q.n_gen);
	io(q.chunk_len);
	io.counts(q.prompt, q.tokens);
}

template <class Io> void wire(Io &io, Snapshot &s)
{
	io(s.M);
	io(s.last);
	io(s.n_past);
	io.rest(s.blob);
}

// ---- each kind of message (the types in msg.h say what each field means)

template <class Io> void wire(Io &io, ValueHeader &v)
{
	io.name(v.name);
	io.flag(final_flag, v.step.final);
	io.flag(again_flag, v.step.again);
	bool in_turn = v.in_turn_ms >= 0;
	io.flag(in_turn_flag, in_turn);
	io.head(&MsgHeader::pos, v.step.pos);
	io.head(&MsgHeader::T, v.step.T);
	if (in_turn)
		io.ms(&MsgHeader::aux, v.in_turn_ms);
	else
		io.head(&MsgHeader::aux, v.allreduces_done);
	if (v.name.kind == v_token)
		io.head(&MsgHeader::aux2, v.made_in_attempt);
	else
		io.plus1(&MsgHeader::aux2, v.last_stage_step);
}

template <class Io> void wire(Io &io, BulkHeader &b)
{
	io.name(b.name);
	io.ms(&MsgHeader::aux, b.in_flight_ms);
}

template <class Io> void wire(Io &io, PullMsg &p)
{
	io.ms(&MsgHeader::aux, p.waited_ms);
	io.vec(p.items);
}

template <class Io> void wire(Io &io, RecordMsg &r)
{
	io.why(r.why);
	io.head(&MsgHeader::step, r.echo);
	io.head(&MsgHeader::to, r.refused);
	io.ms(&MsgHeader::aux, r.in_flight_ms);
	io(r.record);
	io.vec(r.names);
}

template <class Io> void wire(Io &io, RecordsOfMsg &r)
{
	uint16_t why = rec_of;
	io.why(why);
	io.plus1(&MsgHeader::attempt, r.counter_here);
	io.head(&MsgHeader::step, r.answers_ready);
	io.as_far(r.records);
}

template <class Io> void wire(Io &io, VersionsMsg &v, int N = 0)
{
	uint16_t why = v.answer ? rec_versions2 : rec_versions;
	io.why(why);
	if constexpr (Io::reads)
		v.answer = why == rec_versions2;
	io.vec(v.groups, N);
}

template <class Io> void wire(Io &io, DigestMsg &d, int groups = 0)
{
	uint16_t why = rec_digest;
	io.why(why);
	io.each_n(d.digests, groups);
}

template <class Io> void wire(Io &io, RecordAskMsg &)
{
	uint16_t why = rec_ask;
	io.why(why);
	io.no_data();
}

template <class Io> void wire(Io &io, PollMsg &p)
{
	io.head(&MsgHeader::step, p.number);
	io.head(&MsgHeader::pos, p.completed_checkpoint);
	io.head(&MsgHeader::aux, p.lowest_progress);
	io.plus1(&MsgHeader::aux2, p.last_stage_progress);
	uint16_t why = 0;	// the flags but heard_flag: these
	io.why(why);
	io.flag(poll_done, p.done);
	io.flag(poll_forward, p.forward);
	io.flag(poll_forwarded, p.forwarded);
	io(p.data);
}

template <class Io> void wire(Io &io, AssignMsg &a)
{
	io.head(&MsgHeader::to, a.shard);
	io.head(&MsgHeader::attempt, a.version);
	io.vec(a.farthest);
}

template <class Io> void wire(Io &io, NotGiven &s)
{
	io.name(s.name);
	io.whole();
	io.head(&MsgHeader::aux, s.why);
	io.head(&MsgHeader::aux2, s.wait_ms);
	io.no_data();
}

// the rows asked: the step's T, its tokens (T at least), then `what` as a pull's items (one, of v_rows)
template <class Io> void wire(Io &io, RowsAsk &a)
{
	io.name(a.what.name);
	io(a.T);
	io.vec(a.tokens);
	io.check(a.T >= 1 && (int64_t)a.tokens.size() >= a.T);
	int32_t items = 1;
	io(items);
	io.check(items == 1);
	io(a.what);
	io.check(a.what.name.kind == v_rows);
}

template <class Io> void wire(Io &io, KvCacheAskMsg &r)
{
	io.head(&MsgHeader::step, r.done);
}

template <class Io> void wire(Io &io, RelayHeader &r)
{
	io.head(&MsgHeader::pos, r.to);
	io.head(&MsgHeader::aux, r.carried.port);
	io.head(&MsgHeader::aux2, r.carried.ipv4);
}

// x written into a message: its header's fields, and its data if it says any
template <class T, class... A> void write_to(MsgHeader &h, std::vector<char> *data, const T &x, const A &...a)
{
	Writer w(h);
	wire(w, const_cast<T &>(x), a...);
	if (w.data && data)
		*data = std::move(w.d);
}

// x read out of a message (data: none, of a type of the header alone): false when not whole or not sound
template <class T, class... A> bool read_from(const MsgHeader &h, const std::vector<char> *data, T &x, const A &...a)
{
	static const std::vector<char> none;
	x = T{};
	Reader r(h, data ? *data : none);
	wire(r, x, a...);
	return r.ok;
}

template <class T> std::vector<char> pack(const T &x)
{
	MsgHeader h{};
	std::vector<char> d;
	write_to(h, &d, x);
	return d;
}

template <class T> bool unpack(const std::vector<char> &d, T &x)
{
	return read_from(MsgHeader{}, &d, x);
}

}	// namespace

// ---- what msg.h gives

std::vector<char> pack_request(const Request &q) { return pack(q); }
bool unpack_request(const std::vector<char> &d, Request &q) { return unpack(d, q); }
std::vector<char> pack_snapshot(const Snapshot &s) { return pack(s); }
bool unpack_snapshot(const std::vector<char> &d, Snapshot &s) { return unpack(d, s); }

// whether d is a whole snapshot as far as this side can tell: its head is there (the KV cache's bytes are the compute
// side's)
bool snapshot_whole(const std::vector<char> &d)
{
	return d.size() >= least<Snapshot>();
}

std::vector<char> pack_inner(const Msg &m)
{
	MsgHeader h = m.h;
	h.bytes = (uint32_t)m.data.size();	// as the wire sets it on every message it sends
	std::vector<char> d(sizeof(MsgHeader) + m.data.size());
	memcpy(d.data(), &h, sizeof(MsgHeader));
	if (!m.data.empty())
		memcpy(d.data() + sizeof(MsgHeader), m.data.data(), m.data.size());
	return d;
}

bool unpack_inner(const std::vector<char> &d, Msg &m)
{
	if (d.size() < sizeof(MsgHeader))
		return false;
	memcpy(&m.h, d.data(), sizeof(MsgHeader));
	m.data.assign(d.begin() + sizeof(MsgHeader), d.end());
	return true;
}

std::vector<char> pack_hidden(int32_t M, int32_t last, const std::vector<int32_t> &tokens, const std::vector<char> &bytes)
{
	std::vector<char> d(hidden_header_bytes((int32_t)tokens.size()) + bytes.size());
	memcpy(d.data(), &M, 4);
	memcpy(d.data() + 4, &last, 4);
	if (!tokens.empty())
		memcpy(d.data() + 8, tokens.data(), tokens.size() * 4);
	if (!bytes.empty())
		memcpy(d.data() + hidden_header_bytes((int32_t)tokens.size()), bytes.data(), bytes.size());
	return d;
}

bool hidden_shape(const std::vector<char> &d, int32_t &M, int32_t &last)
{
	if (d.size() < 8)
		return false;
	memcpy(&M, d.data(), 4);
	memcpy(&last, d.data() + 4, 4);
	return true;
}

bool hidden_of(const std::vector<char> &d, int32_t T, std::vector<int32_t> &tokens, std::vector<char> *bytes)
{
	if (T < 0 || d.size() < hidden_header_bytes(T))
		return false;
	const size_t head = hidden_header_bytes(T);
	tokens.resize(T);
	if (T)
		memcpy(tokens.data(), d.data() + 8, (size_t)T * 4);
	if (bytes)
		bytes->assign(d.begin() + (ptrdiff_t)head, d.end());
	return true;
}

ValueName name_of(const MsgHeader &h)
{
	return ValueName{ (uint8_t)(h.flags & 0xf), (uint8_t)((h.flags >> 4) & 0xff), h.to < 0 ? h.to : h.to & 0xffffff, (int32_t)h.step,
			  (uint8_t)(h.to < 0 ? 0 : (uint32_t)h.to >> 24) };
}

void encode(MsgHeader &h, const ValueHeader &v) { write_to(h, nullptr, v); }
ValueHeader value_header(const MsgHeader &h)
{
	ValueHeader v;
	read_from(h, nullptr, v);
	return v;
}
void encode(MsgHeader &h, const BulkHeader &b) { write_to(h, nullptr, b); }
BulkHeader bulk_header(const MsgHeader &h)
{
	BulkHeader b;
	read_from(h, nullptr, b);
	return b;
}
void encode(MsgHeader &h, const RelayHeader &r) { write_to(h, nullptr, r); }
RelayHeader relay_header(const MsgHeader &h)
{
	RelayHeader r;
	read_from(h, nullptr, r);
	return r;
}
void encode(Msg &m, const KvCacheAskMsg &r) { write_to(m.h, &m.data, r); }
KvCacheAskMsg kv_cache_ask(const Msg &m)
{
	KvCacheAskMsg r;
	read_from(m.h, nullptr, r);
	return r;
}

void encode(Msg &m, const PullMsg &p) { write_to(m.h, &m.data, p); }
bool decode(const Msg &m, PullMsg &p) { return read_from(m.h, &m.data, p); }
void encode(Msg &m, const RecordMsg &r) { write_to(m.h, &m.data, r); }
bool decode(const Msg &m, RecordMsg &r) { return read_from(m.h, &m.data, r); }
void encode(Msg &m, const RecordsOfMsg &r) { write_to(m.h, &m.data, r); }
bool decode(const Msg &m, RecordsOfMsg &r) { return read_from(m.h, &m.data, r); }
void encode(Msg &m, const VersionsMsg &v) { write_to(m.h, &m.data, v); }
bool decode(const Msg &m, int N, VersionsMsg &v) { return read_from(m.h, &m.data, v, N); }
void encode(Msg &m, const DigestMsg &d) { write_to(m.h, &m.data, d); }
bool decode(const Msg &m, int groups, DigestMsg &d) { return read_from(m.h, &m.data, d, groups); }
void encode(Msg &m, const RecordAskMsg &r) { write_to(m.h, &m.data, r); }
void encode(Msg &m, const PollMsg &p) { write_to(m.h, &m.data, p); }
bool decode(const Msg &m, PollMsg &p) { return read_from(m.h, &m.data, p); }
void encode(Msg &m, const AssignMsg &a) { write_to(m.h, &m.data, a); }
bool decode(const Msg &m, AssignMsg &a) { return read_from(m.h, &m.data, a); }
void encode(Msg &m, const NotGiven &s) { write_to(m.h, &m.data, s); }
bool decode(const Msg &m, NotGiven &s) { return read_from(m.h, &m.data, s); }
void encode(Msg &m, const RowsAsk &a) { write_to(m.h, &m.data, a); }
bool decode(const Msg &m, RowsAsk &a) { return read_from(m.h, &m.data, a); }

// ---- a pull's and a record's items in as many messages as their data needs

// an item's bytes as it goes
static size_t item_bytes(const PullItem &x)
{
	return least<PullItem>() + (x.how == PullMode::these ? 6 + (size_t)bitmap_bytes(x) : 0);
}

std::vector<Msg> pull_msgs(const Msg &head, const PullMsg &p, size_t max)
{
	std::vector<Msg> out;
	PullMsg part{ p.waited_ms, {} };
	size_t bytes = sizeof(int32_t);
	auto flush = [&] {
		Msg m = head;
		encode(m, part);
		out.push_back(std::move(m));
		part.items.clear();
		bytes = sizeof(int32_t);
	};
	for (const PullItem &x : p.items) {
		if (!part.items.empty() && bytes + item_bytes(x) > max)
			flush();
		part.items.push_back(x);
		bytes += item_bytes(x);
	}
	if (!part.items.empty())
		flush();
	return out;
}

std::vector<Msg> record_msgs(const Msg &head, RecordMsg r, size_t max)
{
	auto encoded = [&](const RecordMsg &x) {
		Msg m = head;
		encode(m, x);
		return m;
	};
	Msg whole = encoded(r);
	while (whole.data.size() > max && !r.record.heard.empty()) {
		r.record.heard.pop_back();
		whole = encoded(r);
	}
	if (whole.data.size() <= max || r.names.empty())
		return { std::move(whole) };
	const std::vector<ValueName> names = std::move(r.names);
	r.names.clear();
	const size_t name_bytes = least<ValueName>();
	const size_t base = encoded(r).data.size(), each = max > base + name_bytes ? (max - base) / name_bytes : 1;
	std::vector<Msg> out;
	for (size_t i = 0; i < names.size(); i += each) {
		r.names.assign(names.begin() + (long)i, names.begin() + (long)std::min(names.size(), i + each));
		out.push_back(encoded(r));
	}
	return out;
}

}	// namespace protocol
