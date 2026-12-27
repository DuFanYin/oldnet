#include "protocol/transport/datagram.h"

#include <algorithm>
#include <bit>
#include <cstring>

namespace protocol {

namespace {

constexpr uint32_t form = 35;	// wire format version; part of the group's identity

struct Writer {
	std::vector<char> out;
	template <class T> void put(T v)
	{
		const size_t n = out.size();
		out.resize(n + sizeof v);
		memcpy(out.data() + n, &v, sizeof v);
	}
	void put_request(const RequestId &r)
	{
		put(r.requester);
		put(r.number);
	}
	void put_name(const Name &n)
	{
		put_request(n.request);
		put((uint8_t)n.kind);
		put(n.round);
		put(n.at);
		put(n.step);
		put(n.slice);
	}
	// A roster entry on the wire. `lacks` and `no_tables` are present only when nonzero; a flags byte says which.
	void put_listing(const Listing &e)
	{
		put(e.node);
		put(e.life.incarnation);
		put(e.life.draw);
		put(e.seq);
		put((int16_t)e.shard);
		const OffLayout &o = e.storage;
		put((uint8_t)((o.lacks != 0) | (o.no_tables != 0) << 1));
		if (o.lacks)
			put(o.lacks);
		if (o.no_tables)
			put(o.no_tables);
		const std::vector<int32_t> more = o.besides();
		put((uint16_t)more.size());
		for (int32_t q : more)
			put((uint16_t)q);
		put((uint8_t)e.left.size());
		for (int32_t q : e.left)
			put((uint16_t)q);
	}
};

struct Reader {
	const std::vector<char> &in;
	size_t at = 0;
	bool ok = true;
	template <class T> T get()
	{
		T v{};
		if (at + sizeof v > in.size()) {
			ok = false;
			return v;
		}
		memcpy(&v, in.data() + at, sizeof v);
		at += sizeof v;
		return v;
	}
	RequestId request()
	{
		RequestId r;
		r.requester = get<int32_t>();
		r.number = get<uint32_t>();
		return r;
	}
	Name name()
	{
		Name n;
		n.request = request();
		n.kind = (Kind)get<uint8_t>();
		n.round = get<uint8_t>();
		n.at = get<int32_t>();
		n.step = get<int32_t>();
		n.slice = get<int16_t>();
		if (n.kind < Kind::request || n.kind > Kind::tables)
			ok = false;
		return n;
	}
	// Accepts only what put_listing can write: shard lists strictly ascending and below shards_most, at most
	// left_most shards left, flags that match nonzero fields.
	Listing listing()
	{
		Listing e;
		e.node = get<int32_t>();
		e.life.incarnation = get<uint32_t>();
		e.life.draw = get<uint32_t>();
		e.seq = get<uint32_t>();
		e.shard = get<int16_t>();
		const uint8_t has = get<uint8_t>();
		if (has & 1)
			e.storage.lacks = get<uint32_t>();
		if (has & 2)
			e.storage.no_tables = get<uint32_t>();
		int32_t last = -1;
		const auto shard = [&] {
			const int32_t q = get<uint16_t>();
			if (q <= last || q >= shards_most)
				ok = false;
			return last = q;
		};
		for (int n = get<uint16_t>(); n > 0 && ok; n--)
			if (const int32_t q = shard(); ok)
				e.storage.hold_besides(q);
		last = -1;
		const int left = get<uint8_t>();
		ok = ok && left <= (int)left_most;
		for (int n = left; n > 0 && ok; n--)
			if (const int32_t q = shard(); ok)
				e.left.push_back(q);
		if (e.shard < -1 || e.shard >= shards_most || has > 3 || ((has & 1) && !e.storage.lacks) || ((has & 2) && !e.storage.no_tables))
			ok = false;
		return e;
	}
};

// Codes in an answer's `ahead` field on the wire: not held; not held and the ask kept; held and being read from
// storage.
constexpr uint32_t not_held = UINT32_MAX, not_held_kept = UINT32_MAX - 1, held_reading = UINT32_MAX - 2;

void put_head(Writer &w, const Datagram &d, uint32_t group)
{
	w.put(group);
	w.put(d.from);
	for (const Stamp *s : { &d.stamp, &d.echo }) {
		w.put(s->life.incarnation);
		w.put(s->life.draw);
		w.put(s->t);
	}
	const Self &self = d.self;
	w.put(self.shard);
	const OffLayout &off = self.storage;
	const bool as_layout = off == OffLayout{};
	w.put((uint8_t)(self.loaded << 1 | !as_layout << 3));
	if (!as_layout) {
		w.put(off.lacks);
		w.put((uint8_t)(off.more.size() | (off.no_tables != 0) << 7));
		if (off.no_tables)
			w.put(off.no_tables);
		for (uint8_t b : off.more)
			w.put(b);
	}
	w.put_request(d.section.request);
	const LaneRecord &r = d.section.rec;
	w.put((uint8_t)(r.prompt ? 1 : 0));
	w.put(r.cache);
	w.put(r.step);
	w.put(r.tokens);
	w.put(r.log_to.shared);
	w.put(r.log_to.parts);
	w.put(d.roster);
	w.put((uint8_t)(d.asking | !d.entries.empty() << 1 | !d.answers.empty() << 2 | d.meeting << 3 | !d.ago.empty() << 4 | (d.next || !d.requests.empty()) << 5 |
			  d.as_before.has_value() << 6 | d.as_before_answer.has_value() << 7));
	if (!d.entries.empty()) {
		w.put((uint8_t)d.entries.size());
		for (const Listing &e : d.entries)
			w.put_listing(e);
	}
	if (d.next || !d.requests.empty()) {
		w.put((uint8_t)d.requests.size());
		w.put(d.next);
		for (const RequestSaid &s : d.requests) {
			w.put_request(s.request);
			w.put(s.tokens);
		}
	}
	if (!d.ago.empty()) {
		w.put(d.ago_from);
		w.put((uint16_t)d.ago.size());
		for (uint8_t a : d.ago)
			w.put(a);
	}
	w.put((uint8_t)d.asks.size());
	for (const Ask &a : d.asks) {
		w.put_name(a.name);
		w.put(a.off);
		w.put(a.len | (a.lost ? 1u << 28 : 0) | (uint32_t)a.of << 29 | (a.ready ? 1u << 31 : 0));
	}
	if (!d.answers.empty()) {
		w.put((uint8_t)d.answers.size());
		for (const Answer &s : d.answers) {
			w.put_name(s.name);
			w.put(!s.held ? s.kept ? not_held_kept : not_held : s.reading ? held_reading : s.ahead);
		}
	}
	if (d.as_before) {
		w.put(d.as_before->count);
		w.put(d.as_before->digest);
	}
	if (d.as_before_answer) {
		w.put((uint8_t)d.as_before_answer->same);
		w.put(d.as_before_answer->digest);
	}
}

}	// namespace

uint32_t name_digest(const Name &n)
{
	Writer w;
	w.put_name(n);
	uint64_t h = 14695981039346656037ull;	// FNV-1a over the name's wire bytes, folded to 32 bits
	for (char c : w.out) {
		h ^= (uint8_t)c;
		h *= 1099511628211ull;
	}
	return (uint32_t)(h ^ h >> 32);
}

size_t listing_bytes(const Listing &e)
{
	// 19: node 4, life 8, seq 4, shard 2, flags 1; then the optional words and the two counted lists
	return 19 + (e.storage.lacks ? 4 : 0) + (e.storage.no_tables ? 4 : 0) + 2 + 2 * e.storage.besides().size() + 1 + 2 * e.left.size();
}

uint64_t listing_digest(const Listing &e)
{
	Writer w;
	w.put_listing(e);
	// FNV-1a over its wire bytes, then a finalizer, so that the xor of many digests is as good as each
	uint64_t h = 14695981039346656037ull;
	for (char c : w.out) {
		h ^= (uint8_t)c;
		h *= 1099511628211ull;
	}
	h ^= h >> 30;
	h *= 0xbf58476d1ce4e5b9ull;
	h ^= h >> 27;
	h *= 0x94d049bb133111ebull;
	return h ^ (h >> 31);
}

uint32_t group_identity(const Layout &l, const Terms &t, const Timing &times)
{
	uint64_t h = 14695981039346656037ull;	// FNV-1a, of each number's eight bytes
	const auto mix = [&](uint64_t v) {
		for (int k = 0; k < 8; k++) {
			h ^= (v >> (8 * k)) & 0xff;
			h *= 1099511628211ull;
		}
	};
	mix(form);
	mix(piece_bytes);
	for (int v : { l.G, l.P, l.S, l.N, (int)l.stores.size(), (int)l.table_stages.size() })
		mix((uint64_t)v);
	for (const std::set<int> &stored : l.stores) {
		mix(stored.size());
		for (int q : stored)
			mix((uint64_t)q);
	}
	for (int g : l.table_stages)
		mix((uint64_t)g);
	uint64_t up = 0, down = 0;
	memcpy(&up, &t.link.up_mbit, sizeof up);
	memcpy(&down, &t.link.down_mbit, sizeof down);
	for (uint64_t v : { (uint64_t)t.n_ctx, t.range_bytes, (uint64_t)t.requesters_heard, t.link.trip_ns, t.link.jitter_ns, up, down,
			    (uint64_t)t.allreduce_slices, times.poll, times.timeout, times.meet })
		mix(v);
	mix(t.model.stages.size());
	for (const ModelShape::Stage &s : t.model.stages) {
		mix(s.allreduces.size());
		for (const AllreduceBytes &a : s.allreduces)
			for (uint64_t v : { (uint64_t)a.own, (uint64_t)a.added })
				mix(v);
		for (uint64_t v : { (uint64_t)s.handoff.own, (uint64_t)s.handoff.added, s.handed_bytes, (uint64_t)s.rows_history, s.shard_bytes, s.tables_bytes })
			mix(v);
	}
	return (uint32_t)(h ^ (h >> 32));
}

std::vector<char> encode(const Datagram &d, uint32_t group)
{
	Writer w;
	put_head(w, d, group);
	return std::move(w.out);
}

std::vector<char> encode_piece(const Piece &p, int32_t from, uint32_t group)
{
	Writer w;
	w.out.reserve(piece_head_bytes + p.bytes.size());
	w.put(piece_identity(group));
	w.put(from);
	w.put_name(p.name);
	w.put(p.off);
	w.put(p.total);
	w.put(p.parity);
	w.out.insert(w.out.end(), p.bytes.begin(), p.bytes.end());
	return std::move(w.out);
}

std::optional<Kind> piece_kind(const std::vector<char> &bytes, uint32_t group)
{
	Reader r{ bytes };
	if (r.get<uint32_t>() != piece_identity(group))
		return std::nullopt;
	r.get<int32_t>();
	const Name n = r.name();
	return r.ok ? std::optional<Kind>(n.kind) : std::nullopt;
}

bool decode_piece(const std::vector<char> &bytes, uint32_t group, Piece &p, int32_t *from)
{
	Reader r{ bytes };
	if (r.get<uint32_t>() != piece_identity(group))
		return false;
	const int32_t sender = r.get<int32_t>();
	if (from)
		*from = sender;
	p.name = r.name();
	p.off = r.get<uint32_t>();
	p.total = r.get<uint32_t>();
	p.parity = r.get<uint8_t>();
	if (!r.ok || (uint64_t)p.off + (bytes.size() - r.at) > p.total)
		return false;
	p.bytes.assign(bytes.begin() + (ptrdiff_t)r.at, bytes.end());
	return true;
}

size_t header_size(const Datagram &d)
{
	return head_bytes + section_bytes + storage_bytes(d.self.storage) + requests_bytes(d) + listings_bytes(d.entries) + ask_bytes * d.asks.size() +
	       (d.answers.empty() ? 0 : 1 + answer_bytes * d.answers.size()) + (d.ago.empty() ? 0 : ago_head_bytes + d.ago.size()) +
	       (d.as_before ? as_before_bytes : 0) + (d.as_before_answer ? as_before_answer_bytes : 0);
}

size_t answers_size(size_t answers, bool as_before)
{
	return (answers == 0 ? 0 : 1 + answer_bytes * answers) + (as_before ? as_before_answer_bytes : 0);
}

void put_answers(Datagram &d, std::vector<Answer> &&answers, const std::optional<AsBefore::Answer> &as_before)
{
	d.as_before_answer = as_before;
	while (!answers.empty() && header_size(d) + answers_size(answers.size(), false) > datagram_bytes)
		answers.pop_back();
	d.answers = std::move(answers);
}

bool decode(const std::vector<char> &bytes, uint32_t group, Datagram &d)
{
	Reader r{ bytes };
	d = Datagram{};
	if (r.get<uint32_t>() != group)
		return false;
	d.from = r.get<int32_t>();
	for (Stamp *s : { &d.stamp, &d.echo }) {
		s->life.incarnation = r.get<uint32_t>();
		s->life.draw = r.get<uint32_t>();
		s->t = r.get<uint64_t>();
	}
	Self &self = d.self;
	self.shard = r.get<int32_t>();
	const uint8_t flags = r.get<uint8_t>();
	self.loaded = flags & 2;
	if (flags & 8) {
		OffLayout &off = self.storage;
		off.lacks = r.get<uint32_t>();
		const uint8_t more = r.get<uint8_t>();
		if (more & 0x80)
			off.no_tables = r.get<uint32_t>();
		for (int n = more & 0x7f; n > 0 && r.ok; n--)
			off.more.push_back(r.get<uint8_t>());
	}
	d.section.request = r.request();
	LaneRecord &c = d.section.rec;
	const uint8_t has = r.get<uint8_t>();
	c.prompt = (has & 1) != 0;
	c.cache = r.get<int32_t>();
	c.step = r.get<int32_t>();
	c.tokens = r.get<int32_t>();
	c.log_to.shared = r.get<int32_t>();
	c.log_to.parts = r.get<int32_t>();
	d.roster = r.get<uint64_t>();
	const uint8_t asking = r.get<uint8_t>();
	d.asking = asking & 1;
	if (asking & 2)
		for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--)
			d.entries.push_back(r.listing());
	d.meeting = (asking & 8) != 0;
	if (asking & 32) {
		const int n = r.get<uint8_t>();
		d.next = r.get<uint32_t>();
		if ((n == 0 && !d.next) || n > (int)requests_most)
			return false;
		for (int k = 0; k < n && r.ok; k++) {
			RequestSaid s;
			s.request = r.request();
			s.tokens = r.get<int32_t>();
			d.requests.push_back(s);
		}
	}
	if (asking & 16) {
		d.ago_from = r.get<uint16_t>();
		const size_t n = r.get<uint16_t>();
		if (n == 0 || n > ago_most)
			return false;
		for (size_t k = 0; k < n && r.ok; k++)
			d.ago.push_back(r.get<uint8_t>());
	}
	for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
		Ask a;
		a.name = r.name();
		a.off = r.get<uint32_t>();
		a.len = r.get<uint32_t>();
		a.ready = a.len >> 31;
		a.of = (Class)(a.len >> 29 & 3);
		a.lost = a.len >> 28 & 1;
		a.len &= (1u << 28) - 1;
		r.ok = r.ok && (size_t)a.of < classes;
		d.asks.push_back(a);
	}
	if (asking & 4)
		for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
			Answer s;
			s.name = r.name();
			const uint32_t ahead = r.get<uint32_t>();
			s.held = ahead <= held_reading;
			s.reading = ahead == held_reading;
			s.ahead = ahead < held_reading ? ahead : 0;
			s.kept = ahead == not_held_kept;
			d.answers.push_back(s);
		}
	if (asking & 64) {
		AsBefore all;
		all.count = r.get<uint16_t>();
		all.digest = r.get<uint32_t>();
		d.as_before = all;
	}
	if (asking & 128) {
		AsBefore::Answer s;
		const uint8_t same = r.get<uint8_t>();
		s.same = same == 1;
		s.digest = r.get<uint32_t>();
		r.ok = r.ok && same <= 1;
		d.as_before_answer = s;
	}
	return r.ok && r.at == bytes.size();
}

std::vector<uint32_t> pieces_asked(const Ask &a, uint32_t total, uint32_t window)
{
	std::vector<uint32_t> out;
	uint32_t off = a.off - a.off % piece_bytes;
	if (total > 0 && off >= total)
		off = 0;
	const uint32_t end = (uint32_t)std::min<uint64_t>(total, (uint64_t)off + (a.len ? a.len : window));
	do {
		out.push_back(off);
		off += std::min(piece_bytes, total - off);
	} while (off < end);
	return out;
}

Piece piece_at(const Name &n, const std::vector<char> &bytes, uint32_t off)
{
	const uint32_t total = (uint32_t)bytes.size();
	const uint32_t k = piece_len(total, off);
	return Piece{ n, off, total, std::vector<char>(bytes.begin() + std::min(off, total), bytes.begin() + std::min(off, total) + k) };
}

Piece parity_at(const Name &n, const std::vector<char> &bytes, uint32_t off, uint32_t count)
{
	const uint32_t total = (uint32_t)bytes.size();
	Piece p{ n, off, total, std::vector<char>(piece_len(total, off)), (uint8_t)count };
	for (uint32_t i = 0; i < count; i++) {
		const uint32_t from = off + i * piece_bytes, len = piece_len(total, from);
		for (uint32_t b = 0; b < len; b++)
			p.bytes[b] ^= bytes[from + b];
	}
	return p;
}

bool parity_fits(const Piece &p)
{
	return p.parity > 0 && p.off % piece_bytes == 0 && p.off / piece_bytes + p.parity <= pieces_of(p.total) && p.bytes.size() == piece_len(p.total, p.off);
}

std::vector<char> restored(const Piece &p, const std::vector<char> &bytes, uint32_t k)
{
	std::vector<char> out = p.bytes;
	for (uint32_t i = 0; i < p.parity; i++) {
		const uint32_t from = p.off + i * piece_bytes, len = piece_len(p.total, from);
		if (from / piece_bytes != k)
			for (uint32_t b = 0; b < len; b++)
				out[b] ^= bytes[from + b];
	}
	out.resize(piece_len(p.total, k * piece_bytes));
	return out;
}

std::vector<Piece> pieces_asked(const Ask &a, const std::vector<char> &bytes, uint32_t window)
{
	std::vector<Piece> out;
	for (uint32_t off : pieces_asked(a, (uint32_t)bytes.size(), window))
		out.push_back(piece_at(a.name, bytes, off));
	return out;
}

namespace {

// Whether what is said of a node's shards is within the layout: the one it is on, those its storage holds besides (a
// bit each, no byte past the last shard's), those it left (ascending, as a datagram has them).
bool of_layout(const Layout &l, int32_t shard, const OffLayout &storage, const std::vector<int32_t> &left = {})
{
	const std::vector<uint8_t> &more = storage.more;
	// one past the last it holds besides
	const size_t past = more.empty() ? 0 : 8 * (more.size() - 1) + (size_t)std::bit_width(more.back());
	return shard < l.S && more.size() <= ((size_t)l.S + 7) / 8 && past <= (size_t)l.S && (left.empty() || left.back() < l.S);
}

}	// namespace

bool of_layout(const Layout &l, const Graph &graph, const Datagram &d)
{
	return std::all_of(d.asks.begin(), d.asks.end(), [&](const Ask &a) { return graph.of_layout(a.name); }) &&
	       std::all_of(d.answers.begin(), d.answers.end(), [&](const Answer &s) { return graph.of_layout(s.name); }) && of_layout(l, d.self.shard, d.self.storage) &&
	       std::all_of(d.entries.begin(), d.entries.end(), [&](const Listing &e) { return of_layout(l, e.shard, e.storage, e.left); });
}

}	// namespace protocol
