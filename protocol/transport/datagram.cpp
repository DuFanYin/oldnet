#include "protocol/transport/datagram.h"

#include <algorithm>
#include <cstring>
#include <format>

#include "protocol/base/bytes.h"

namespace protocol {

std::string RequestId::str() const { return *this ? std::format("{}/{}", requester, number) : "none"; }

std::string Name::str() const
{
	switch (kind) {
	case Kind::request: return "request";
	case Kind::token: return std::format("Y({})", step);
	case Kind::handed: return std::format("H({},{})", at, step);
	case Kind::part: return std::format("A({},{},{}){}", at, (int)round, step, slice >= 0 ? std::format("/{}", slice) : "");
	case Kind::sum: return std::format("S({},{},{}){}", at, (int)round, step, slice >= 0 ? std::format("/{}", slice) : "");
	case Kind::weights: return std::format("W({},{})", at, step);
	case Kind::rows: return std::format("R({},{})", at, step);
	case Kind::tables: return std::format("T({},{})", at, step);
	}
	return "?";
}

namespace {

constexpr uint32_t form = 28;	// the datagram's form: what it carries and how (of the group's identity)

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
	// A roster's entry: the node, its life and its count; the shard it is on; of its storage, the layout's shards it
	// lacks and the stages it lacks the tables of, each if any (a byte says which), and the shards it holds besides,
	// one by one; the shards it left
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
	// (as put_listing writes it, and no other way: the shards it names ascending, none past the most a layout has, and of
	// those it left no more than an entry says)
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

// what an answer says where one of a value held says the bytes before it: not held; not held, and its ask kept; being read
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
	w.put((uint8_t)(self.role | self.loaded << 1 | self.spare << 2 | !as_layout << 3 | d.over << 4));
	w.put(self.coordinator);
	w.put(self.coordinator_age);
	if (!as_layout) {	// its storage is not as the layout has it: what it lacks, what it holds besides
		w.put(off.lacks);
		w.put((uint8_t)(off.more.size() | (off.no_tables != 0) << 7));
		if (off.no_tables)
			w.put(off.no_tables);
		for (uint8_t b : off.more)
			w.put(b);
	}
	const Told &t = d.section.told;
	w.put(t.admission.epoch);
	w.put_request(t.admission.request);
	w.put((uint8_t)t.done);
	w.put(t.collected);
	const LaneRecord &r = d.section.rec;
	w.put((uint8_t)((r.prompt ? 1 : 0) | (r.handed ? 2 : 0)));
	w.put(r.cache);
	w.put(r.step);
	w.put((int16_t)r.round);	// (-1, or an all-reduce: under 256)
	w.put(r.tokens);
	w.put(r.log_to.shared);
	w.put(r.log_to.parts);
	w.put(d.roster);
	w.put((uint8_t)(d.asking | !d.entries.empty() << 1 | !d.answers.empty() << 2 | d.meeting << 3 | !d.ago.empty() << 4 | !d.requests.empty() << 5));
	if (!d.entries.empty()) {
		w.put((uint8_t)d.entries.size());
		for (const Listing &e : d.entries)
			w.put_listing(e);
	}
	if (!d.requests.empty()) {
		w.put((uint8_t)d.requests.size());
		w.put(d.top);
		for (const RequestSaid &s : d.requests) {
			w.put_request(s.request);
			w.put(s.epoch);
			w.put(s.ended ? -1 : s.tokens);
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
		w.put(a.len | (uint32_t)a.of << 29 | (a.ready ? 1u << 31 : 0));
	}
	if (!d.answers.empty()) {
		w.put((uint8_t)d.answers.size());
		for (const Answer &s : d.answers) {
			w.put_name(s.name);
			w.put(!s.held ? s.kept ? not_held_kept : not_held : s.reading ? held_reading : s.ahead);
		}
	}
	w.put((uint8_t)(d.piece ? 1 + d.piece->parity : 0));	// none; a piece; the parity of so many (parity_most at most)
	if (d.piece) {
		w.put_name(d.piece->name);
		w.put(d.piece->off);
		w.put(d.piece->total);
		w.put((uint32_t)d.piece->bytes.size());
	}
}

}	// namespace

size_t listing_bytes(const Listing &e)
{
	// the node, its life, its count, the shard, which of the two it lacks; the counts of the shards held besides and left
	return 19 + (e.storage.lacks ? 4 : 0) + (e.storage.no_tables ? 4 : 0) + 2 + 2 * e.storage.besides().size() + 1 + 2 * e.left.size();
}

uint64_t listing_digest(const Listing &e)
{
	Writer w;
	w.put_listing(e);
	uint64_t h = 14695981039346656037ull;	// FNV-1a of its bytes, then mixed, so that the xor of many is as good as each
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
	for (uint64_t v : { (uint64_t)t.n_ctx, t.range_bytes, (uint64_t)t.order_asked, (uint64_t)t.requesters_heard, t.link.trip_ns, up, down,
			    (uint64_t)t.allreduce_slices, times.poll, times.timeout, times.meet })
		mix(v);
	// the model's shape: which values there are, and how many bytes each all-reduce, what is handed on and each shard's weights are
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
	if (d.piece)
		w.out.insert(w.out.end(), d.piece->bytes.begin(), d.piece->bytes.end());
	return std::move(w.out);
}

std::vector<char> encode_bulk(const Piece &p, uint32_t group)
{
	Writer w;
	w.out.reserve(bulk_head_bytes + p.bytes.size());
	w.put(bulk_identity(group));
	w.put_name(p.name);
	w.put(p.off);
	w.put(p.total);
	w.put(p.parity);
	w.out.insert(w.out.end(), p.bytes.begin(), p.bytes.end());
	return std::move(w.out);
}

bool begins_bulk(const std::vector<char> &bytes, uint32_t group)
{
	return Reader{ bytes }.get<uint32_t>() == bulk_identity(group);
}

bool decode_bulk(const std::vector<char> &bytes, uint32_t group, Piece &p)
{
	Reader r{ bytes };
	if (r.get<uint32_t>() != bulk_identity(group))
		return false;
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
	// the group, from, the stamps, self, the counts (and room for a piece's own)
	return head_bytes + section_bytes + storage_bytes(d.self.storage) + requests_bytes(d.requests.size()) + listings_bytes(d.entries) + ask_bytes * d.asks.size() +
	       (d.answers.empty() ? 0 : 1 + answer_bytes * d.answers.size()) + d.ago.size();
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
	self.role = flags & 1;
	self.loaded = flags & 2;
	self.spare = flags & 4;
	d.over = flags & 16;
	self.coordinator = r.get<int32_t>();
	self.coordinator_age = r.get<uint64_t>();
	if (flags & 8) {
		OffLayout &off = self.storage;
		off.lacks = r.get<uint32_t>();
		const uint8_t more = r.get<uint8_t>();
		if (more & 0x80)
			off.no_tables = r.get<uint32_t>();
		for (int n = more & 0x7f; n > 0 && r.ok; n--)
			off.more.push_back(r.get<uint8_t>());
	}
	Told &t = d.section.told;
	t.admission.epoch = r.get<uint32_t>();
	t.admission.request = r.request();
	t.done = r.get<uint8_t>() != 0;
	t.collected = r.get<int32_t>();
	LaneRecord &c = d.section.rec;
	const uint8_t has = r.get<uint8_t>();
	c.prompt = (has & 1) != 0;
	c.handed = (has & 2) != 0;
	c.cache = r.get<int32_t>();
	c.step = r.get<int32_t>();
	c.round = r.get<int16_t>();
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
		if (n == 0 || n > (int)requests_most)
			return false;
		d.top = r.get<uint32_t>();
		for (int k = 0; k < n && r.ok; k++) {
			RequestSaid s;
			s.request = r.request();
			s.epoch = r.get<uint32_t>();
			const int32_t tokens = r.get<int32_t>();
			s.ended = tokens < 0;
			s.tokens = std::max(tokens, 0);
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
		a.len &= (1u << 29) - 1;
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
	if (const uint8_t piece = r.get<uint8_t>()) {
		Piece p;
		p.parity = (uint8_t)(piece - 1);
		p.name = r.name();
		p.off = r.get<uint32_t>();
		p.total = r.get<uint32_t>();
		const uint32_t n = r.get<uint32_t>();
		if (!r.ok || r.at + n != bytes.size() || (uint64_t)p.off + n > p.total)
			return false;
		p.bytes.assign(bytes.begin() + (ptrdiff_t)r.at, bytes.end());
		d.piece = std::move(p);
		return true;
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

std::vector<char> encode_request(const Request &r)
{
	std::vector<char> b;
	for (int32_t v : { r.id.requester, (int32_t)r.id.number, r.n_gen, r.chunk_len, (int32_t)r.prompt.size() })
		put_int(b, v);
	for (int32_t t : r.prompt)
		put_int(b, t);
	return b;
}

bool decode_request(const std::vector<char> &b, Request &r)
{
	if (b.size() < 20)
		return false;
	r.id = RequestId{ int_at(b, 0), (uint32_t)int_at(b, 4) };
	r.n_gen = int_at(b, 8);
	r.chunk_len = int_at(b, 12);
	const int32_t m = int_at(b, 16);
	if (m < 0 || b.size() != 20 + 4 * (size_t)m)
		return false;
	r.prompt.resize((size_t)m);
	for (int32_t k = 0; k < m; k++)
		r.prompt[(size_t)k] = int_at(b, 20 + 4 * (size_t)k);
	return true;
}

}	// namespace protocol
