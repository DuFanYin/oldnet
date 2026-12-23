#include "protocol/datagram.h"

#include <algorithm>
#include <cstring>
#include <format>

#include "protocol/bytes.h"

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
	case Kind::snapshot: return std::format("X({},{},{}){}", at, step == NONE ? "now" : std::to_string(step), by, round == packed_round ? "*" : "");
	case Kind::weights: return std::format("W({},{})", at, step);
	case Kind::rows: return std::format("R({},{})", at, step);
	}
	return "?";
}

namespace {

constexpr uint8_t version = 3;
constexpr uint32_t form = 7;	// the datagram's form: what it carries and how (of the group's identity)
constexpr uint32_t form = 11;	// the datagram's form: what it carries and how (of the group's identity)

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
		put(n.by);
		put(n.slice);
	}
	void put_attempt(const Attempt &a)
	{
		put(a.number);
		put(a.start);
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
		n.by = get<int32_t>();
		n.slice = get<int16_t>();
		if (n.kind < Kind::request || n.kind > Kind::rows)
			ok = false;
		return n;
	}
	Attempt attempt()
	{
		Attempt a;
		a.number = get<uint32_t>();
		a.start = get<int32_t>();
		return a;
	}
};

void put_head(Writer &w, const Datagram &d)
{
	w.put(version);
	w.put(d.from);
	for (const Stamp *s : { &d.stamp, &d.echo }) {
		w.put(s->life.incarnation);
		w.put(s->life.draw);
		w.put(s->t);
	}
	const Self &self = d.self;
	w.put(self.shard);
	w.put((uint8_t)(self.role | self.loaded << 1 | self.spare << 2));
	w.put(self.coordinator);
	w.put(self.coordinator_age);
	w.put((uint8_t)d.sections.size());
	for (const Section &s : d.sections) {
		w.put(s.lane);
		const Told &t = s.told;
		w.put(t.admission.epoch);
		w.put_request(t.admission.request);
		w.put((uint8_t)t.done);
		w.put(t.collected);
		w.put(t.completed);
		w.put_attempt(t.attempt);
		w.put(t.watermark);
		const LaneRecord &r = s.rec;
		w.put((uint8_t)((r.prompt ? 1 : 0) | (r.handed ? 2 : 0)));
		w.put_attempt(r.attempt);
		w.put(r.cache);
		w.put(r.since);
		w.put(r.step);
		w.put(r.round);
		w.put(r.tokens);
		w.put((uint8_t)r.stored.size());
		for (const auto &[q, c] : r.stored) {
			w.put(q);
			w.put(c);
		}
		w.put((uint8_t)r.made.size());
		for (const Made &m : r.made) {
			w.put(m.shard);
			w.put(m.since);
			w.put(m.upto);
		}
	}
	w.put(d.wish);
	for (const std::vector<Guest> *gs : { &d.guests, &d.holders }) {
		w.put((uint8_t)gs->size());
		for (const Guest &g : *gs) {
			w.put(g.node);
			w.put(g.shard);
		}
	}
	w.put((uint8_t)d.asking);
	w.put((uint8_t)d.asks.size());
	for (const Ask &a : d.asks) {
		w.put_name(a.name);
		w.put(a.off);
		w.put(a.len | (a.ready ? 1u << 31 : 0));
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

std::vector<char> encode(const Datagram &d)
{
	Writer w;
	put_head(w, d);
	if (d.piece)
		w.out.insert(w.out.end(), d.piece->bytes.begin(), d.piece->bytes.end());
	return std::move(w.out);
}

// as put_head writes them
size_t section_size(const Section &s)
{
	return 64 + 8 * s.rec.stored.size();	// the lane, what it is told (33), the record (30, and 8 a checkpoint)
	// the lane, what it is told (37), the record (29, its checkpoints, and what it made before: how many, and each)
	return 68 + stored_bytes(s.rec) + 12 * s.rec.made.size();
}

size_t header_size(const Datagram &d)
{
	size_t n = 63 + 8 * d.guests.size() + ask_bytes * d.asks.size();	// the version, from, the stamps, self, wish, the counts
	// the group, from, the stamps, self, wish, the counts
	size_t n = 67 + 8 * (d.guests.size() + d.holders.size()) + ask_bytes * d.asks.size();
	for (const Section &s : d.sections)
		n += section_size(s);
	return n + name_bytes + 12;	// a piece's header: its name, offset, total and size
}

bool decode(const std::vector<char> &bytes, Datagram &d)
{
	Reader r{ bytes };
	d = Datagram{};
	if (r.get<uint8_t>() != version)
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
	self.coordinator = r.get<int32_t>();
	self.coordinator_age = r.get<uint64_t>();
	for (int k = r.get<uint8_t>(); k > 0 && r.ok; k--) {
		Section s;
		s.lane = r.get<uint8_t>();
		Told &t = s.told;
		t.admission.epoch = r.get<uint32_t>();
		t.admission.request = r.request();
		t.done = r.get<uint8_t>() != 0;
		t.collected = r.get<int32_t>();
		t.completed = r.get<int32_t>();
		t.attempt = r.attempt();
		t.watermark = r.get<int32_t>();
		LaneRecord &c = s.rec;
		const uint8_t has = r.get<uint8_t>();
		c.prompt = (has & 1) != 0;
		c.handed = (has & 2) != 0;
		c.attempt = r.attempt();
		c.cache = r.get<int32_t>();
		c.since = r.get<int32_t>();
		c.step = r.get<int32_t>();
		c.round = r.get<int32_t>();
		c.tokens = r.get<int32_t>();
		for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
			const int32_t q = r.get<int32_t>();
			c.stored.emplace_back(q, r.get<int32_t>());
		}
		for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
			Made m;
			m.shard = r.get<int32_t>();
			m.since = r.get<int32_t>();
			m.upto = r.get<int32_t>();
			c.made.push_back(m);
		}
		d.sections.push_back(std::move(s));
	}
	d.wish = r.get<int32_t>();
	for (std::vector<Guest> *gs : { &d.guests, &d.holders })
		for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
			Guest g;
			g.node = r.get<int32_t>();
			g.shard = r.get<int32_t>();
			gs->push_back(g);
		}
	d.asking = r.get<uint8_t>() != 0;
	for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
		Ask a;
		a.name = r.name();
		a.off = r.get<uint32_t>();
		a.len = r.get<uint32_t>();
		a.ready = a.len >> 31;
		a.len &= ~(1u << 31);
		d.asks.push_back(a);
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
