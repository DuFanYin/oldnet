#include "protocol/datagram.h"

#include <algorithm>
#include <cstring>
#include <format>

namespace protocol {

std::string Name::str() const
{
	switch (kind) {
	case Kind::request: return "request";
	case Kind::token: return std::format("Y({})", step);
	case Kind::handed: return std::format("H({},{})", at, step);
	case Kind::part: return std::format("A({},{},{}){}", at, (int)round, step, slice >= 0 ? std::format("/{}", slice) : "");
	case Kind::sum: return std::format("S({},{},{}){}", at, (int)round, step, slice >= 0 ? std::format("/{}", slice) : "");
	case Kind::snapshot: return std::format("X({},{},{})", at, step, by);
	case Kind::weights: return std::format("W({},{})", at, step);
	case Kind::rows: return std::format("R({},{})", at, step);
	}
	return "?";
}

namespace {

constexpr uint8_t version = 2;

struct Writer {
	std::vector<char> out;
	template <class T> void put(T v)
	{
		const size_t n = out.size();
		out.resize(n + sizeof v);
		memcpy(out.data() + n, &v, sizeof v);
	}
	void put_name(const Name &n)
	{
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
	Name name()
	{
		Name n;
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
	const Told &t = d.told;
	w.put(t.request);
	w.put(t.requester);
	w.put((uint8_t)t.done);
	w.put(t.collected);
	w.put(t.completed);
	w.put_attempt(t.attempt);
	w.put(t.watermark);
	const Record &r = d.rec;
	w.put(r.request);
	w.put((uint8_t)(r.role | r.loaded << 1 | r.spare << 2 | r.prompt << 3));
	w.put(r.coordinator);
	w.put(r.coordinator_age);
	w.put(r.shard);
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
	w.put(d.wish);
	w.put((uint8_t)d.guests.size());
	for (const Guest &g : d.guests) {
		w.put(g.node);
		w.put(g.shard);
	}
	w.put((uint8_t)d.asking);
	w.put((uint8_t)d.asks.size());
	for (const Ask &a : d.asks) {
		w.put_name(a.name);
		w.put(a.off);
		w.put(a.len);
	}
	w.put((uint8_t)d.piece.has_value());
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

size_t header_size(const Datagram &d)
{
	Writer w;
	put_head(w, d);
	return w.out.size() + (d.piece ? 0 : 28);	// room for a piece's header when it has none yet: its name, offset, total and size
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
	Told &t = d.told;
	t.request = r.get<uint32_t>();
	t.requester = r.get<int32_t>();
	t.done = r.get<uint8_t>() != 0;
	t.collected = r.get<int32_t>();
	t.completed = r.get<int32_t>();
	t.attempt = r.attempt();
	t.watermark = r.get<int32_t>();
	Record &c = d.rec;
	c.request = r.get<uint32_t>();
	const uint8_t flags = r.get<uint8_t>();
	c.role = flags & 1;
	c.loaded = flags & 2;
	c.spare = flags & 4;
	c.prompt = flags & 8;
	c.coordinator = r.get<int32_t>();
	c.coordinator_age = r.get<uint64_t>();
	c.shard = r.get<int32_t>();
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
	d.wish = r.get<int32_t>();
	for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
		Guest g;
		g.node = r.get<int32_t>();
		g.shard = r.get<int32_t>();
		d.guests.push_back(g);
	}
	d.asking = r.get<uint8_t>() != 0;
	for (int n = r.get<uint8_t>(); n > 0 && r.ok; n--) {
		Ask a;
		a.name = r.name();
		a.off = r.get<uint32_t>();
		a.len = r.get<uint32_t>();
		d.asks.push_back(a);
	}
	if (r.get<uint8_t>()) {
		Piece p;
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

namespace {

void put_int(std::vector<char> &b, int32_t v)
{
	const size_t n = b.size();
	b.resize(n + 4);
	memcpy(b.data() + n, &v, 4);
}

int32_t int_at(const std::vector<char> &b, size_t at)
{
	int32_t v = 0;
	if (at + 4 <= b.size())
		memcpy(&v, b.data() + at, 4);
	return v;
}

}	// namespace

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
	const uint32_t k = std::min(piece_bytes, total - std::min(off, total));
	return Piece{ n, off, total, std::vector<char>(bytes.begin() + std::min(off, total), bytes.begin() + std::min(off, total) + k) };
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
	for (int32_t v : { (int32_t)r.id, r.requester, r.n_gen, r.chunk_len, (int32_t)r.prompt.size() })
		put_int(b, v);
	for (int32_t t : r.prompt)
		put_int(b, t);
	return b;
}

bool decode_request(const std::vector<char> &b, Request &r)
{
	if (b.size() < 20)
		return false;
	r.id = (uint32_t)int_at(b, 0);
	r.requester = int_at(b, 4);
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
