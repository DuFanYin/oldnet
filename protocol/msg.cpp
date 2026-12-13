#include "protocol/msg.h"

static void put_names(Writer &w, const std::vector<Name> &names)
{
	w.put<int32_t>((int32_t)names.size());
	for (const Name &n : names) {
		w.put<uint8_t>(n.kind);
		w.put<uint8_t>(n.allreduce);
		w.put<uint8_t>(n.slice);
		w.put<uint8_t>(0);
		w.put<int32_t>(n.at);
		w.put<int32_t>(n.step);
	}
}

static bool get_names(Reader &r, std::vector<Name> &names)
{
	const int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 12 > r.left)
		return false;
	names.resize(k);
	for (Name &n : names) {
		n.kind = r.get<uint8_t>();
		n.allreduce = r.get<uint8_t>();
		n.slice = r.get<uint8_t>();
		r.get<uint8_t>();
		n.at = r.get<int32_t>();
		n.step = r.get<int32_t>();
	}
	return r.ok;
}

// a Said's flags in one word: 1 its state usable, 2 it holds its next step's input, 4 it pulls a checkpoint
static uint32_t said_bits(const Said &s)
{
	return (s.usable ? 1u : 0u) | (s.has_input ? 2u : 0u) | (s.getting ? 4u : 0u) | (s.catching ? 8u : 0u);
}

static void said_from_bits(Said &s, uint32_t b)
{
	s.usable = b & 1;
	s.has_input = b & 2;
	s.getting = b & 4;
	s.catching = b & 8;
}

std::vector<char> pack_record(const Record &rec, const std::vector<Name> &names)
{
	Writer w;
	w.put<int32_t>(rec.shard);
	w.put<uint32_t>(rec.ready);
	w.put<uint64_t>(rec.version);
	w.put<uint32_t>(rec.counter);
	w.put<int32_t>((int32_t)rec.stores.size());
	for (int32_t s : rec.stores)
		w.put<int32_t>(s);
	w.put<int32_t>((int32_t)rec.checkpoints.size());
	for (const CheckpointSaid &s : rec.checkpoints) {
		w.put<uint32_t>(s.req_id);
		w.put<int32_t>(s.shard);
		w.put<int32_t>(s.step);
		w.put<uint8_t>(s.written);
	}
	w.put<int32_t>((int32_t)rec.requests.size());
	for (const Said &s : rec.requests) {
		w.put<uint32_t>(s.req_id);
		w.put<uint64_t>(s.attempt);
		w.put<int32_t>(s.done);
		w.put<uint32_t>(said_bits(s));
	}
	w.put<int32_t>((int32_t)rec.heard.size());
	for (const HeardOf &h : rec.heard) {
		w.put<int32_t>(h.node);
		w.put<int32_t>(h.ago_ms);
		w.put<int32_t>(h.shard);
		w.put<uint32_t>(h.ready);
		w.put<uint64_t>(h.version);
		w.put<uint32_t>(h.counter);
		w.put<uint32_t>(h.has_said);
		w.put<uint64_t>(h.said.attempt);
		w.put<int32_t>(h.said.done);
		w.put<uint32_t>(said_bits(h.said));
	}
	put_names(w, names);
	return std::move(w.d);
}

bool unpack_record(const std::vector<char> &d, Record &rec, std::vector<Name> &names)
{
	Reader r(d);
	rec.shard = r.get<int32_t>();
	rec.ready = r.get<uint32_t>() != 0;
	rec.version = r.get<uint64_t>();
	rec.counter = r.get<uint32_t>();
	int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 4 > r.left)
		return false;
	rec.stores.resize(k);
	for (int32_t &s : rec.stores)
		s = r.get<int32_t>();
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 13 > r.left)
		return false;
	rec.checkpoints.resize(k);
	for (CheckpointSaid &s : rec.checkpoints) {
		s.req_id = r.get<uint32_t>();
		s.shard = r.get<int32_t>();
		s.step = r.get<int32_t>();
		s.written = r.get<uint8_t>() != 0;
	}
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 20 > r.left)
		return false;
	rec.requests.resize(k);
	for (Said &s : rec.requests) {
		s.req_id = r.get<uint32_t>();
		s.attempt = r.get<uint64_t>();
		s.done = r.get<int32_t>();
		said_from_bits(s, r.get<uint32_t>());
	}
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 48 > r.left)
		return false;
	rec.heard.resize(k);
	for (HeardOf &h : rec.heard) {
		h.node = r.get<int32_t>();
		h.ago_ms = r.get<int32_t>();
		h.shard = r.get<int32_t>();
		h.ready = r.get<uint32_t>() != 0;
		h.version = r.get<uint64_t>();
		h.counter = r.get<uint32_t>();
		h.has_said = r.get<uint32_t>() != 0;
		h.said.attempt = r.get<uint64_t>();
		h.said.done = r.get<int32_t>();
		said_from_bits(h.said, r.get<uint32_t>());
	}
	return get_names(r, names);
}

std::vector<char> pack_poll(const PollData &p)
{
	Writer w;
	w.put<int32_t>((int32_t)p.about.size());
	for (int n : p.about)
		w.put<int32_t>(n);
	if (p.holders.empty())
		return std::move(w.d);
	w.put<int32_t>((int32_t)p.holders.size());
	for (const auto &[step, n] : p.holders) {
		w.put<int32_t>(step);
		w.put<int32_t>(n);
	}
	return std::move(w.d);
}

bool unpack_poll(const std::vector<char> &d, PollData &p)
{
	p = PollData{};
	if (d.empty())
		return true;
	Reader r(d);
	int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 4 > r.left)
		return false;
	p.about.resize(k);
	for (int &n : p.about)
		n = r.get<int32_t>();
	if (!r.ok || r.left == 0)
		return r.ok;
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 8 > r.left)
		return false;
	p.holders.resize(k);
	for (auto &[step, n] : p.holders) {
		step = r.get<int32_t>();
		n = r.get<int32_t>();
	}
	return r.ok;
}

std::vector<char> pack_names(const std::vector<Name> &names)
{
	Writer w;
	put_names(w, names);
	return std::move(w.d);
}

bool unpack_names(const std::vector<char> &d, std::vector<Name> &names)
{
	Reader r(d);
	return get_names(r, names);
}

std::vector<char> pack_wants(const std::vector<Want> &wants)
{
	Writer w;
	w.put<int32_t>((int32_t)wants.size());
	for (const Want &x : wants) {
		w.put<uint8_t>(x.name.kind);
		w.put<uint8_t>(x.name.allreduce);
		w.put<uint8_t>((uint8_t)x.how);
		w.put<uint8_t>(x.name.slice);
		w.put<int32_t>(x.name.at);
		w.put<int32_t>(x.name.step);
		if (x.how == WANT_THESE) {
			w.put<uint16_t>(x.count);
			for (int i = 0; i < (x.count + 7) / 8; i++)
				w.put<uint8_t>(i < (int)x.pieces.size() ? x.pieces[i] : 0);
		}
	}
	return std::move(w.d);
}

bool unpack_wants(const std::vector<char> &d, std::vector<Want> &wants)
{
	Reader r(d);
	const int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 12 > r.left)
		return false;
	wants.resize(k);
	for (Want &x : wants) {
		x.name.kind = r.get<uint8_t>();
		x.name.allreduce = r.get<uint8_t>();
		x.how = r.get<uint8_t>();
		x.name.slice = r.get<uint8_t>();
		x.name.at = r.get<int32_t>();
		x.name.step = r.get<int32_t>();
		if (x.how > WANT_SAY)
			return false;
		if (x.how == WANT_THESE) {
			x.count = r.get<uint16_t>();
			x.pieces.resize((x.count + 7) / 8);
			for (uint8_t &b : x.pieces)
				b = r.get<uint8_t>();
		}
	}
	return r.ok;
}

std::vector<char> pack_request(const Request &q)
{
	Writer w;
	w.put<uint64_t>(q.key);
	w.put<int32_t>(q.n_gen);
	w.put<int32_t>(q.chunk_len);
	w.put<int32_t>((int32_t)q.prompt.size());
	w.put<int32_t>((int32_t)q.have.size());
	for (int32_t t : q.prompt)
		w.put<int32_t>(t);
	for (int32_t t : q.have)
		w.put<int32_t>(t);
	return std::move(w.d);
}

bool unpack_request(const std::vector<char> &d, Request &q)
{
	Reader r(d);
	q.key = r.get<uint64_t>();
	q.n_gen = r.get<int32_t>();
	q.chunk_len = r.get<int32_t>();
	const int32_t m = r.get<int32_t>(), h = r.get<int32_t>();
	if (!r.ok || m < 0 || h < 0 || ((size_t)m + (size_t)h) * 4 > r.left)
		return false;
	q.prompt.resize(m);
	q.have.resize(h);
	for (int32_t &t : q.prompt)
		t = r.get<int32_t>();
	for (int32_t &t : q.have)
		t = r.get<int32_t>();
	return r.ok;
}

std::vector<char> pack_keep(const std::vector<Keep> &keep)
{
	Writer w;
	w.put<int32_t>((int32_t)keep.size());
	for (const Keep &k : keep) {
		w.put<uint32_t>(k.req_id);
		w.put<int32_t>(k.node);
		w.put<uint64_t>(k.attempt);
		w.put<int32_t>(k.done);
	}
	return std::move(w.d);
}

bool unpack_keep(const std::vector<char> &d, std::vector<Keep> &keep)
{
	Reader r(d);
	const int32_t n = r.get<int32_t>();
	if (!r.ok || n < 0 || (size_t)n * 20 > r.left)
		return false;
	keep.resize(n);
	for (Keep &k : keep) {
		k.req_id = r.get<uint32_t>();
		k.node = r.get<int32_t>();
		k.attempt = r.get<uint64_t>();
		k.done = r.get<int32_t>();
	}
	return r.ok;
}

std::vector<char> pack_snapshot(const Snapshot &s)
{
	Writer w;
	w.d.reserve(16 + 8 * s.tokens.size() + s.blob.size());	// the blob is most of it: once
	w.put<int32_t>(s.M);
	w.put<int32_t>(s.last);
	w.put<int32_t>(s.n_past);
	w.put<int32_t>((int32_t)s.tokens.size());
	for (const auto &[st, tok] : s.tokens) {
		w.put<int32_t>(st);
		w.put<int32_t>(tok);
	}
	w.d.insert(w.d.end(), s.blob.begin(), s.blob.end());
	return std::move(w.d);
}

bool unpack_snapshot(const std::vector<char> &d, Snapshot &s)
{
	Reader r(d);
	s.M = r.get<int32_t>();
	s.last = r.get<int32_t>();
	s.n_past = r.get<int32_t>();
	const int32_t n = r.get<int32_t>();
	if (!r.ok || n < 0 || (size_t)n * 8 > r.left)
		return false;
	s.tokens.resize(n);
	for (auto &[st, tok] : s.tokens) {
		st = r.get<int32_t>();
		tok = r.get<int32_t>();
	}
	s.blob.assign(r.p, r.p + r.left);
	return r.ok;
}

// whether d is a whole snapshot as far as this side can tell: its header and its tokens are there (the state's
// bytes are the compute side's); unlike unpack_snapshot, nothing is copied
bool snapshot_whole(const std::vector<char> &d)
{
	Reader r(d);
	r.get<int32_t>();
	r.get<int32_t>();
	r.get<int32_t>();
	const int32_t n = r.get<int32_t>();
	return r.ok && n >= 0 && (size_t)n * 8 <= r.left;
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
