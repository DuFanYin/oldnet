#include "protocol/msg.h"

#include <algorithm>

using namespace base;

namespace protocol {

static void put_names(WireWriter &w, const std::vector<ValueName> &names)
{
	w.put<int32_t>((int32_t)names.size());
	for (const ValueName &n : names) {
		w.put<uint8_t>(n.kind);
		w.put<uint8_t>(allreduce_or_copy(n));
		w.put<uint8_t>(n.slice);
		w.put<uint8_t>(0);
		w.put<int32_t>(n.at);
		w.put<int32_t>(n.step);
	}
}

static bool get_names(WireReader &r, std::vector<ValueName> &names)
{
	const int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 12 > r.left)
		return false;
	names.resize(k);
	for (ValueName &n : names) {
		n = ValueName{};	// its all-reduce or its copy, the other 0
		n.kind = r.get<uint8_t>();
		set_allreduce_or_copy(n, r.get<uint8_t>());
		n.slice = r.get<uint8_t>();
		r.get<uint8_t>();
		n.at = r.get<int32_t>();
		n.step = r.get<int32_t>();
	}
	return r.ok;
}

// a RequestStatus's flags in one word: 1 its state usable, 2 it holds its next step's input, 4 it pulls a checkpoint, 8
// it is catching up, 16 the request is over there; from bit 8 up its top + 1 (a step of up to 2^24 - 2: the record is no
// greater for it)
static uint32_t said_bits(const RequestStatus &s)
{
	const uint32_t top = (uint32_t)std::clamp<int64_t>((int64_t)s.top + 1, 0, 0xffffff);
	return (s.usable ? 1u : 0u) | (s.has_input ? 2u : 0u) | (s.getting ? 4u : 0u) | (s.catching ? 8u : 0u) |
	       (s.over ? 16u : 0u) | top << 8;
}

static void said_from_bits(RequestStatus &s, uint32_t b)
{
	s.usable = b & 1;
	s.has_input = b & 2;
	s.getting = b & 4;
	s.catching = b & 8;
	s.over = b & 16;
	s.top = (int32_t)(b >> 8) - 1;
}

std::vector<char> pack_record(const NodeRecord &rec, const std::vector<ValueName> &names)
{
	WireWriter w;
	w.put<int32_t>(rec.shard);
	w.put<uint32_t>(rec.ready);
	w.put<uint64_t>(rec.version);
	w.put<uint32_t>(rec.counter);
	w.put<int32_t>((int32_t)rec.stores.size());
	for (int32_t s : rec.stores)
		w.put<int32_t>(s);
	w.put<int32_t>((int32_t)rec.checkpoints.size());
	for (const CheckpointEntry &s : rec.checkpoints) {
		w.put<uint32_t>(s.req_id);
		w.put<int32_t>(s.shard);
		w.put<int32_t>(s.step);
		w.put<uint8_t>(s.written);
	}
	w.put<int32_t>((int32_t)rec.requests.size());
	for (const RequestStatus &s : rec.requests) {
		w.put<uint32_t>(s.req_id);
		w.put<uint64_t>(s.attempt);
		w.put<int32_t>(s.done);
		w.put<uint32_t>(said_bits(s));
		w.put<int32_t>(s.tokens);
	}
	w.put<int32_t>((int32_t)rec.heard.size());
	for (const NeighbourReport &h : rec.heard) {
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

bool unpack_record(const std::vector<char> &d, NodeRecord &rec, std::vector<ValueName> &names)
{
	WireReader r(d);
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
	for (CheckpointEntry &s : rec.checkpoints) {
		s.req_id = r.get<uint32_t>();
		s.shard = r.get<int32_t>();
		s.step = r.get<int32_t>();
		s.written = r.get<uint8_t>() != 0;
	}
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 24 > r.left)
		return false;
	rec.requests.resize(k);
	for (RequestStatus &s : rec.requests) {
		s.req_id = r.get<uint32_t>();
		s.attempt = r.get<uint64_t>();
		s.done = r.get<int32_t>();
		said_from_bits(s, r.get<uint32_t>());
		s.tokens = r.get<int32_t>();
	}
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 48 > r.left)
		return false;
	rec.heard.resize(k);
	for (NeighbourReport &h : rec.heard) {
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
	WireWriter w;
	w.put<int32_t>(p.place);
	w.put<int32_t>(p.tokens_from);
	w.put<int32_t>((int32_t)p.tokens.size());
	for (int32_t t : p.tokens)
		w.put<int32_t>(t);
	w.put<int32_t>((int32_t)p.about.size());
	for (int n : p.about)
		w.put<int32_t>(n);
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
	WireReader r(d);
	p.place = r.get<int32_t>();
	p.tokens_from = r.get<int32_t>();
	int32_t k = r.get<int32_t>();
	if (!r.ok || p.tokens_from < 0 || k < 0 || (size_t)k * 4 > r.left)
		return false;
	p.tokens.resize(k);
	for (int32_t &t : p.tokens)
		t = r.get<int32_t>();
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 4 > r.left)
		return false;
	p.about.resize(k);
	for (int &n : p.about)
		n = r.get<int32_t>();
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

std::vector<char> pack_names(const std::vector<ValueName> &names)
{
	WireWriter w;
	put_names(w, names);
	return std::move(w.d);
}

bool unpack_names(const std::vector<char> &d, std::vector<ValueName> &names)
{
	WireReader r(d);
	return get_names(r, names);
}

std::vector<char> pack_wants(const std::vector<PullItem> &wants)
{
	WireWriter w;
	w.put<int32_t>((int32_t)wants.size());
	for (const PullItem &x : wants) {
		w.put<uint8_t>(x.name.kind);
		w.put<uint8_t>(allreduce_or_copy(x.name));
		w.put<uint8_t>((uint8_t)x.how);
		w.put<uint8_t>(x.name.slice);
		w.put<int32_t>(x.name.at);
		w.put<int32_t>(x.name.step);
		if (x.how == WANT_THESE) {
			const int first = std::min<int>(x.first, x.count), bytes = std::min<int>((int)x.pieces.size(), (x.count - first + 7) / 8);
			w.put<uint16_t>(x.count);
			w.put<uint16_t>((uint16_t)first);
			w.put<uint16_t>((uint16_t)bytes);
			for (int i = 0; i < bytes; i++)
				w.put<uint8_t>(x.pieces[i]);
		}
	}
	return std::move(w.d);
}

bool unpack_wants(const std::vector<char> &d, std::vector<PullItem> &wants)
{
	WireReader r(d);
	const int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 12 > r.left)
		return false;
	wants.resize(k);
	for (PullItem &x : wants) {
		x = PullItem{};
		x.name.kind = r.get<uint8_t>();
		set_allreduce_or_copy(x.name, r.get<uint8_t>());
		x.how = r.get<uint8_t>();
		x.name.slice = r.get<uint8_t>();
		x.name.at = r.get<int32_t>();
		x.name.step = r.get<int32_t>();
		if (x.how > WANT_SAY)
			return false;
		if (x.how == WANT_THESE) {
			x.count = r.get<uint16_t>();
			x.first = r.get<uint16_t>();
			const uint16_t bytes = r.get<uint16_t>();
			if (!r.ok || x.first > x.count || bytes > (x.count - x.first + 7) / 8 || bytes > r.left)
				return false;
			x.pieces.resize(bytes);
			for (uint8_t &b : x.pieces)
				b = r.get<uint8_t>();
		}
	}
	return r.ok;
}

std::vector<char> pack_request(const Request &q)
{
	WireWriter w;
	w.put<uint64_t>(q.key);
	w.put<int32_t>(q.requester);
	w.put<int32_t>(q.n_gen);
	w.put<int32_t>(q.chunk_len);
	w.put<int32_t>((int32_t)q.prompt.size());
	w.put<int32_t>((int32_t)q.tokens.size());
	for (int32_t t : q.prompt)
		w.put<int32_t>(t);
	for (int32_t t : q.tokens)
		w.put<int32_t>(t);
	return std::move(w.d);
}

bool unpack_request(const std::vector<char> &d, Request &q)
{
	WireReader r(d);
	q.key = r.get<uint64_t>();
	q.requester = r.get<int32_t>();
	q.n_gen = r.get<int32_t>();
	q.chunk_len = r.get<int32_t>();
	const int32_t m = r.get<int32_t>(), h = r.get<int32_t>();
	if (!r.ok || m < 0 || h < 0 || ((size_t)m + (size_t)h) * 4 > r.left)
		return false;
	q.prompt.resize(m);
	q.tokens.resize(h);
	for (int32_t &t : q.prompt)
		t = r.get<int32_t>();
	for (int32_t &t : q.tokens)
		t = r.get<int32_t>();
	return r.ok;
}

bool ShardStayers::stays(int n) const
{
	return n == lowest || std::any_of(keep.begin(), keep.end(), [n](const StayingNode &k) { return k.node == n; });
}

ShardStayers stayers_of(const std::vector<StayingNode> &goods, const std::vector<int> &ready, const std::vector<int> &loading)
{
	ShardStayers out;
	for (const StayingNode &g : goods) {
		auto k = std::find_if(out.keep.begin(), out.keep.end(), [&](const StayingNode &x) { return x.req_id == g.req_id; });
		if (k == out.keep.end())
			out.keep.push_back(g);
		else if (farther(g, *k))
			*k = g;
	}
	if (out.keep.empty())
		for (const std::vector<int> *list : { &ready, &loading })
			if (out.lowest < 0 && !list->empty())
				out.lowest = *std::min_element(list->begin(), list->end());
	return out;
}

std::vector<char> pack_keep(const std::vector<StayingNode> &keep)
{
	WireWriter w;
	w.put<int32_t>((int32_t)keep.size());
	for (const StayingNode &k : keep) {
		w.put<uint32_t>(k.req_id);
		w.put<int32_t>(k.node);
		w.put<uint64_t>(k.attempt);
		w.put<int32_t>(k.done);
	}
	return std::move(w.d);
}

bool unpack_keep(const std::vector<char> &d, std::vector<StayingNode> &keep)
{
	WireReader r(d);
	const int32_t n = r.get<int32_t>();
	if (!r.ok || n < 0 || (size_t)n * 20 > r.left)
		return false;
	keep.resize(n);
	for (StayingNode &k : keep) {
		k.req_id = r.get<uint32_t>();
		k.node = r.get<int32_t>();
		k.attempt = r.get<uint64_t>();
		k.done = r.get<int32_t>();
	}
	return r.ok;
}

std::vector<char> pack_snapshot(const Snapshot &s)
{
	WireWriter w;
	size_t vb = 0;
	for (const SnapshotValue &v : s.vals)
		vb += 28 + v.data.size();
	w.d.reserve(20 + 8 * s.tokens.size() + vb + s.blob.size());	// the blob is most of it: once
	w.put<int32_t>(s.M);
	w.put<int32_t>(s.last);
	w.put<int32_t>(s.n_past);
	w.put<int32_t>((int32_t)s.tokens.size());
	for (const auto &[st, tok] : s.tokens) {
		w.put<int32_t>(st);
		w.put<int32_t>(tok);
	}
	w.put<int32_t>((int32_t)s.vals.size());
	for (const SnapshotValue &v : s.vals) {
		w.put<uint8_t>(v.n.kind);
		w.put<uint8_t>(v.n.allreduce);
		w.put<uint8_t>(v.n.slice);
		w.put<uint8_t>((uint8_t)((v.final ? 1 : 0) | (v.again ? 2 : 0)));
		w.put<int32_t>(v.n.at);
		w.put<int32_t>(v.n.step);
		w.put<int32_t>(v.pos);
		w.put<int32_t>(v.T);
		w.put<uint32_t>((uint32_t)v.data.size());
		w.d.insert(w.d.end(), v.data.begin(), v.data.end());
	}
	w.d.insert(w.d.end(), s.blob.begin(), s.blob.end());
	return std::move(w.d);
}

// the head of a snapshot: its tokens and values (into s when given), r left at the blob; false: not whole
static bool snapshot_head(WireReader &r, Snapshot *s)
{
	const int32_t M = r.get<int32_t>(), last = r.get<int32_t>(), n_past = r.get<int32_t>();
	const int32_t n = r.get<int32_t>();
	if (!r.ok || n < 0 || (size_t)n * 8 > r.left)
		return false;
	if (s) {
		s->M = M;
		s->last = last;
		s->n_past = n_past;
		s->tokens.resize(n);
	}
	for (int32_t i = 0; i < n; i++) {
		const int32_t st = r.get<int32_t>(), tok = r.get<int32_t>();
		if (s)
			s->tokens[i] = { st, tok };
	}
	const int32_t v = r.get<int32_t>();
	if (!r.ok || v < 0 || (size_t)v * 28 > r.left)
		return false;
	if (s)
		s->vals.resize(v);
	for (int32_t i = 0; i < v; i++) {
		SnapshotValue x;
		x.n.kind = r.get<uint8_t>();
		x.n.allreduce = r.get<uint8_t>();
		x.n.slice = r.get<uint8_t>();
		const uint8_t f = r.get<uint8_t>();
		x.final = f & 1;
		x.again = f & 2;
		x.n.at = r.get<int32_t>();
		x.n.step = r.get<int32_t>();
		x.pos = r.get<int32_t>();
		x.T = r.get<int32_t>();
		const uint32_t b = r.get<uint32_t>();
		if (!r.ok || b > r.left)
			return false;
		if (s) {
			x.data.assign(r.p, r.p + b);
			s->vals[i] = std::move(x);
		}
		r.p += b;
		r.left -= b;
	}
	return r.ok;
}

bool unpack_snapshot(const std::vector<char> &d, Snapshot &s)
{
	WireReader r(d);
	if (!snapshot_head(r, &s))
		return false;
	s.blob.assign(r.p, r.p + r.left);
	return true;
}

// whether d is a whole snapshot as far as this side can tell: its head (tokens, values) is there (the state's
// bytes are the compute side's); unlike unpack_snapshot, nothing is copied
bool snapshot_whole(const std::vector<char> &d)
{
	WireReader r(d);
	return snapshot_head(r, nullptr);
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

}	// namespace protocol
