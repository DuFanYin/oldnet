#include "protocol/msg.h"

#include <algorithm>


namespace protocol {

constexpr size_t name_bytes = 12;	// a name's, as put_names writes it

static void put_names(WireWriter &w, const std::vector<ValueName> &names)
{
	w.put<int32_t>((int32_t)names.size());
	for (const ValueName &n : names) {
		w.put<uint8_t>(n.kind);
		w.put<uint8_t>(n.allreduce);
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
		n = ValueName{};
		n.kind = r.get<uint8_t>();
		n.allreduce = r.get<uint8_t>();
		n.slice = r.get<uint8_t>();
		r.get<uint8_t>();
		n.at = r.get<int32_t>();
		n.step = r.get<int32_t>();
	}
	return r.ok;
}

// a RequestStatus's flags in one word: 1 it can progress, 2 it holds its next step's input, 4 it is catching up, 8 the request is over there
static uint32_t said_bits(const RequestStatus &s)
{
	return (s.can_progress ? 1u : 0u) | (s.has_input ? 2u : 0u) | (s.catching ? 4u : 0u) | (s.over ? 8u : 0u);
}

static void said_from_bits(RequestStatus &s, uint32_t b)
{
	s.can_progress = b & 1;
	s.has_input = b & 2;
	s.catching = b & 4;
	s.over = b & 8;
}

static std::vector<char> pack_record(const NodeRecord &rec, const std::vector<ValueName> &names)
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
		w.put<uint32_t>(s.request_id);
		w.put<int32_t>(s.shard);
		w.put<int32_t>(s.step);
		w.put<uint8_t>(s.written);
	}
	w.put<int32_t>((int32_t)rec.requests.size());
	for (const RequestStatus &s : rec.requests) {
		w.put<uint32_t>(s.request_id);
		w.put<uint64_t>(s.attempt);
		w.put<int32_t>(s.done);
		w.put<uint32_t>(said_bits(s));
		w.put<int32_t>(s.tokens);
		w.put<int32_t>((int32_t)s.retained_stages.size());
		for (int32_t g : s.retained_stages)
			w.put<int32_t>(g);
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

static bool unpack_record(const std::vector<char> &d, NodeRecord &rec, std::vector<ValueName> &names)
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
		s.request_id = r.get<uint32_t>();
		s.shard = r.get<int32_t>();
		s.step = r.get<int32_t>();
		s.written = r.get<uint8_t>() != 0;
	}
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 28 > r.left)
		return false;
	rec.requests.resize(k);
	for (RequestStatus &s : rec.requests) {
		s.request_id = r.get<uint32_t>();
		s.attempt = r.get<uint64_t>();
		s.done = r.get<int32_t>();
		said_from_bits(s, r.get<uint32_t>());
		s.tokens = r.get<int32_t>();
		const int32_t g = r.get<int32_t>();
		if (!r.ok || g < 0 || (size_t)g * 4 > r.left)
			return false;
		s.retained_stages.resize(g);
		for (int32_t &x : s.retained_stages)
			x = r.get<int32_t>();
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

static std::vector<char> pack_poll(const PollData &p)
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
	w.put<int32_t>((int32_t)p.locations.size());
	for (int n : p.locations)
		w.put<int32_t>(n);
	return std::move(w.d);
}

static bool unpack_poll(const std::vector<char> &d, PollData &p)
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
	if (!r.ok || k < 0 || (size_t)k * 4 > r.left)
		return false;
	p.locations.resize(k);
	for (int &n : p.locations)
		n = r.get<int32_t>();
	return r.ok;
}

// a PullMode::these item's bitmap as packed: from its first piece, as far as the value goes
static int bitmap_bytes(const PullItem &x)
{
	const int first = std::min<int>(x.first, x.count);
	return std::min<int>((int)x.pieces.size(), (x.count - first + 7) / 8);
}

// an item's bytes as packed (pack_wants)
static size_t item_bytes(const PullItem &x)
{
	return 12 + (x.how == PullMode::these ? 6 + (size_t)bitmap_bytes(x) : 0);
}

static std::vector<char> pack_wants(const std::vector<PullItem> &wants)
{
	WireWriter w;
	w.put<int32_t>((int32_t)wants.size());
	for (const PullItem &x : wants) {
		w.put<uint8_t>(x.name.kind);
		w.put<uint8_t>(x.name.allreduce);
		w.put<uint8_t>((uint8_t)x.how);
		w.put<uint8_t>(x.name.slice);
		w.put<int32_t>(x.name.at);
		w.put<int32_t>(x.name.step);
		if (x.how == PullMode::these) {
			const int bytes = bitmap_bytes(x);
			w.put<uint16_t>(x.count);
			w.put<uint16_t>((uint16_t)std::min<int>(x.first, x.count));
			w.put<uint16_t>((uint16_t)bytes);
			for (int i = 0; i < bytes; i++)
				w.put<uint8_t>(x.pieces[i]);
		}
	}
	return std::move(w.d);
}

static bool unpack_wants(const std::vector<char> &d, std::vector<PullItem> &wants)
{
	WireReader r(d);
	const int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 12 > r.left)
		return false;
	wants.resize(k);
	for (PullItem &x : wants) {
		x = PullItem{};
		x.name.kind = r.get<uint8_t>();
		x.name.allreduce = r.get<uint8_t>();
		x.how = PullMode(r.get<uint8_t>());
		x.name.slice = r.get<uint8_t>();
		x.name.at = r.get<int32_t>();
		x.name.step = r.get<int32_t>();
		if (x.how > PullMode::say)
			return false;
		if (x.how == PullMode::these) {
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

static std::vector<char> pack_farthest(const std::vector<NodeProgress> &keep)
{
	WireWriter w;
	w.put<int32_t>((int32_t)keep.size());
	for (const NodeProgress &k : keep) {
		w.put<uint32_t>(k.request_id);
		w.put<int32_t>(k.node);
		w.put<uint64_t>(k.attempt);
		w.put<int32_t>(k.done);
	}
	return std::move(w.d);
}

static bool unpack_farthest(const std::vector<char> &d, std::vector<NodeProgress> &keep)
{
	WireReader r(d);
	const int32_t n = r.get<int32_t>();
	if (!r.ok || n < 0 || (size_t)n * 20 > r.left)
		return false;
	keep.resize(n);
	for (NodeProgress &k : keep) {
		k.request_id = r.get<uint32_t>();
		k.node = r.get<int32_t>();
		k.attempt = r.get<uint64_t>();
		k.done = r.get<int32_t>();
	}
	return r.ok;
}

std::vector<char> pack_snapshot(const Snapshot &s)
{
	WireWriter w;
	w.d.reserve(12 + s.blob.size());	// the blob is most of it: once
	w.put<int32_t>(s.M);
	w.put<int32_t>(s.last);
	w.put<int32_t>(s.n_past);
	w.d.insert(w.d.end(), s.blob.begin(), s.blob.end());
	return std::move(w.d);
}

bool unpack_snapshot(const std::vector<char> &d, Snapshot &s)
{
	WireReader r(d);
	s.M = r.get<int32_t>();
	s.last = r.get<int32_t>();
	s.n_past = r.get<int32_t>();
	if (!r.ok)
		return false;
	s.blob.assign(r.p, r.p + r.left);
	return true;
}

// whether d is a whole snapshot as far as this side can tell: its head is there (the KV cache's bytes are the compute
// side's)
bool snapshot_whole(const std::vector<char> &d)
{
	return d.size() >= 12;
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
	WireWriter w;
	w.put<int32_t>(M);
	w.put<int32_t>(last);
	for (int32_t tok : tokens)
		w.put<int32_t>(tok);
	w.d.insert(w.d.end(), bytes.begin(), bytes.end());
	return std::move(w.d);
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

static std::vector<char> pack_records_of(const std::vector<RecordOf> &rs)
{
	WireWriter w;
	w.put<int32_t>((int32_t)rs.size());
	for (const RecordOf &r : rs) {
		w.put<int32_t>(r.node);
		w.put<int32_t>(r.shard);
		w.put<uint32_t>(r.ready);
		w.put<uint64_t>(r.version);
	}
	return std::move(w.d);
}

static std::vector<RecordOf> unpack_records_of(const std::vector<char> &d)
{
	WireReader r(d);
	const int32_t k = r.get<int32_t>();
	std::vector<RecordOf> rs;
	for (int i = 0; i < k && r.left >= 20; i++) {
		RecordOf x;
		x.node = r.get<int32_t>();
		x.shard = r.get<int32_t>();
		x.ready = r.get<uint32_t>() != 0;
		x.version = r.get<uint64_t>();
		rs.push_back(x);
	}
	return rs;
}

static std::vector<char> pack_digest(const std::vector<uint64_t> &digests)
{
	WireWriter w;
	for (uint64_t g : digests)
		w.put<uint64_t>(g);
	return std::move(w.d);
}

static bool unpack_digest(const std::vector<char> &d, int groups, std::vector<uint64_t> &digests)
{
	WireReader r(d);
	digests.clear();
	for (int g = 0; g < groups; g++) {
		digests.push_back(r.get<uint64_t>());
		if (!r.ok)
			return false;
	}
	return true;
}

static std::vector<char> pack_versions(const std::vector<GroupVersions> &gs)
{
	WireWriter w;
	w.put<int32_t>((int32_t)gs.size());
	for (const GroupVersions &g : gs) {
		w.put<int32_t>(g.group);
		for (uint64_t v : g.versions)
			w.put<uint64_t>(v);
	}
	return std::move(w.d);
}

static bool unpack_versions(const std::vector<char> &d, int N, std::vector<GroupVersions> &gs)
{
	WireReader r(d);
	gs.clear();
	const int groups = (N + digest_group - 1) / digest_group;
	const int32_t n = r.get<int32_t>();
	for (int i = 0; i < n && r.ok; i++) {
		GroupVersions g;
		g.group = r.get<int32_t>();
		if (!r.ok || g.group < 0 || g.group >= groups)
			return false;
		for (int x = g.group * digest_group; x < std::min(N, (g.group + 1) * digest_group); x++) {
			g.versions.push_back(r.get<uint64_t>());
			if (!r.ok)
				return false;
		}
		gs.push_back(std::move(g));
	}
	return true;
}

// ---- one type a kind of message

// A duration in a header field: 1 + whole milliseconds, 0 when not said (-1). How the milliseconds are rounded is the
// sender's.
static int32_t ms_field(int64_t ms)
{
	return ms < 0 ? 0 : (int32_t)std::min<int64_t>(ms, INT32_MAX - 1) + 1;
}
static int32_t ms_said(int32_t field)
{
	return field > 0 ? field - 1 : -1;
}

// a value's name: flags = kind (0xf) | all-reduce << 4 (0xff0); to = at, the name's slice in its top byte (at < 2^24);
// step. heard_flag as it is; the rest of flags the kind's
static void put_name(MsgHeader &h, const ValueName &n)
{
	h.flags = (uint16_t)((h.flags & heard_flag) | n.kind | n.allreduce << 4);
	h.to = n.at < 0 ? n.at : (int32_t)((uint32_t)(n.at & 0xffffff) | (uint32_t)n.slice << 24);
	h.step = (uint32_t)n.step;
}

ValueName name_of(const MsgHeader &h)
{
	return ValueName{ (uint8_t)(h.flags & 0xf), (uint8_t)((h.flags >> 4) & 0xff), h.to < 0 ? h.to : h.to & 0xffffff, (int32_t)h.step,
			  (uint8_t)(h.to < 0 ? 0 : (uint32_t)h.to >> 24) };
}

void encode(MsgHeader &h, const ValueHeader &v)
{
	put_name(h, v.name);
	h.flags |= (uint16_t)((v.step.final ? final_flag : 0) | (v.step.again ? again_flag : 0) | (v.in_turn_ms >= 0 ? in_turn_flag : 0));
	h.pos = v.step.pos;
	h.T = v.step.T;
	h.aux = v.in_turn_ms >= 0 ? ms_field(v.in_turn_ms) : v.allreduces_done;
	h.aux2 = v.name.kind == v_token ? (uint32_t)v.made_in_attempt : (uint32_t)(v.last_stage_step + 1);
}

ValueHeader value_header(const MsgHeader &h)
{
	ValueHeader v;
	v.name = name_of(h);
	v.step = ValueStep{ h.pos, h.T, (h.flags & final_flag) != 0, (h.flags & again_flag) != 0 };
	if (h.flags & in_turn_flag)
		v.in_turn_ms = ms_said(h.aux);
	else
		v.allreduces_done = h.aux;
	if (v.name.kind == v_token)
		v.made_in_attempt = h.aux2 != 0;
	else
		v.last_stage_step = (int32_t)h.aux2 - 1;
	return v;
}

void encode(MsgHeader &h, const BulkHeader &b)
{
	put_name(h, b.name);
	h.aux = ms_field(b.in_flight_ms);
}

BulkHeader bulk_header(const MsgHeader &h)
{
	return BulkHeader{ name_of(h), ms_said(h.aux) };
}

void encode(Msg &m, const PullMsg &p)
{
	m.h.aux = ms_field(p.waited_ms);
	m.data = pack_wants(p.items);
}

bool decode(const Msg &m, PullMsg &p)
{
	p.waited_ms = ms_said(m.h.aux);
	return unpack_wants(m.data, p.items);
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

void encode(Msg &m, const RecordMsg &r)
{
	m.h.flags = (uint16_t)((m.h.flags & heard_flag) | r.why);
	m.h.step = r.echo;
	m.h.to = r.refused;
	m.h.aux = ms_field(r.in_flight_ms);
	m.data = pack_record(r.record, r.names);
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
	const size_t base = encoded(r).data.size(), each = max > base + name_bytes ? (max - base) / name_bytes : 1;
	std::vector<Msg> out;
	for (size_t i = 0; i < names.size(); i += each) {
		r.names.assign(names.begin() + (long)i, names.begin() + (long)std::min(names.size(), i + each));
		out.push_back(encoded(r));
	}
	return out;
}

bool decode(const Msg &m, RecordMsg &r)
{
	r.why = (uint16_t)(m.h.flags & ~heard_flag);
	r.echo = m.h.step;
	r.refused = m.h.to;
	r.in_flight_ms = ms_said(m.h.aux);
	return unpack_record(m.data, r.record, r.names);
}

void encode(Msg &m, const RecordsOfMsg &r)
{
	m.h.flags = (uint16_t)((m.h.flags & heard_flag) | rec_of);
	m.h.attempt = r.counter_here >= 0 ? (uint64_t)r.counter_here + 1 : 0;
	m.h.step = r.answers_ready ? 1 : 0;
	m.data = pack_records_of(r.records);
}

bool decode(const Msg &m, RecordsOfMsg &r)
{
	r.counter_here = m.h.attempt ? (int64_t)std::min<uint64_t>(m.h.attempt - 1, INT64_MAX) : -1;
	r.answers_ready = m.h.step == 1;
	r.records = unpack_records_of(m.data);
	return true;
}

void encode(Msg &m, const VersionsMsg &v)
{
	m.h.flags = (uint16_t)((m.h.flags & heard_flag) | (v.answer ? rec_versions2 : rec_versions));
	m.data = pack_versions(v.groups);
}

bool decode(const Msg &m, int N, VersionsMsg &v)
{
	v.answer = (m.h.flags & ~heard_flag) == rec_versions2;
	return unpack_versions(m.data, N, v.groups);
}

void encode(Msg &m, const DigestMsg &d)
{
	m.h.flags = (uint16_t)((m.h.flags & heard_flag) | rec_digest);
	m.data = pack_digest(d.digests);
}

void encode(Msg &m, const RecordAskMsg &)
{
	m.h.flags = (uint16_t)((m.h.flags & heard_flag) | rec_ask);
	m.data.clear();
}

bool decode(const Msg &m, int groups, DigestMsg &d)
{
	return unpack_digest(m.data, groups, d.digests);
}

void encode(Msg &m, const PollMsg &p)
{
	m.h.step = p.number;
	m.h.pos = p.completed_checkpoint;
	m.h.aux = p.lowest_progress;
	m.h.aux2 = (uint32_t)(p.last_stage_progress + 1);
	m.h.flags = (uint16_t)((m.h.flags & heard_flag) | (p.done ? poll_done : 0) | (p.forward ? poll_forward : 0) |
			       (p.forwarded ? poll_forwarded : 0));
	m.data = pack_poll(p.data);
}

bool decode(const Msg &m, PollMsg &p)
{
	p.number = m.h.step;
	p.completed_checkpoint = m.h.pos;
	p.lowest_progress = m.h.aux;
	p.last_stage_progress = (int32_t)m.h.aux2 - 1;
	p.done = (m.h.flags & poll_done) != 0;
	p.forward = (m.h.flags & poll_forward) != 0;
	p.forwarded = (m.h.flags & poll_forwarded) != 0;
	return unpack_poll(m.data, p.data);
}

void encode(Msg &m, const AssignMsg &a)
{
	m.h.to = a.shard;
	m.h.attempt = a.version;
	m.data = pack_farthest(a.farthest);
}

bool decode(const Msg &m, AssignMsg &a)
{
	a.shard = m.h.to;
	a.version = m.h.attempt;
	return unpack_farthest(m.data, a.farthest);
}

void encode(Msg &m, const NotGiven &s)
{
	put_name(m.h, s.name);
	m.h.part = 0;
	m.h.aux = s.why;
	m.h.aux2 = s.wait_ms;
	m.data.clear();
}

bool decode(const Msg &m, NotGiven &s)
{
	if (!m.data.empty() || m.h.part)
		return false;
	s = NotGiven{ name_of(m.h), m.h.aux, m.h.aux2 };
	return true;
}

void encode(Msg &m, const RowsAsk &a)
{
	put_name(m.h, a.what.name);
	WireWriter w;
	w.put<int32_t>(a.T);
	w.put<int32_t>((int32_t)a.tokens.size());
	for (int32_t t : a.tokens)
		w.put<int32_t>(t);
	const std::vector<char> what = pack_wants({ a.what });
	w.d.insert(w.d.end(), what.begin(), what.end());
	m.data = std::move(w.d);
}

bool decode(const Msg &m, RowsAsk &a)
{
	WireReader r(m.data);
	a.T = r.get<int32_t>();
	const int32_t n = r.get<int32_t>();
	if (!r.ok || a.T < 1 || n < a.T || (size_t)n * sizeof(int32_t) > r.left)
		return false;
	a.tokens.resize((size_t)n);
	for (int32_t &t : a.tokens)
		t = r.get<int32_t>();
	std::vector<PullItem> what;
	if (!r.ok || !unpack_wants(std::vector<char>(m.data.end() - (long)r.left, m.data.end()), what) || what.size() != 1 ||
	    what[0].name.kind != v_rows)
		return false;
	a.what = std::move(what[0]);
	return true;
}

void encode(Msg &m, const KvCacheAskMsg &r)
{
	m.h.step = (uint32_t)r.done;
}

KvCacheAskMsg kv_cache_ask(const Msg &m)
{
	return KvCacheAskMsg{ (int32_t)m.h.step };
}

void encode(MsgHeader &h, const RelayHeader &r)
{
	h.pos = r.to;
	h.aux = r.carried.port;
	h.aux2 = r.carried.ipv4;
}

RelayHeader relay_header(const MsgHeader &h)
{
	return RelayHeader{ h.pos, NetworkAddress{ h.aux, h.aux2 } };
}

}	// namespace protocol
