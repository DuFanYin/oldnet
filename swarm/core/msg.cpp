#include "swarm/core/msg.h"

static void put_names(Writer &w, const std::vector<Name> &names)
{
	w.put<int32_t>((int32_t)names.size());
	for (const Name &n : names) {
		w.put<uint8_t>(n.kind);
		w.put<uint8_t>(n.sync);
		w.put<uint16_t>(0);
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
		n.sync = r.get<uint8_t>();
		r.get<uint16_t>();
		n.at = r.get<int32_t>();
		n.step = r.get<int32_t>();
	}
	return r.ok;
}

std::vector<char> pack_record(const Record &rec, const std::vector<Name> &names)
{
	Writer w;
	w.put<int32_t>(rec.seat);
	w.put<uint32_t>(rec.ready);
	w.put<uint32_t>(rec.ver);
	w.put<uint32_t>(rec.counter);
	w.put<int32_t>((int32_t)rec.stores.size());
	for (int32_t s : rec.stores)
		w.put<int32_t>(s);
	w.put<int32_t>((int32_t)rec.saves.size());
	for (const SaveSaid &s : rec.saves) {
		w.put<uint32_t>(s.conv);
		w.put<int32_t>(s.seat);
		w.put<int32_t>(s.step);
	}
	w.put<int32_t>((int32_t)rec.convs.size());
	for (const Said &s : rec.convs) {
		w.put<uint32_t>(s.conv);
		w.put<uint64_t>(s.round);
		w.put<int32_t>(s.done);
		w.put<uint32_t>(s.usable);
	}
	put_names(w, names);
	return std::move(w.d);
}

bool unpack_record(const std::vector<char> &d, Record &rec, std::vector<Name> &names)
{
	Reader r(d);
	rec.seat = r.get<int32_t>();
	rec.ready = r.get<uint32_t>() != 0;
	rec.ver = r.get<uint32_t>();
	rec.counter = r.get<uint32_t>();
	int32_t k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 4 > r.left)
		return false;
	rec.stores.resize(k);
	for (int32_t &s : rec.stores)
		s = r.get<int32_t>();
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 12 > r.left)
		return false;
	rec.saves.resize(k);
	for (SaveSaid &s : rec.saves) {
		s.conv = r.get<uint32_t>();
		s.seat = r.get<int32_t>();
		s.step = r.get<int32_t>();
	}
	k = r.get<int32_t>();
	if (!r.ok || k < 0 || (size_t)k * 20 > r.left)
		return false;
	rec.convs.resize(k);
	for (Said &s : rec.convs) {
		s.conv = r.get<uint32_t>();
		s.round = r.get<uint64_t>();
		s.done = r.get<int32_t>();
		s.usable = r.get<uint32_t>() != 0;
	}
	return get_names(r, names);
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

std::vector<char> pack_request(const Request &q)
{
	Writer w;
	w.put<uint64_t>(q.key);
	w.put<int32_t>(q.n_gen);
	w.put<int32_t>(q.seg_len);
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
	q.seg_len = r.get<int32_t>();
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
		w.put<uint32_t>(k.conv);
		w.put<int32_t>(k.node);
		w.put<uint64_t>(k.round);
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
		k.conv = r.get<uint32_t>();
		k.node = r.get<int32_t>();
		k.round = r.get<uint64_t>();
		k.done = r.get<int32_t>();
	}
	return r.ok;
}

std::vector<char> pack_save(const Save &s)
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

bool unpack_save(const std::vector<char> &d, Save &s)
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
