#include "protocol/pieces.h"

#include <algorithm>
#include <cstring>

std::vector<Msg> pieces_of(Msg &&m, size_t max)
{
	max = std::max<size_t>(max, 1);
	std::vector<Msg> out;
	if (m.data.size() <= max) {
		m.h.part = 0;
		out.push_back(std::move(m));
		return out;
	}
	const size_t n = (m.data.size() + max - 1) / max;
	if (n > 0xffff)
		return out;
	out.reserve(n);
	for (size_t i = 0; i < n; i++) {
		Msg p;
		p.h = m.h;
		p.h.part = (uint32_t)(n << 16 | i);
		const size_t a = i * max, b = std::min(m.data.size(), a + max);
		p.data.assign(m.data.begin() + a, m.data.begin() + b);
		out.push_back(std::move(p));
	}
	return out;
}

// the header but for what tells the pieces apart
static bool same(MsgHeader a, MsgHeader b)
{
	a.part = b.part = 0;
	a.bytes = b.bytes = 0;
	return memcmp(&a, &b, sizeof(a)) == 0;
}

void Pieces::drop(std::map<Key, Waiting>::iterator it)
{
	held -= it->second.bytes;
	waiting.erase(it);
}

std::optional<Msg> Pieces::add(uint64_t now, Msg &&piece)
{
	if (piece.h.part == 0)
		return std::move(piece);
	for (auto it = waiting.begin(); it != waiting.end();)
		if (now - it->second.since > KEEP_NS) {
			given_up++;
			drop(it++);
		} else
			++it;
	const int n = (int)(piece.h.part >> 16), i = (int)(piece.h.part & 0xffff);
	if (n < 2 || i >= n || piece.data.empty() || piece.data.size() > BUDGET) {
		wrong++;
		return std::nullopt;
	}
	const MsgHeader &h = piece.h;
	const Key k{ h.src, h.type, h.req_id, h.attempt, h.step, h.to, h.flags };
	auto it = waiting.find(k);
	if (it != waiting.end() && ((int)it->second.got.size() != n || !same(it->second.h, h))) {	// another message
		given_up++;
		drop(it);
		it = waiting.end();
	}
	if (it == waiting.end()) {
		Waiting w;
		w.h = h;
		w.got.resize(n);
		w.missing = n;
		w.since = now;
		it = waiting.emplace(k, std::move(w)).first;
	}
	Waiting &w = it->second;
	if (!w.got[i].empty())		// doubled
		return std::nullopt;
	while (w.missing > 1 && held + piece.data.size() > BUDGET) {	// the oldest go (maybe this one's; the last
									// piece of one needs no room)
		auto old = waiting.begin();
		for (auto j = waiting.begin(); j != waiting.end(); ++j)
			if (j->second.since < old->second.since)
				old = j;
		const bool mine = old == it;
		given_up++;
		drop(old);
		if (mine)
			return std::nullopt;
	}
	held += piece.data.size();
	w.bytes += piece.data.size();
	w.got[i] = std::move(piece.data);
	if (--w.missing > 0)
		return std::nullopt;
	const size_t size = w.got[0].size();
	for (int j = 1; j < n; j++)
		if (j + 1 < n ? w.got[j].size() != size : w.got[j].size() > size) {
			wrong++;
			drop(it);
			return std::nullopt;
		}
	Msg m;
	m.h = w.h;
	m.h.part = 0;
	m.data.reserve(w.bytes);
	for (const auto &g : w.got)
		m.data.insert(m.data.end(), g.begin(), g.end());
	m.h.bytes = (uint32_t)m.data.size();
	drop(it);
	whole++;
	return m;
}
