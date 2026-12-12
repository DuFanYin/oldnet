#include "protocol/pieces.h"

#include <algorithm>

std::vector<Msg> pieces_of(Msg &&m, size_t max, const Want *w)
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
	out.reserve(w ? 0 : n);
	for (size_t i = 0; i < n; i++) {
		if (w && !w->wants((int)i))
			continue;
		Msg p;
		p.h = m.h;
		p.h.part = (uint32_t)(n << 16 | i);
		const size_t a = i * max, b = std::min(m.data.size(), a + max);
		p.data.assign(m.data.begin() + a, m.data.begin() + b);
		out.push_back(std::move(p));
	}
	return out;
}

Coming::Took Coming::add(uint64_t now, int src, const Msg &piece, size_t max)
{
	const size_t n = piece.h.part >> 16, i = piece.h.part & 0xffff;
	if (n < 2 || i >= n || (!got.empty() && got.size() != n) || piece.data.empty() || piece.data.size() > max ||
	    (i + 1 < n && piece.data.size() != max))
		return WRONG;
	if (got.empty()) {
		got.resize(n);
		missing = (int)n;
	}
	last = now;
	int &h = from.try_emplace(src, (int)i).first->second;
	h = std::max(h, (int)i);
	if (!got[i].empty())
		return AGAIN;
	got[i] = piece.data;
	bytes += piece.data.size();
	return --missing == 0 ? WHOLE : NEW;
}

std::vector<char> Coming::whole() const
{
	std::vector<char> d;
	d.reserve(bytes);
	for (const std::vector<char> &p : got)
		d.insert(d.end(), p.begin(), p.end());
	return d;
}

int Coming::passed() const
{
	if (from.empty())
		return -1;
	int p = INT32_MAX;
	for (const auto &[x, h] : from)
		p = std::min(p, h);
	return p;
}

int Coming::lost() const
{
	int n = 0;
	for (int i = 0, p = passed(); i < p; i++)
		n += got[i].empty();
	return n;
}

Want Coming::want(const Name &n, bool lost_only) const
{
	Want w;
	w.name = n;
	w.how = WANT_THESE;
	w.count = (uint16_t)got.size();
	w.pieces.assign((got.size() + 7) / 8, 0);
	for (size_t i = 0; i < got.size(); i++)
		if (got[i].empty() && (!lost_only || lost((int)i)))
			w.pieces[i / 8] |= (uint8_t)(1u << (i % 8));
	return w;
}
