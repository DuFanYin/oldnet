#include "protocol/pieces.h"

#include <algorithm>
#include <cstring>

using namespace base;

namespace protocol {

std::vector<Msg> pieces_of(Msg &&m, size_t max, const PullItem *w)
{
	if (m.data.size() <= std::max<size_t>(max, 1)) {
		m.h.part = 0;
		std::vector<Msg> out;
		out.push_back(std::move(m));
		return out;
	}
	return pieces_of(m.h, m.data, max, w);
}

std::vector<Msg> pieces_of(const MsgHeader &h, const std::vector<char> &data, size_t max, const PullItem *w)
{
	max = std::max<size_t>(max, 1);
	std::vector<Msg> out;
	const size_t n = (data.size() + max - 1) / max;
	if (n < 2 || n > 0xffff)
		return out;
	out.reserve(w ? 0 : n);
	for (size_t i = w ? w->first : 0; i < n; i++) {
		if (w && !w->wants((int)i))
			continue;
		Msg p;
		p.h = h;
		p.h.part = (uint32_t)(n << 16 | i);
		const size_t a = i * max, b = std::min(data.size(), a + max);
		p.data.assign(data.begin() + (std::ptrdiff_t)a, data.begin() + (std::ptrdiff_t)b);
		out.push_back(std::move(p));
	}
	return out;
}

namespace {

// d[0, n) ^= s[0, n), eight bytes at a time
void xor_into(char *d, const char *s, size_t n)
{
	size_t i = 0;
	for (; i + 8 <= n; i += 8) {
		uint64_t a, b;
		memcpy(&a, d + i, 8);
		memcpy(&b, s + i, 8);
		a ^= b;
		memcpy(d + i, &a, 8);
	}
	for (; i < n; i++)
		d[i] ^= s[i];
}

} // namespace

Msg parity_of(const std::vector<Msg> &ps, size_t max)
{
	if (ps.size() < 2)
		return ps.empty() ? Msg{} : ps[0];
	max = std::max<size_t>(max, 1);
	Msg p;
	p.h = ps.back().h;
	p.h.part = (uint32_t)(ps.size() << 16 | PARITY);
	p.data.assign(max + 2, 0);
	for (const Msg &q : ps)
		xor_into(p.data.data(), q.data.data(), std::min(q.data.size(), max));
	const size_t last = ps.back().data.size();
	p.data[max] = (char)(last & 0xff);
	p.data[max + 1] = (char)(last >> 8 & 0xff);
	return p;
}

std::vector<char> parity_bytes(const std::vector<char> &data, size_t max)
{
	max = std::max<size_t>(max, 1);
	std::vector<char> p(max + 2, 0);
	const size_t n = pieces_in(data.size(), max);
	for (size_t i = 0; i < n; i++)
		xor_into(p.data(), data.data() + i * max, std::min(data.size() - i * max, max));
	const size_t last = data.size() - (n - 1) * max;
	p[max] = (char)(last & 0xff);
	p[max + 1] = (char)(last >> 8 & 0xff);
	return p;
}

std::vector<Msg> PieceRun::msgs() const
{
	std::vector<Msg> out;
	each([&](const MsgHeader &g, const char *p, size_t n) {
		Msg m;
		m.h = g;
		m.data.assign(p, p + n);
		out.push_back(std::move(m));
	});
	return out;
}

IncomingValue::PieceOutcome IncomingValue::add(uint64_t now, int src, const Msg &piece, size_t max)
{
	const size_t n = piece.h.part >> 16, i = piece.h.part & 0xffff;
	if (n < 2 || (count && (size_t)count != n) ||
	    (i == PARITY ? piece.data.size() != max + 2
			 : i >= n || piece.data.empty() || piece.data.size() > max || (i + 1 < n && piece.data.size() != max)))
		return WRONG;
	if (!count)
		begin((int)n);
	if (buf.empty())
		buf.resize(n * max);
	last = now;
	const int hi = (int)std::min(i, n);
	auto f = std::lower_bound(from.begin(), from.end(), src, [](const std::pair<int, int> &e, int x) { return e.first < x; });
	if (f == from.end() || f->first != src)
		from.insert(f, { src, hi });
	else
		f->second = std::max(f->second, hi);
	passed_ = INT32_MAX;
	for (const auto &[x, h] : from)
		passed_ = std::min(passed_, h);
	auto put = [&](size_t k, size_t size) {	// piece k is here, of `size` bytes
		have[k >> 6] |= 1ull << (k & 63);
		if (k + 1 == n)
			last_bytes = size;
		bytes += size;
	};
	if (i == PARITY) {
		if (!parity.empty() || missing == 0)
			return AGAIN;
		parity = piece.data;
	} else {
		if (has((int)i))
			return AGAIN;
		memcpy(buf.data() + i * max, piece.data.data(), piece.data.size());
		put(i, piece.data.size());
		--missing;
	}
	// every piece but one, and the parity: that one is the parity XOR the others (the last piece of the size the
	// parity gives)
	if (missing == 1 && !parity.empty()) {
		size_t j = 0;
		while (has((int)j))
			j++;
		const size_t size = j + 1 < n ? max : ((size_t)(uint8_t)parity[max] | (size_t)(uint8_t)parity[max + 1] << 8);
		if (size == 0 || size > max)
			return NEW;
		char *d = buf.data() + j * max;
		memcpy(d, parity.data(), size);
		for (size_t k = 0; k < n; k++)
			if (k != j)
				xor_into(d, buf.data() + k * max, std::min(k + 1 < n ? max : last_bytes, size));
		put(j, size);
		missing = 0;
	}
	return missing == 0 ? WHOLE : NEW;
}

void IncomingValue::begin(int n)
{
	count = n;
	missing = n;
	have.assign(((size_t)n + 63) / 64, 0);
}

std::vector<char> IncomingValue::whole()
{
	buf.resize(bytes);	// every piece but the last of max bytes: the value is the first `bytes` of the buffer
	return std::move(buf);
}

bool IncomingValue::came_from(int x) const
{
	for (const auto &[y, h] : from)
		if (y == x)
			return true;
	return false;
}

int IncomingValue::lost() const
{
	int n = 0;
	for (int i = 0, p = passed(); i < p; i++)
		n += !has(i);
	return n;
}

PullItem IncomingValue::want(const ValueName &n, bool lost_only) const
{
	PullItem w;
	w.name = n;
	w.how = WANT_THESE;
	w.count = (uint16_t)count;
	w.pieces.assign(((size_t)count + 7) / 8, 0);
	for (int i = 0; i < count; i++)
		if (!has(i) && (!lost_only || lost(i)))
			w.pieces[(size_t)i / 8] |= (uint8_t)(1u << (i % 8));
	return w;
}

void IncomingValue::burst(int pieces, int b, uint64_t now)
{
	if (asked.rounds || pieces <= 0 || (count && count != pieces))
		return;
	if (!count)
		begin(pieces);
	asked.round.assign(pieces, 0);
	asked.asks.assign(pieces, 0);
	asked.rounds = 1;
	asked.next = std::min(std::max(b, 0), pieces);
	for (int i = 0; i < asked.next; i++) {
		asked.round[i] = 1;
		asked.asks[i] = 1;
		asked.order.push_back({ 1, i });
	}
	asked.waiting = asked.next;
	asked.t = asked.since = now;
}

uint64_t IncomingValue::came(int i, uint64_t now)
{
	asked.since = asked.came_t = now;
	asked.lost_all = false;
	if (i < 0 || i >= (int)asked.round.size() || !asked.round[i])
		return 0;
	const uint32_t r = asked.round[i];
	asked.round[i] = 0;
	asked.waiting--;
	if (asked.asks[i] > 1)	// which ask it answers, unknown: it shows nothing of the others
		return 0;
	uint64_t trip = 0;
	if (r == asked.timed) {
		trip = std::max<uint64_t>(now - std::min(now, asked.timed_t), 1);
		asked.timed = 0;
	}
	const std::pair<uint32_t, int> key{ r, i };
	while (!asked.order.empty() && asked.order.front() <= key) {
		const auto [fr, fi] = asked.order.front();
		asked.order.pop_front();
		if (asked.round[fi] != fr)	// come, or asked again since
			continue;
		asked.round[fi] = 0;		// passed: lost
		asked.waiting--;
		asked.again.push_back(fi);
		if (fr == asked.timed)
			asked.timed = 0;
	}
	return trip;
}

void IncomingValue::all_lost()
{
	for (const auto &[r, i] : asked.order)
		if (asked.round[i] == r) {
			asked.round[i] = 0;
			asked.waiting--;
			asked.again.push_back(i);
		}
	asked.order.clear();
	asked.timed = 0;
	asked.lost_all = true;
}

int IncomingValue::to_ask() const
{
	int n = 0;
	for (int i : asked.again)
		n += !has(i) && !asked.round[i];
	for (int i = asked.next; i < count; i++)
		n += !has(i);
	return n;
}

PullItem IncomingValue::ask(const ValueName &n, int k, uint64_t now, int &lost)
{
	lost = 0;
	PullItem w;
	w.name = n;
	w.how = WANT_THESE;
	std::vector<int> idx;
	std::sort(asked.again.begin(), asked.again.end());
	asked.again.erase(std::unique(asked.again.begin(), asked.again.end()), asked.again.end());
	size_t a = 0;
	for (; a < asked.again.size() && (int)idx.size() < k; a++) {
		const int i = asked.again[a];
		if (!has(i) && !asked.round[i])
			idx.push_back(i);
	}
	asked.again.erase(asked.again.begin(), asked.again.begin() + (long)a);
	lost = (int)idx.size();
	for (; asked.next < count && (int)idx.size() < k; asked.next++)
		if (!has(asked.next))
			idx.push_back(asked.next);
	if (idx.empty())
		return w;
	if (!asked.waiting && !asked.lost_all)
		asked.since = now;
	const uint32_t r = ++asked.rounds;
	for (int i : idx) {
		asked.round[i] = r;
		asked.asks[i] = (uint8_t)std::min(asked.asks[i] + 1, 255);
		asked.order.push_back({ r, i });
	}
	asked.waiting += (int)idx.size();
	asked.t = now;
	if (!asked.timed) {
		asked.timed = r;
		asked.timed_t = now;
	}
	w.count = (uint16_t)count;
	w.first = (uint16_t)idx.front();
	w.pieces.assign((size_t)(idx.back() - idx.front()) / 8 + 1, 0);
	for (int i : idx)
		w.pieces[(size_t)(i - idx.front()) / 8] |= (uint8_t)(1u << ((i - idx.front()) % 8));
	return w;
}

}	// namespace protocol
