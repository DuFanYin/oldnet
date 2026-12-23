#include <algorithm>

#include "protocol/fetch.h"

namespace protocol {

// a piece of a value asked for: the whole value, once every piece came. A snapshot's, of the node it is asked of: one
// packed anew (of another step) takes the place of the one that was coming
bool Fetch::take(const Piece &p, int32_t of, uint64_t now, std::optional<std::vector<char>> &whole, bool last_once)
{
	auto a = asked.find(asked_as(p.name));
	if (a == asked.end() || p.off % piece_bytes != 0 || (p.total > 0 && p.off >= p.total) ||
	    (p.parity ? !parity_fits(p) : p.bytes.size() != piece_len(p.total, p.off)))
		return false;
	if (p.name.kind == Kind::snapshot) {
		if (p.name.by != a->second.to)
			return false;
		comes_no_more([&](const auto &kv) { return kv.first != p.name && asked_as(kv.first) == a->first; });
	}
	const uint32_t pieces = pieces_of(p.total);
	Slot &s = comes(p.name);
	if (s.have.empty() || s.total != p.total)
		s = Slot{ p.total, std::vector<char>(p.total), std::vector<bool>(pieces), pieces, std::nullopt };
	// how many pieces of a parity's run are missing; k: the last of them
	auto missing_of = [&](const Piece &parity, uint32_t &k) {
		uint32_t m = 0;
		for (uint32_t i = parity.off / piece_bytes, end = i + parity.parity; i < end; i++)
			if (!s.have[i]) {
				m++;
				k = i;
			}
		return m;
	};
	uint32_t k = p.off / piece_bytes;
	std::vector<char> made;
	const std::vector<char> *bytes = &p.bytes;
	if (p.parity) {
		const uint32_t m = missing_of(p, k);
		if (m == 0)
			return false;
		if (m > 1) {
			s.parity = p;
			return true;
		}
		made = restored(p, s.bytes, k);
		bytes = &made;
	} else if (s.have[k])
		return false;
	for (;;) {	// the piece; and with it, what the parity kept is all but one of: that one too
		std::copy(bytes->begin(), bytes->end(), s.bytes.begin() + (size_t)k * piece_bytes);
		s.have[k] = true;
		s.missing--;
		if (!s.parity || missing_of(*s.parity, k) > 1)
			break;
		const Piece parity = std::move(*s.parity);
		s.parity.reset();
		if (s.have[k])	// none of its run is missing
			break;
		made = restored(parity, s.bytes, k);
		bytes = &made;
	}
	a->second.said = 0;	// the value is there: its ask waits no more for it to be made (what is missing of it is asked for)
	a->second.from = of;
	if (s.missing == 0) {
		whole = std::move(s.bytes);
		coming.erase(p.name);
		if (notes)
			noted.push_back(p.name);
		by_when.erase(a->second.turn);
		asked.erase(a);
		relist = true;
		return true;
	}
	asked_at(a->second, now);	// it comes: asked again only once none has come for a while
	// the window asked came half: the rest and as much again asked at once (what is on its way is not given again)
	const uint32_t from = a->second.off / piece_bytes;
	const uint32_t to = std::min<uint32_t>(pieces, (uint32_t)(((uint64_t)a->second.off + a->second.len + piece_bytes - 1) / piece_bytes));
	if (!(last_once && to >= pieces) && std::all_of(s.have.begin() + from, s.have.begin() + std::max(from, from + (to - std::min(from, to) + 1) / 2), [](bool h) { return h; }))
		asked_at(a->second, 0);
	return true;
}

void Fetch::list(std::vector<Name> names)
{
	listed = std::move(names);
	relist = false;
	std::vector<Name> wanted = listed;
	std::sort(wanted.begin(), wanted.end());
	std::erase_if(asked, [&](auto &kv) {
		const bool goes = !std::binary_search(wanted.begin(), wanted.end(), kv.first);
		if (goes)
			by_when.erase(kv.second.turn);
		return goes;
	});
	comes_no_more([&](const auto &kv) { return !asked.count(asked_as(kv.first)); });
	for (uint32_t i = 0; i < listed.size(); i++) {
		const auto [it, anew] = asked.try_emplace(listed[i]);
		Asked &a = it->second;
		if (anew)
			a.turn = by_when.insert(by_when.begin(), &a);
		a.place_ = i;
	}
}

std::vector<Asked *> Fetch::due(uint64_t now, uint64_t again) const
{
	std::vector<Asked *> as;
	for (Asked *a : by_when) {
		if (a->at_ != 0 && now - a->at_ < again)
			break;
		as.push_back(a);
	}
	std::sort(as.begin(), as.end(), [](const Asked *a, const Asked *b) { return a->place_ < b->place_; });
	return as;
}

uint64_t Fetch::held_bytes() const
{
	uint64_t b = 0;
	for (const auto &[n, c] : coming)
		b += c.bytes.size() + (c.parity ? c.parity->bytes.size() : 0);
	return b;
}

}	// namespace protocol
