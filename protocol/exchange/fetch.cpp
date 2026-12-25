#include <format>
#include <algorithm>

#include "protocol/exchange/fetch.h"

namespace protocol {

// a piece of a value asked for, of whichever node it came (a name's bytes are the same on each): the whole value, once
// every piece came
bool Fetch::take(const Piece &p, int32_t of, const Life &life, uint64_t now, std::optional<std::vector<char>> &whole, bool last_once)
{
	auto a = asked.find(p.name);
	if (a == asked.end() || !Assembly::fits(p))
		return false;
	Assembly &s = comes(p.name);
	switch (s.put(p)) {
	case Assembly::Put::nothing: return false;
	case Assembly::Put::parity_kept: return true;
	case Assembly::Put::placed: break;
	}
	a->second.said = 0;	// the value is there: its ask waits no more for it to be made (what is missing of it is asked for)
	a->second.from = of;
	a->second.from_life = life;
	if (s.missing == 0) {
		whole = std::move(s.bytes);
		coming.erase(p.name);
		if (notes) {
			noted.push_back(p.name);
			lacked.push_back(p.name);
		}
		by_when.erase(a->second.turn);
		asked.erase(a);
		relist = true;
		return true;
	}
	asked_at(a->second, now);	// it comes: asked again only once none has come for a while
	if (s.half_come(a->second.off, a->second.len, last_once))	// the window asked came half: asked on at once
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
		if (goes) {
			by_when.erase(kv.second.turn);
			if (notes)
				lacked.push_back(kv.first);
		}
		return goes;
	});
	comes_no_more([&](const auto &kv) { return !asked.count(kv.first); });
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

std::string Fetch::waits(uint64_t now) const
{
	std::string s;
	for (const auto &[n, a] : asked)
		s += std::format("; asks {} of {} (for {:.3f} s{})", n.str(), a.to, (double)(now - a.lacked_since) / 1e9, a.len ? std::format(", window {}+{}", a.off, a.len) : "");
	for (const auto &[n, c] : coming)
		if (c.missing)
			s += std::format("; {} {} of {} pieces missing", n.str(), c.missing, c.have.size());
	return s;
}

}	// namespace protocol
