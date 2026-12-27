#include <format>
#include <algorithm>

#include "protocol/exchange/fetch.h"

namespace protocol {

// A piece counts whichever node it came from: a name's bytes are the same on every node.
bool Fetch::take(const Piece &p, int32_t of, const Life &life, uint64_t now, std::optional<std::vector<char>> &whole, uint64_t span, bool &began)
{
	auto a = asked.find(p.name);
	if (a == asked.end() || !Assembly::fits(p))
		return false;
	began = !coming.contains(p.name);
	Assembly &s = comes(p.name);
	const Assembly::Put put = s.put(p);
	if (a->second.gone_unsized != 0) {	// (the value's size is known now)
		copies.owed += (uint64_t)a->second.gone_unsized * pieces_of(std::min(a->second.gone_len, s.total));
		a->second.gone_unsized = 0;
	}
	switch (put) {
	case Assembly::Put::nothing:	// a duplicate, first brought by another node: this node gives all the same
		if (!p.parity && of != a->second.to)
			(std::binary_search(a->second.gone_from.begin(), a->second.gone_from.end(), of) ? copies.again : copies.again_other)++;
		holds(a->second, of, life);
		gives(a->second, of);
		return false;
	// its run left before it: what is still missing of the run a jitter span from now was lost
	case Assembly::Put::parity_kept:
		gives(a->second, of);
		lost_by(a->second, now + span, false, of);
		return true;
	case Assembly::Put::placed: break;
	}
	// the value exists: its ask waits no more for it to be made (what is missing of it is asked for)
	a->second.kept = {};
	// (its ask stood where it was kept, last said up to a poll period ago: what is missing of it is asked for as
	// long after this piece as after an ask)
	if (a->second.until_ != 0)
		asked_at(a->second, now);
	holds(a->second, of, life);
	gives(a->second, of);
	if (!a->second.lost_all && !s.parity)	// the parity kept made its piece: nothing of its run is missing
		a->second.lost_at = 0;
	if (s.missing == 0) {
		whole = std::move(s.bytes);
		coming.erase(p.name);
		if (noted)
			noted->push_back(p.name);
		came.emplace_back(p.name, std::move(a->second.places_));
		goes(a);
		return true;
	}
	// (arriving, it is asked for again as long after the last ask as when nothing comes: its giver gives while it
	// is asked.) Half of the window asked has arrived: more is asked at once
	if (s.half_come(a->second.off, a->second.len))
		asked_at(a->second, 0);
	return true;
}

std::vector<Want> Fetch::wants() const
{
	std::vector<Want> out;
	for (uint32_t g = 0; g < groups.size(); g++)
		for (uint32_t i = 0; i < groups[g].size(); i++)
			if (const std::optional<Want> &w = groups[g][i]) {
				const auto a = asked.find(w->name);
				if (a != asked.end() && a->second.place() == Asked::Place{ g, i })
					out.push_back(*w);
			}
	return out;
}

void Fetch::groups_are(size_t n)
{
	for (size_t g = n; g < groups.size(); g++)
		places_are(g, 0);
	groups.resize(n);
}

void Fetch::places_are(size_t group, size_t n)
{
	for (size_t i = n; i < groups[group].size(); i++)
		want(group, i, std::nullopt);
	groups[group].resize(n);
}

void Fetch::want(size_t group, const std::vector<Want> &ws)
{
	places_are(group, ws.size());
	for (size_t i = 0; i < ws.size(); i++)
		want(group, i, ws[i]);
}

void Fetch::want(size_t group, size_t at, const std::optional<Want> &w)
{
	std::optional<Want> &is = groups[group][at];
	if (is == w)
		return;
	const Asked::Place p{ (uint32_t)group, (uint32_t)at };
	const bool one = is && w && is->name == w->name;
	if (is && !one)
		wanted_no_more_at(is->name, p);
	is = w;
	if (w && !one)
		wanted_at(w->name, p);
	// Wanted for a higher class than it was asked as: said at once, so that its giver gives it as that class. And
	// an ask that stands is due now: what is wanted of it is not as it was left.
	if (w)
		if (const auto a = asked.find(w->name); a != asked.end() && ((a->second.place() == p && w->of < a->second.of) || a->second.until_ != 0))
			asked_at(a->second, 0);
}

void Fetch::wanted_at(const Name &n, const Asked::Place &p)
{
	const auto [it, anew] = asked.try_emplace(n);
	Asked &a = it->second;
	if (anew)
		a.turn = by_when.insert(by_when.begin(), &a);
	if (const auto at = std::lower_bound(a.places_.begin(), a.places_.end(), p); at == a.places_.end() || *at != p)
		a.places_.insert(at, p);
}

void Fetch::wanted_no_more_at(const Name &n, const Asked::Place &p)
{
	const auto it = asked.find(n);
	if (it == asked.end())	// (its value came whole)
		return;
	std::erase(it->second.places_, p);
	if (it->second.places_.empty())
		left.push_back(n);
	else if (it->second.until_ != 0)	// (wanted as another place has it)
		asked_at(it->second, 0);
}

void Fetch::said()
{
	for (const auto &[n, places] : std::exchange(came, {}))
		for (const Asked::Place &p : places)
			if (p.group < groups.size() && p.at < groups[p.group].size() && groups[p.group][p.at] && groups[p.group][p.at]->name == n)
				wanted_at(n, p);
	for (const Name &n : std::exchange(left, {})) {
		const auto it = asked.find(n);
		if (it == asked.end() || !it->second.places_.empty())	// (gone, or wanted at another place since)
			continue;
		goes(it);
		if (coming.erase(n) > 0 && noted)
			noted->push_back(n);
	}
}

void Fetch::answered(const Answer &s, int32_t of, const Stamp &at, uint64_t echo, const std::array<uint64_t, classes> &apart)
{
	const auto it = asked.find(s.name);
	if (it == asked.end())
		return;
	Asked &a = it->second;
	if (!s.held) {
		if (a.from == of)
			a.from = -1;
		if (a.to == of)	// (it gives the value once it has it only if it keeps the ask)
			a.may_give = s.kept;
		if (a.to == of && (a.taken || (a.left && in_storage(s.name)))) {
			pass(a, of);
			asked_at(a, 0);
		} else if (a.to == of) {
			a.kept = s.kept ? Asked::Kept{ at.life, echo } : Asked::Kept{};
			if (!s.kept && a.until_ != 0)	// it keeps the ask no more
				asked_at(a, 0);
		}
		return;
	}
	holds(a, of, at.life);
	if (a.until_ != 0)	// (it is asked as of one that holds it)
		asked_at(a, 0);
	if (a.from != of)	// (another is asked, and gives)
		return;
	Asked::Word &w = a.word;
	if (s.reading) {
		w = {};
		a.still = false;
		return;
	}
	// this one's word before, of the same line
	const bool one = w.of == of && w.at.life == at.life && w.in == a.of;
	if (one && at.t < w.at.t + apart[(size_t)a.of])
		return;
	a.still = one && !w.gave && s.ahead >= w.ahead;
	w = Asked::Word{ of, at, a.of, s.ahead, false };
}

std::vector<Asked *> Fetch::due(uint64_t now, uint64_t again)
{
	while (!standing.empty() && standing.begin()->first <= now)
		asked_at(*standing.begin()->second, 0);
	if (lost_next != 0 && lost_next <= now) {	// those whose missing pieces are lost by now: to be asked now
		lost_next = 0;
		for (auto &[n, a] : asked)
			if (a.lost_at != 0 && a.lost_at <= now)
				asked_at(a, 0);
			else if (a.lost_at != 0)
				lost_next = lost_next != 0 ? std::min(lost_next, a.lost_at) : a.lost_at;
	}
	std::vector<Asked *> as;
	for (Asked *a : by_when) {
		if (a->at_ != 0 && now - a->at_ < again)
			break;
		as.push_back(a);
	}
	std::sort(as.begin(), as.end(), [](const Asked *a, const Asked *b) { return a->place() < b->place(); });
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
