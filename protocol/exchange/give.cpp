#include "protocol/exchange/give.h"

namespace protocol {

const Awaited *Give::find(const Name &n, int32_t from) const
{
	const auto by = awaited_.find(n);
	if (by == awaited_.end())
		return nullptr;
	const auto a = by->second.find(from);
	return a != by->second.end() ? &a->second : nullptr;
}

AsBefore Give::as_before(int32_t from) const
{
	AsBefore all;
	for (auto [l, end] = left_.equal_range(from); l != end; ++l) {
		all.count++;
		all.digest ^= name_digest(l->second);
	}
	return all;
}

std::vector<Ask> Give::left_by(int32_t from) const
{
	std::vector<Ask> out;
	for (auto [l, end] = left_.equal_range(from); l != end; ++l) {
		const Awaited &w = *find(l->second, from);
		for (const Awaited::Run &r : w.runs)
			out.push_back(Ask{ l->second, r.off, r.len, false, w.of });
	}
	return out;
}

void Give::counts(const Name &n, int32_t from, bool stored, bool more)
{
	kept_[stored] += more ? 1 : (size_t)-1;
	if (stored)
		return;
	if (more)
		left_.emplace(from, n);
	else
		left_.erase(std::pair<int32_t, Name>(from, n));
}

const Awaited *Give::keep(const Ask &a, int32_t from, uint64_t at, bool stored)
{
	Awaited *w = const_cast<Awaited *>(find(a.name, from));
	if (!w || w->stored != stored) {
		if (kept_[stored] >= (stored ? most_.stored : most_.to_make))
			return nullptr;
		if (w)
			counts(a.name, from, w->stored, false);
		else
			w = &awaited_[a.name][from];
		w->stored = stored;
		counts(a.name, from, stored, true);
	}
	if (w->at != at)
		w->runs.clear();
	w->runs.push_back({ a.off, a.len });
	w->at = at, w->of = a.of;
	since_.note(at);
	return w;
}

std::set<Name> Give::asked_of(const std::vector<Name> &names) const
{
	std::set<Name> out;
	if (awaited_.empty())
		return out;
	for (const Name &n : names) {
		if (awaited_.count(n))
			out.insert(n);
		if (!has_slices(n))
			continue;
		// (Name's order has its slices by the slice)
		for (auto it = awaited_.lower_bound(slice_name(n, 0)); it != awaited_.end() && it->first.at == n.at && it->first.slice >= 0;) {
			const Name one = slice_name(n, it->first.slice);
			if (it->first == one)
				out.insert(one);
			it = awaited_.lower_bound(it->first < one ? one : slice_name(n, one.slice + 1));
		}
	}
	return out;
}

}	// namespace protocol
