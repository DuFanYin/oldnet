#include "protocol/exchange/give.h"

#include <array>
#include <format>
#include <iterator>
#include <optional>

namespace protocol {

const Awaited *Give::find(const Name &n, int32_t from) const
{
	const auto by = awaited_.find(n);
	if (by == awaited_.end())
		return nullptr;
	const auto a = by->second.find(from);
	return a != by->second.end() ? &a->second : nullptr;
}

bool Give::keep(const Ask &a, int32_t from, uint64_t at)
{
	Awaited *w = const_cast<Awaited *>(find(a.name, from));
	if (!w) {
		if (kept_ >= most_)
			return false;
		w = &awaited_[a.name][from];
		kept_++;
	}
	if (w->at != at)
		w->runs.clear();
	w->runs.push_back({ a.off, a.len });
	w->at = at, w->of = a.of;
	since_.note(at);
	return true;
}

void Give::forget(const Name &n, int32_t from)
{
	const auto by = awaited_.find(n);
	if (by == awaited_.end() || by->second.erase(from) == 0)
		return;
	kept_--;
	if (by->second.empty())
		awaited_.erase(by);
}

auto Give::fate_of(const Name &n, const Self &self, uint64_t now) const
{
	// (whether the value is here is looked for once for each class it is asked as)
	return [this, &n, now, to_have = holdings_.will_have(of_, self, n), here = std::array<std::optional<bool>, classes>{}](const Awaited &w) mutable {
		std::optional<bool> &is = here[(size_t)w.of];
		if (!is)
			is = holdings_.gives(of_, n, w.of) != nullptr;
		return *is ? Fate::given : !to_have ? Fate::no_more : now - w.at > env_.times.asks_kept_for() ? Fate::dropped : Fate::waits;
	};
}

// A kept ask stays as it was left until something it depends on changes. So each call looks only at the asks whose
// value came to be held (held_changed; for a slice, also the whole it is cut from); and at all of them when what the
// holding is to have may have changed (Holdings::WillHave), when the request or a token came (held by the request and the
// step alone), or when the earliest may have waited as long as an ask is kept.
std::vector<Give::Gone> Give::look(const std::vector<Name> &held_changed, const Self &self, uint64_t now)
{
	std::vector<Gone> gone;
	uint64_t earliest = no_time;	// ... said of those that wait on
	const auto look_at = [&](std::map<Name, ByAsker>::iterator n) {	// returns the name after it
		auto fate = fate_of(n->first, self, now);
		for (auto a = n->second.begin(); a != n->second.end();)
			if (const Fate is = fate(a->second); is != Fate::waits) {
				gone.push_back({ n->first, a->first, std::move(a->second), is });
				a = n->second.erase(a);
				kept_--;
			} else
				earliest = std::min(earliest, a++->second.at);
		return n->second.empty() ? awaited_.erase(n) : std::next(n);
	};
	const bool other = will_have_.changed(holdings_.will_have_by(of_, self));
	if (other || since_.due(now, env_.times.asks_kept_for()) || std::any_of(held_changed.begin(), held_changed.end(), in_header)) {
		for (auto n = awaited_.begin(); n != awaited_.end();)
			n = look_at(n);
		since_.looked(earliest);
		return gone;
	}
	for (const Name &n : asked_of(held_changed))
		look_at(awaited_.find(n));
	const Name *missed = nullptr;
	verify_.check(
		[&] {
			for (const auto &[n, by] : awaited_) {
				auto fate = fate_of(n, self, now);
				if (std::any_of(by.begin(), by.end(), [&](const auto &a) { return fate(a.second) != Fate::waits; }))
					missed = &n;
			}
			return !missed;
		},
		[&] { return std::format("an ask it kept for {} was to be looked at", missed->str()); });
	return gone;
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

std::vector<Name> Give::let_go(int32_t from, const RequestId &r)
{
	std::vector<Name> out;
	for (const auto &[n, by] : awaited_)
		if (n.request == r && !in_header(n) && by.contains(from))
			out.push_back(n);
	for (const Name &n : out)
		forget(n, from);
	return out;
}

std::vector<std::pair<int32_t, Name>> Give::clear()
{
	std::vector<std::pair<int32_t, Name>> out;
	for (const auto &[n, by] : awaited_)
		for (const auto &[from, a] : by)
			out.emplace_back(from, n);
	awaited_.clear();
	kept_ = 0;
	since_ = {};
	will_have_ = {};
	return out;
}

}	// namespace protocol
