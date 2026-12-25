#include "protocol/serving/log.h"

#include <algorithm>
#include <utility>

namespace protocol {

namespace {

Name of_step_0(Name n)
{
	n.step = 0;
	return n;
}

}	// namespace

bool Reach::spanned(const Name &n) const
{
	if (n.step < 0 || n.step > hi_)
		return false;
	const auto s = std::upper_bound(spans_.begin(), spans_.end(), n.step, [](int32_t i, const Span &x) { return i < x.from; });
	return s != spans_.begin() && std::binary_search(std::prev(s)->names.begin(), std::prev(s)->names.end(), of_step_0(n));
}

bool Reach::has(const Name &n) const
{
	if (spanned(n)) {
		const auto h = holes_.find(n.step);
		return h == holes_.end() || !h->second.count(n);
	}
	return ahead_.count(n) > 0;
}

void Reach::put(const Name &n)
{
	if (spanned(n)) {
		if (const auto h = holes_.find(n.step); h != holes_.end() && h->second.erase(n) && h->second.empty())
			holes_.erase(h);
	} else
		ahead_.insert(n);
}

void Reach::lost(const Name &n)
{
	if (spanned(n)) {
		holes_[n.step].insert(n);
		to_ = std::min(to_, n.step - 1);
	} else
		ahead_.erase(n);
}

// Each step past `to`, through `most`: one through hi_ is whole once it has no hole; one past it, once every name of
// its cell is put, which are then taken out of ahead_ into the spans
int32_t Reach::to(const Cell &cell, int32_t most)
{
	while (to_ < most) {
		const int32_t i = to_ + 1;
		if (i <= hi_) {
			if (holes_.count(i))
				return to_;
			to_ = i;
			continue;
		}
		const std::optional<std::vector<Name>> names = cell(i);
		if (!names || !std::all_of(names->begin(), names->end(), [&](const Name &n) { return ahead_.count(n) > 0; }))
			return to_;
		std::vector<Name> shape;
		for (const Name &n : *names) {
			ahead_.erase(n);
			shape.push_back(of_step_0(n));
		}
		std::sort(shape.begin(), shape.end());
		shape.erase(std::unique(shape.begin(), shape.end()), shape.end());
		if (spans_.empty() || spans_.back().names != shape)
			spans_.push_back(Span{ i, std::move(shape) });
		to_ = hi_ = i;
	}
	return to_;
}

Reach &Log::reach(const Name &n) { return n.kind == Kind::part ? parts_[n.at] : shared_; }

const Reach *Log::reach(const Name &n) const
{
	if (n.kind != Kind::part)
		return &shared_;
	const auto it = parts_.find(n.at);
	return it == parts_.end() ? nullptr : &it->second;
}

bool Log::has(const Name &n) const
{
	const Reach *r = reach(n);
	return r && r->has(n);
}

void Log::found(const std::vector<Name> &names)
{
	for (const Name &n : names)
		reach(n).put(n);
}

void Log::put(const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store)
{
	if (has(n))
		return;
	const uint64_t size = bytes->size();
	store.log_put(id_, n, std::move(bytes));
	putting_.emplace(n, size);
	putting_bytes_ += size;
	reach(n).put(n);
}

void Log::wrote(const Name &n)
{
	const auto it = putting_.find(n);
	if (it == putting_.end())	// (not put by this list: nothing to note)
		return;
	putting_bytes_ -= it->second;
	putting_.erase(it);
}

void Log::unreadable(const Name &n)
{
	if (const auto it = putting_.find(n); it != putting_.end()) {
		putting_bytes_ -= it->second;
		putting_.erase(it);
	}
	if (has(n))
		reach(n).lost(n);
}

void Log::drop(NodeStorage &store)
{
	store.log_drop(id_);
	shared_.clear();
	parts_.clear();
	putting_.clear();
	putting_bytes_ = 0;
}

// The shard's parts are reached no further than what the stage's nodes log alike: a step is whole with both, and a
// stage that hands nothing on has no part to wait for at any step. (Each cell is asked once, though two reaches read it)
int32_t Log::to(int32_t q, const Cell &cell)
{
	std::optional<std::pair<int32_t, std::optional<std::vector<Name>>>> last;
	const auto once = [&](int32_t i) -> const std::optional<std::vector<Name>> & {
		if (!last || last->first != i)
			last.emplace(i, cell(i));
		return last->second;
	};
	const auto of = [&](bool part) {
		return [&, part](int32_t i) -> std::optional<std::vector<Name>> {
			const std::optional<std::vector<Name>> &names = once(i);
			if (!names)
				return std::nullopt;
			std::vector<Name> out;
			for (const Name &n : *names)
				if ((n.kind == Kind::part) == part && (!part || n.at == q))
					out.push_back(n);
			return out;
		};
	};
	const int32_t shared = shared_.to(of(false), INT32_MAX);
	return std::min(shared, parts_[q].to(of(true), shared));	// (the parts' may be past it: a value alike was lost)
}

void Logs::found(const std::vector<StoredLog> &stored)
{
	for (const StoredLog &s : stored)
		of(s.id).found(s.names);
}

Log &Logs::of(const LogId &id) { return logs_.try_emplace(id, id).first->second; }

const Log *Logs::find(const LogId &id) const
{
	const auto it = logs_.find(id);
	return it == logs_.end() ? nullptr : &it->second;
}

Log *Logs::find(const LogId &id) { return const_cast<Log *>(std::as_const(*this).find(id)); }

void Logs::over(const RequestId &r, NodeStorage &store)
{
	for (auto it = logs_.lower_bound(LogId{ r, -1 }); it != logs_.end() && it->first.request == r;) {
		it->second.drop(store);
		it = logs_.erase(it);
		losses_++;
	}
}

const Log *Logs::holder(const Name &n) const
{
	if (!n.request)
		return nullptr;
	for (auto it = logs_.lower_bound(LogId{ n.request, -1 }); it != logs_.end() && it->first.request == n.request; ++it)
		if (it->second.has(n))
			return &it->second;
	return nullptr;
}

uint64_t Logs::putting_bytes() const
{
	uint64_t b = 0;
	for (const auto &[id, log] : logs_)
		b += log.putting_bytes();
	return b;
}

bool Logs::read(const Name &n, bool step, NodeStorage &store)
{
	if (reads(n))
		return true;
	const Log *l = holder(n);
	if (!l)
		return false;
	store.log_read(l->id(), n, step);
	reading_.insert(n);
	return true;
}

void Logs::read_done(const LogId &id, const Name &n, bool ok)
{
	reading_.erase(n);
	if (Log *l = find(id); l && !ok) {
		l->unreadable(n);
		losses_++;
	}
}

}	// namespace protocol
