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
	if (n.step < 0 || n.step > to_)
		return false;
	const auto s = std::upper_bound(spans_.begin(), spans_.end(), n.step, [](int32_t i, const Span &x) { return i < x.from; });
	return s != spans_.begin() && std::binary_search(std::prev(s)->names.begin(), std::prev(s)->names.end(), of_step_0(n));
}

bool Reach::has(const Name &n) const { return spanned(n) || ahead_.count(n) > 0; }

void Reach::put(const Name &n)
{
	if (!spanned(n))
		ahead_.insert(n);
}

// Advances to_ over each next step whose names are all put, moving them from ahead_ into the spans.
int32_t Reach::to(const Cell &cell, const Verifier &verify)
{
	const auto lacked = [&](const std::vector<Name> &names) { return std::find_if(names.begin(), names.end(), [&](const Name &x) { return ahead_.count(x) == 0; }); };
	if (lacks_ && by_.is(cell.by) && !ahead_.count(*lacks_)) {
		verify.check(
			[&] {
				const std::optional<std::vector<Name>> names = cell.names(to_ + 1);
				if (!names)
					return false;
				const auto n = lacked(*names);
				return n != names->end() && *n == *lacks_;
			},
			"what a log's next step lacks first is not what it was found to lack");
		return to_;
	}
	lacks_.reset();
	for (;;) {
		const int32_t i = to_ + 1;
		const std::optional<std::vector<Name>> names = cell.names(i);
		if (!names)
			return to_;
		if (const auto n = lacked(*names); n != names->end()) {
			lacks_ = *n;
			by_.set(cell.by);
			return to_;
		}
		std::vector<Name> shape;
		for (const Name &n : *names) {
			ahead_.erase(n);
			shape.push_back(of_step_0(n));
		}
		std::sort(shape.begin(), shape.end());
		shape.erase(std::unique(shape.begin(), shape.end()), shape.end());
		if (spans_.empty() || spans_.back().names != shape)
			spans_.push_back(Span{ i, std::move(shape) });
		to_ = i;
	}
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

bool Log::first_of(const Name &n) const
{
	const Reach *r = reach(n);
	return !r || r->empty();
}

void Log::wrote(const Name &n)
{
	const auto it = putting_.find(n);
	if (it == putting_.end())	// not put through this log: nothing to record
		return;
	putting_bytes_ -= it->second;
	putting_.erase(it);
}

void Log::drop(NodeStorage &store)
{
	store.log_drop(id_);
	shared_.clear();
	parts_.clear();
	putting_.clear();
	putting_bytes_ = 0;
}

// The shared values and shard q's parts are advanced separately, each as far as it goes. Parts are looked for only once
// one of the shard's has been put: a stage that hands off nothing has none at any step. The cell is asked once per step
// even when both stand at the same step.
LogTo Log::to(int32_t q, const Cell &cell, const Verifier &verify)
{
	std::optional<std::pair<int32_t, std::optional<std::vector<Name>>>> last;
	const auto once = [&](int32_t i) -> const std::optional<std::vector<Name>> & {
		if (!last || last->first != i)
			last.emplace(i, cell.names(i));
		return last->second;
	};
	const auto of = [&](bool part) {
		return Cell{ cell.by, [&, part](int32_t i) -> std::optional<std::vector<Name>> {
				    const std::optional<std::vector<Name>> &names = once(i);
				    if (!names)
					    return std::nullopt;
				    std::vector<Name> out;
				    for (const Name &n : *names)
					    if ((n.kind == Kind::part) == part && (!part || n.at == q))
						    out.push_back(n);
				    return out;
			    } };
	};
	const auto parts = parts_.find(q);
	return LogTo{ shared_.to(of(false), verify), parts == parts_.end() ? EMPTY : parts->second.to(of(true), verify) };
}

bool Log::empty() const { return shared_.empty() && shards().empty(); }

std::vector<int32_t> Log::shards() const
{
	std::vector<int32_t> out;
	for (const auto &[q, r] : parts_)
		if (!r.empty())
			out.push_back(q);
	return out;
}

void Logs::found(const std::vector<StoredLog> &stored)
{
	for (const StoredLog &s : stored)
		if (!of_header(s.id))
			of(s.id).found(s.names);
}

Log &Logs::of(const LogId &id)
{
	Log &log = logs_.try_emplace(id, id).first->second;
	changes_ += log.last_used != uses_ || uses_ == 0;
	log.last_used = ++uses_;
	return log;
}

void Logs::put(const LogId &id, const Name &n, std::shared_ptr<const std::vector<char>> bytes, NodeStorage &store)
{
	Log &log = of(id);
	changes_ += log.first_of(n);
	log.put(n, std::move(bytes), store);
}

std::vector<const Log *> Logs::latest() const
{
	std::vector<const Log *> out;
	for (const auto &[id, log] : logs_)
		out.push_back(&log);
	std::sort(out.begin(), out.end(), [](const Log *a, const Log *b) { return a->last_used > b->last_used; });
	return out;
}

const Log *Logs::find(const LogId &id) const
{
	const auto it = logs_.find(id);
	return it == logs_.end() ? nullptr : &it->second;
}

Log *Logs::find(const LogId &id) { return const_cast<Log *>(std::as_const(*this).find(id)); }

void Logs::over(const RequestId &r, NodeStorage &store)
{
	for (auto it = logs_.lower_bound(LogId{ RequestId{ r.requester, 0 }, -1 }); it != logs_.end() && it->first.request.requester == r.requester && it->first.request.number <= r.number;) {
		it->second.drop(store);
		it = logs_.erase(it);
		losses_++;
		changes_++;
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

int Log::steps_unwritten(int32_t before) const
{
	std::set<int32_t> steps;
	for (const auto &[n, bytes] : putting_)
		if (n.step < before)
			steps.insert(n.step);
	return (int)steps.size();
}

int Logs::steps_unwritten() const
{
	int out = 0;
	for (const auto &[id, log] : logs_)
		out += log.steps_unwritten(INT32_MAX);
	return out;
}

std::vector<int32_t> shards_logged(const Layout &layout, int32_t id, int32_t shard, const Logs &logs)
{
	std::vector<int32_t> holds;
	const auto of_its_own = [&](int g) { return layout.stage(layout.home(id)) == g || (shard >= 0 && layout.stage(shard) == g); };
	for (const Log *l : logs.latest()) {
		const std::vector<int32_t> made = l->shards();
		holds.insert(holds.end(), made.begin(), made.end());
		if (made.empty() && !l->empty() && !of_its_own(l->id().stage))
			holds.push_back(layout.shard(l->id().stage, 0));
	}
	return holds;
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

bool Logs::read_done(const LogId &id, const Name &n, bool ok)
{
	reading_.erase(n);
	const Log *l = find(id);
	return ok || !l || !l->has(n);
}

}	// namespace protocol
