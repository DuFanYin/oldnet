#include "protocol/exchange/holdings.h"

#include <algorithm>
#include <memory>
#include <utility>

namespace protocol {

// ---- where a value is here

std::optional<Holding> Holdings::of(const Name &n) const
{
	if (!n.request)
		return in_storage(n) ? std::optional(Holding::weights) : std::nullopt;
	const bool runs = lane_.run() && lane_.request() == n.request;
	if ((!runs || !run_gives(n)) && (log_reads_.held(unsliced(n)) || stores(Holding::logs, n)))
		return Holding::logs;
	return runs ? std::optional(Holding::run) : std::nullopt;
}

Values::Bytes Holdings::gives(Holding c, const Name &n, Class of) const
{
	switch (c) {
	case Holding::weights: return weight_reads_.held(n, of);
	case Holding::logs: return log_gives(n, of);
	case Holding::run: return run_gives(n);
	}
	return nullptr;
}

Values::Bytes Holdings::run_gives(const Name &n) const
{
	if (!lane_.run())
		return nullptr;
	if (Values::Bytes b = headers_.value(n))
		return b;
	if (Values::Bytes b = lane_.run()->values.share(n))
		return b;
	if (std::optional<std::vector<char>> cut = lane_.slice_held(n))
		return std::make_shared<const std::vector<char>>(std::move(*cut));
	return nullptr;
}

// (a slice is cut of the whole read, and keeps it alive)
Values::Bytes Holdings::log_gives(const Name &n, Class of) const
{
	const Values::Bytes whole = log_reads_.held(unsliced(n), of);
	if (!whole || n.slice < 0)
		return whole;
	std::optional<std::vector<char>> cut = env_.graph.cut(n, *whole);
	if (!cut)
		return nullptr;
	return Values::Bytes(new const std::vector<char>(std::move(*cut)), [whole](const std::vector<char> *b) { delete b; });
}

bool Holdings::stores(Holding c, const Name &n) const
{
	switch (c) {
	case Holding::weights: return res_.holds(n);
	case Holding::logs: return logs_.holder(unsliced(n)) != nullptr || headers_.holds(n);
	case Holding::run: return jobs_ && jobs_->way(n) == Jobs::Way::read;
	}
	return false;
}

bool Holdings::made_when_asked(Holding c, const Name &n) const
{
	return c == Holding::run && jobs_ && n.kind == Kind::part && jobs_->makes(n) && res_.loaded() == res_.shard();
}

bool Holdings::will_have(Holding c, const Self &self, const Name &n) const
{
	if (c != Holding::run)
		return stores(c, n);
	return jobs_ && (jobs_->way(n) != Jobs::Way::none || env_.graph.makes(env_.id, self, lane_.record(), n));
}

Holdings::WillHave Holdings::will_have_by(Holding c, const Self &self) const
{
	WillHave w{};
	switch (c) {
	case Holding::weights: w.stored = res_.stored_changes(); break;
	case Holding::logs: w.stored = logs_.losses() + headers_.losses(); break;
	case Holding::run: return WillHave{ self.shard, self.loaded, lane_.head() != nullptr, lane_.record(), 0, placement_.changes() };
	}
	return w;
}

// ---- how it is got for others

void Holdings::start(Holding c, const Name &n, int32_t from, Class of, uint64_t now)
{
	switch (c) {
	case Holding::weights: weight_reads_.ask(n, of, now); break;
	case Holding::logs: log_reads_.ask(unsliced(n), of, now); break;
	case Holding::run:
		if (jobs_)
			jobs_->asked(n, from, now);
		break;
	}
}

void Holdings::gave(Holding c, const Name &n, int32_t from, Class of, uint64_t now)
{
	switch (c) {
	case Holding::weights: weight_reads_.gave(n, of, now); break;
	case Holding::logs: log_reads_.gave(unsliced(n), of, now); break;
	case Holding::run:	// (it was asked for now: kept while it is)
		if (jobs_)
			jobs_->asked(n, from, now);
		break;
	}
}

// Of the logs and headers: one no log and no header holds any more is not read. Of the weights and tables: what is
// only one more copy for who asks has a room of its own, and is read when no other waits to be, so that it keeps no
// range from being read for those on its shard while its pieces wait behind all else on the link up
void Holdings::read(uint64_t now)
{
	log_reads_.next(now, env_.times, env_.terms.link, [&](const Name &n, Class) { return logs_.read(n, false, store_) || headers_.read(n, false); });
	weight_reads_.next(now, env_.times, env_.terms.link, [&](const Name &n, Class) {
		const uint64_t range = env_.terms.range_bytes, off = (uint64_t)n.step * range, total = env_.graph.stored_bytes(n);
		if (!res_.holds(n) || off >= total)
			return false;
		store_.range_read(n, off, (size_t)std::min(range, total - off));
		return true;
	});
}

void Holdings::weights_read(const Name &range, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		weight_reads_.came(range, std::make_shared<const std::vector<char>>(std::move(data)), now);
	else
		weight_reads_.failed(range);
}

void Holdings::log_read(const Name &n, bool ok, std::vector<char> &&data, uint64_t now)
{
	if (ok)
		log_reads_.came(n, std::make_shared<const std::vector<char>>(std::move(data)), now);
	else
		log_reads_.failed(n);
}

}	// namespace protocol
