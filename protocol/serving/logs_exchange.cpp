#include "protocol/serving/logs_exchange.h"

#include <optional>

namespace protocol {

// Each value asked of it is read of its storage, unless it is being read (a slice: the whole it is cut of, read once
// for all its slices asked); one no log holds any more goes
void LogsExchange::make()
{
	for (auto it = out.jobs.begin(); it != out.jobs.end();) {
		Job &s = it->second;
		bool keep = true;
		if (!s.making) {
			const Name whole = unsliced(it->first);
			keep = logs.read(whole, false, store);
			s.making = keep;
			out.jobs_changed++;
			if (keep)
				made_of.emplace(whole, it->first);
		}
		it = keep ? std::next(it) : out.jobs.erase(it);
	}
}

// The whole read is made for who asked it, and each slice of it asked for, cut of it: what no one asked is not held.
// One not read, or a slice that is none of what was read, is made no more
void LogsExchange::read_done(const Name &n, bool ok, std::vector<char> &&data, uint64_t now)
{
	const auto [first, last] = made_of.equal_range(n);
	bool whole = false;	// it was asked whole
	for (auto it = first; it != last; ++it) {
		const Name &job = it->second;
		if (!out.jobs.count(job))
			continue;
		if (job == n)
			whole = true;
		else if (std::optional<std::vector<char>> cut = ok ? graph.cut(job, data) : std::nullopt)
			out.made(read, job, std::move(*cut), now);
		else
			out.not_made(read, job, &now);
	}
	made_of.erase(first, last);
	if (!whole)
		return;
	if (ok)
		out.made(read, n, std::move(data), now);
	else
		out.not_made(read, n, &now);
}

}	// namespace protocol
