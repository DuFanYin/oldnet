#include "protocol/serving/logs_exchange.h"

#include <algorithm>
#include <optional>
#include <set>

namespace protocol {

// Each value asked of it is read of its storage, unless it is being read (a slice: the whole it is cut of, read once
// for all its slices asked) or as much is held as may be; one no log holds any more goes
void LogsExchange::make()
{
	if (looked_at != out.jobs_changed) {
		const auto waits = [&](const Name &n) {
			const auto it = out.jobs.find(n);
			return it != out.jobs.end() && !it->second.making;
		};
		std::erase_if(waiting, [&](const Name &n) { return !waits(n); });
		const std::set<Name> listed(waiting.begin(), waiting.end());
		for (const auto &[n, job] : out.jobs)
			if (!job.making && !listed.count(n))
				waiting.push_back(n);
	}
	const uint64_t most = windows_held * (uint64_t)times.window(terms.link);
	size_t k = 0;
	for (; k < waiting.size() && read.bytes() < most; k++) {
		const Name n = waiting[k], whole = unsliced(n);
		if (!made_of.count(whole) && wholes_read() >= reads_most)
			break;
		if (logs.read(whole, false, store)) {
			out.jobs.at(n).making = true;
			made_of.emplace(whole, n);
		} else
			out.jobs.erase(n);
		out.jobs_changed++;
	}
	waiting.erase(waiting.begin(), waiting.begin() + (long)k);
	looked_at = out.jobs_changed;
}

int LogsExchange::wholes_read() const
{
	int k = 0;
	for (auto it = made_of.begin(); it != made_of.end(); it = made_of.upper_bound(it->first))
		k++;
	return k;
}

uint64_t LogsExchange::held_most(const Terms &t, const Timing &times, int tokens, const ValueBytes &b)
{
	const uint64_t C = (uint64_t)std::max(tokens, 1);
	const uint64_t value = C * std::max({ b.sums, b.ple_sum, b.hand, b.handoff, b.rows }) + value_held;
	return windows_held * (uint64_t)times.window(t.link) + reads_most * value;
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
