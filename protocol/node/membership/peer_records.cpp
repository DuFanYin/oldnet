// The others' records of a request (peer_records.h).
#include "protocol/node/membership/peer_records.h"

#include <algorithm>

namespace protocol {

int32_t PeerRecords::last_stage_progress(uint64_t attempt) const
{
	auto it = last_stage_done.find(attempt);
	return it == last_stage_done.end() ? last_stage_watermark : std::max(last_stage_watermark, it->second);
}

bool PeerRecords::done_by(const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r,
			  const Layout &layout) const
{
	const int32_t g = r.made_stage(n);
	if (g < 0)
		return false;
	if (last_stage_progress(attempt) >= n.step)
		return true;
	const std::vector<int32_t> &f = farthest_from(attempt, directory, layout);
	return g < (int32_t)f.size() && f[g] != no_step && f[g] >= n.step;
}

const std::vector<int32_t> &PeerRecords::farthest_from(uint64_t attempt, const Directory &directory, const Layout &layout) const
{
	Farthest &f = farthest;
	if (f.valid && f.changes == changes_ && f.directory == directory.changes() && f.attempt == attempt)
		return f.from;
	f = Farthest{ changes_, directory.changes(), attempt, true, std::vector<int32_t>(layout.G, no_step) };
	for (const auto &[x, p] : peers)
		if (p.attempt == attempt && p.done != no_step && directory[x].shard >= 0) {
			int32_t &s = f.from[layout.stage(directory[x].shard)];
			s = std::max(s, p.done);
		}
	for (int g = layout.G - 2; g >= 0; g--)
		f.from[g] = std::max(f.from[g], f.from[g + 1]);
	return f.from;
}

void PeerRecords::attempt_begins(uint64_t attempt)
{
	last_stage_watermark = low_watermark_ = attempt_start(attempt);
	last_stage_done.erase(last_stage_done.begin(), last_stage_done.lower_bound(attempt));
}

void PeerRecords::record_in(int x, const PeerStatus &s)
{
	changes_++;
	const auto had = peers.find(x);
	if (had == peers.end() ? !s.retained_stages.empty() : had->second.retained_stages != s.retained_stages)
		retained_changes_++;
	if (had == peers.end() || had->second.attempt != s.attempt || had->second.can_progress != s.can_progress ||
	    had->second.catching != s.catching)
		standing_changes_++;
	peers.insert_or_assign(x, s);
	if (s.last_stage && s.done != no_step) {
		auto [it, fresh] = last_stage_done.try_emplace(s.attempt, s.done);
		it->second = std::max(it->second, s.done);
	}
}

void PeerRecords::forget(int x)
{
	changes_++;
	if (const auto had = peers.find(x); had != peers.end()) {
		standing_changes_++;
		if (!had->second.retained_stages.empty())
			retained_changes_++;
	}
	peers.erase(x);
}

bool PeerRecords::has(int x, const ValueName &n, uint64_t attempt, const Directory &directory, const ValueRoles &r,
		      const Layout &layout) const
{
	if (!layout.is_node(x) || directory[x].shard < 0)
		return false;
	auto p = peers.find(x);
	if (p == peers.end() || p->second.attempt != attempt || p->second.done == no_step)
		return false;
	const int32_t q = directory[x].shard;
	if (!ValueRoles::of_stage_step(n))
		return false;
	// (the head's partial sum: the last stage's sum stands for it)
	return layout.stage(q) == r.made_stage(n) && p->second.done >= n.step;
}

}	// namespace protocol
