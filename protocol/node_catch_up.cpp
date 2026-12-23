// CatchUp (Settings::catch_up): a node the low watermark has left behind takes its shard's KV cache farther on, no
// farther than a node of its shard has come in the attempt. The KV cache after a step is a value, X(q, j), the same
// bytes whichever node of the shard packs them, so catching up is taking a value: the node says which one (here), asks
// for it by its name as for any other, and a node of its shard that comes to that step packs it between two steps
// (Node::save). Without it such a node waits for the next attempt; one within the retention comes up by computing,
// which costs the nodes ahead of it nothing. The switch is the taking side's: a node gives what it holds or makes to
// who asks whatever its own.
#include <algorithm>
#include <cmath>

#include "protocol/node.h"

namespace protocol {

// What it takes, of the snapshots of its shard from which it can go on by computing: of a step kept (the next step's
// values are), past the attempt's start and more than a step past its own KV cache, of the request's steps. The first
// of these that there is, each read of its state alone:
//   1. one it has: whole in its memory, or a checkpoint in its storage; the farthest
//   2. one of which a piece came: that one, so that what came of it is not for nothing as the nodes ahead move on
//   3. one a node of its shard holds, by its record: whole in its memory, or in its storage; the farthest
//   4. one a node of its shard is to pack: the KV cache that node has next between two steps, after the step it
//      computes, or the one it has with no step begun. Of the first such node after its own place among the shard's
//      nodes, by the layout's order: not the one farthest on, which another's record may say for a moment only
// One it lacks is asked for (2 to 4) only while it would come soon enough (KvCache::too_late). When the node asked is
// past the step and packed nothing, it keeps no ask and answers with its record, and this gives the next step
int32_t Node::kv_cache_to_catch_up(const Lane &l) const
{
	if (!switches.catch_up)
		return NONE;
	const Run &run = *l.run;
	const Work &work = run.work;
	const Told &told = l.told;
	const int K = l.terms.retention_steps;
	const int32_t lo = kept_after(told, K), q = res.shard;
	const auto within = [&](int32_t j) {
		return j >= lo && j > told.attempt.start && (work.kv.cache == NONE || j > work.kv.cache + 1) && j < run.steps.L();
	};
	// the nodes of its shard in the attempt, as each said; and how far one of them has come in it
	struct Mate {
		int32_t x;
		const Entry *e;
		const LaneRecord *r;
	};
	const std::vector<int32_t> &on = graph.nodes_on(q);
	std::vector<Mate> mates;
	int32_t reach = NONE;
	const size_t mine = (size_t)(std::find(on.begin(), on.end(), id) - on.begin());
	for (size_t k = 1; k <= on.size(); k++) {	// from the one after its own place
		const int32_t x = on[(mine + k) % on.size()];
		if (x == id)
			continue;
		const Entry *e = peers.ev.fresh_entry(x, now);
		if (const LaneRecord *r = e && e->self.shard == q && !e->self.role ? fresh_record(x, l) : nullptr; r && r->attempt == told.attempt) {
			mates.push_back({ x, e, r });
			reach = std::max(reach, r->cache);
		}
	}
	int32_t best = NONE;
	const auto consider = [&](int32_t j) {
		if (within(j) && j <= reach)
			best = std::max(best, j);
	};
	const std::set<CheckpointId> &written = run.cps.written();
	for (auto c = written.lower_bound(run.cps.id(q, 0)); c != written.end() && c->shard == q; ++c)
		consider(c->step);
	for (const auto &[n, h] : run.snapshots.that_go())
		if (n.at == q)
			consider(n.step);
	if (best != NONE || work.kv.too_late)
		return best;
	for (const auto &[n, s] : run.in.coming)
		if (n.kind == Kind::snapshot && n.at == q && within(n.step))
			best = std::max(best, n.step);
	if (best != NONE)
		return best;
	for (const Mate &m : mates) {
		if (m.r->packed != NONE)
			consider(m.r->packed);
		for (const auto &[shard, step] : m.r->stored)
			if (shard == q)
				consider(step);
	}
	if (best != NONE)
		return best;
	for (const Mate &m : mates)
		if (const int32_t j = m.r->step != NONE ? m.r->step : m.r->cache; j >= 0 && within(j) && graph.makes(m.x, m.e->self, *m.r, told, K, snapshot_name(told.request(), q, j)))
			return j;
	return NONE;
}

// X(q, j), which it lacks, is worth taking: whole here it is of a step still kept, so that the node goes on from it.
// Its bytes take the giver's link up for a time, and the low watermark moves on meanwhile: by as many steps as it moved
// in as long of late (Run::pace), a step more or less, the more taken. How many bytes are left to come: of what came of
// it; with none come yet, as many as a snapshot of the shard last was (Run::snapshot_bytes). While either is not known
// it is asked for, and the first piece of it says how many bytes it is
bool Node::worth_taking(const Lane &l, int32_t j) const
{
	const Run &run = *l.run;
	uint64_t bytes = run.snapshot_of == res.shard ? run.snapshot_bytes : 0;
	if (const auto c = run.in.coming.find(snapshot_name(l.told.request(), res.shard, j)); c != run.in.coming.end())
		bytes = (uint64_t)c->second.missing * piece_bytes;
	if (bytes == 0 || run.pace.steps < 0 || run.pace.attempt != l.told.attempt)
		return true;
	const double on_link_ns = (double)bytes * 8e3 / terms.link.up_mbit;
	const double moves = (double)run.pace.steps * on_link_ns / ((double)Timing::pace_periods * (double)times.poll);
	return j >= kept_after(l.told, l.terms.retention_steps) + (int32_t)std::ceil(moves);
}

}	// namespace protocol
