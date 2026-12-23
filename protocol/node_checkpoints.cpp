// A run's snapshots on a node: X(q, i), shard q's KV cache after step i, packed. One is a value as any other, asked for
// and given by its name (node_fetch.cpp, node_give.cpp); what is its own is here, from when one comes to be held whole
// until it is for nothing. The node packs its KV cache between two steps (save): at a checkpoint's step, for its
// storage, and at whatever step a node of its shard asked for. One held whole is put to its storage if it is a
// checkpoint to keep there (store_snapshots), restored if it is the KV cache the node is to take (take_kv_cache), given
// to who asks, and dropped once none of these holds (snapshot_needed). The checkpoints in its storage are the run's list
// (Checkpoints), read again when one is to be taken or is asked for.
//
// A shard's checkpoints are kept off it too (Terms::checkpoint_copies, the group's): a node whose storage the layout
// has hold a shard's weights, and that is not on that shard, keeps the shard's checkpoints (Layout::keeps_copies). They
// are the nodes the coordinator gives the shard to once its own are gone (Role::assign), so the attempt's start is in
// their storage already, and a new attempt starts from the completed checkpoint though every node of a shard is lost at
// once. Such a node asks for them itself, one at a time; the coordinator names the checkpoint being completed and
// completes it only once such a copy of every shard is stored (View::checkpoints, Role::decide_on).
#include <algorithm>
#include <format>

#include "protocol/node.h"

namespace protocol {

// ---- what it holds, and says it holds

const std::vector<char> *Node::snapshot_held(const Lane &l, int32_t q, int32_t c) const
{
	return l.run->snapshots.get(snapshot_name(l.told.request(), q, c));
}

bool Node::stores(const Lane &l, int32_t q, int32_t step) const
{
	return l.run->cps.holds(q, step);
}

bool Node::read_back(const Lane &l, const Name &n) const
{
	return l.run->cps.holds(n.at, n.step) || l.run->cps.puts(n.at, n.step);
}

int32_t Node::packed(const Lane &l) const
{
	int32_t latest = NONE;
	for (const auto &[n, h] : l.run->snapshots.that_go())
		if (n.at == res.shard)
			latest = std::max(latest, n.step);
	return latest;
}

// the request's checkpoints its storage holds, as its record tells them: the completed one and the attempt's start first
// (a new attempt starts from them) with the one being completed (the coordinator completes it by what is said of it),
// then the latest; a step with every shard its storage holds of it, or not at all (LaneRecord::stored), so the steps
// that fit
void Node::told_stored(const Lane &l, LaneRecord &r) const
{
	for (const CheckpointId &c : l.run->cps.written())
		r.stored.emplace_back(c.shard, c.step);
	auto first = [&](const std::pair<int32_t, int32_t> &a) {
		return a.second == l.told.completed || a.second == l.told.attempt.start || a.second == l.told.completing;
	};
	std::sort(r.stored.begin(), r.stored.end(), [&](const auto &a, const auto &b) {
		return first(a) != first(b) ? first(a) : a.second != b.second ? a.second > b.second : a.first < b.first;
	});
	const size_t steps_most = (size_t)stored_steps_most(layout, l.terms), most = stored_most(layout, l.terms);
	size_t told = 0, steps = 0;	// of the first `steps` steps
	std::vector<int32_t> shards;	// ... the shards they name
	while (told < r.stored.size() && steps < steps_most) {
		size_t end = told;
		for (; end < r.stored.size() && r.stored[end].second == r.stored[told].second; end++)
			if (std::find(shards.begin(), shards.end(), r.stored[end].first) == shards.end())
				shards.push_back(r.stored[end].first);
		if (end > most || stored_bytes_of(shards.size(), steps + 1) > stored_room)
			break;
		told = end;
		steps++;
	}
	r.stored.resize(told);
}

// ---- the KV cache it takes

// The KV cache it is to take, on its shard: a node that holds the coordinator's role computes no step, so it has no
// place in the attempt and none to take (a checkpoint its storage holds it reads for who asks, and keeps none back as
// its own start). While it goes on by computing (Graph::goes_on: what its next step takes of the others is kept) it
// takes none: with a KV cache it computes from it, and with none it takes the attempt's start (TakeStart). Left behind,
// its shard's KV cache farther on (CatchUp: node_catch_up.cpp); with none to have, the start all the same
Node::KvCacheChoice Node::kv_cache_to_take(const Lane &l) const
{
	if (!on_shard())
		return {};
	const Work &work = l.run->work;
	const int32_t start = l.told.attempt.start;
	if (graph.goes_on(res.shard, work.attempt, work.kv.cache, l.told, l.terms.retention_steps))
		return { work.kv.cache != NONE ? NONE : start };
	if (const int32_t c = kv_cache_to_catch_up(l); c != NONE)
		return { c, true };
	return { work.kv.cache == NONE ? start : NONE };
}

// TakeStart, CatchUp: a step under way too (its values may be gone with the steps the low watermark is past); the compute
// side leaves it as it restores (ComputeSide::restore), and its answers are of the KV cache version before. One it
// lacks is read of its storage, or asked of the nodes that hold it or are to pack it (wants): but to catch up, only
// while it would come soon enough to go on from (worth_taking), which is judged here, once, of what is known by now
bool Node::take_kv_cache(Lane &l)
{
	Work &work = l.run->work;
	const KvCacheChoice t = work.kv.snapshotting ? KvCacheChoice{} : kv_cache_to_take(l);
	if (t.step == NONE)
		return false;
	if (t.step == EMPTY) {	// the empty KV cache: the compute side begins at position 0
		work.kv.cache = work.kv.since = EMPTY;
		return true;
	}
	const std::vector<char> *blob = snapshot_held(l, res.shard, t.step);
	if (!blob) {
		if (stores(l, res.shard, t.step)) {
			if (work.kv.reading == t.step)
				return false;
			work.kv.reading = t.step;
			store.checkpoint_read(CheckpointId{ l.k, l.told.admission, res.shard, t.step }, true);
			return true;
		}
		if (t.behind && !worth_taking(l, t.step)) {
			work.kv.too_late = true;
			return true;
		}
		return false;
	}
	const bool starts = work.kv.cache == NONE && t.step == l.told.attempt.start;
	work.kv = KvCache(++version_counter, t.step);
	cmp.restore(l.run->id, work.kv.version, l.run->steps.end(t.step), std::vector<char>(*blob));
	net.log(std::format("node {}: takes X({}, {}) {}", id, res.shard, t.step, starts ? "to start" : "to catch up"));
	return true;
}

// ---- packed, and put to its storage

// Save: its KV cache packed between two steps, one of a lane's at a time. A checkpoint step's, once it is no earlier
// than the completed one, for its storage (store_snapshots): while none of its shard waits for the storage or is being
// written there, so that the storage has room for it. And the step's a node of its shard asked for, while the node
// makes it by its own record (Graph::makes: it holds no other whole), the judgment its asker left the ask by. The two
// are two reasons: one does not keep the other from being packed, and a step that is both is packed once
bool Node::save(Lane &l)
{
	Run &run = *l.run;
	Work &work = run.work;
	if (work.kv.step || work.kv.snapshotting || work.kv.cache < 0)
		return false;
	const Name n = snapshot_name(l.told.request(), res.shard, work.kv.cache);
	if (run.snapshots.held(n) || read_back(l, n))
		return false;
	const auto to_put = [&](const auto &kv) { return kv.first.at == res.shard && checkpoint_to_store(l, res.shard, kv.first.step) && !read_back(l, kv.first); };
	bool pack = checkpoint_to_store(l, res.shard, n.step) &&
		    std::none_of(run.cps.putting().begin(), run.cps.putting().end(), [&](const CheckpointId &p) { return p.shard == res.shard; }) &&
		    std::none_of(run.snapshots.that_go().begin(), run.snapshots.that_go().end(), to_put);
	if (!pack && run.out.awaited.count(n)) {
		Self self;
		self.shard = res.shard;
		self.role = role();
		self.loaded = res.ready();
		LaneRecord rec = work_record(l);
		rec.packed = packed(l);
		pack = graph.makes(id, self, rec, l.told, l.terms.retention_steps, n);
	}
	if (!pack)
		return false;
	work.kv.snapshotting = true;
	cmp.snapshot(run.id, work.kv.version);
	return true;
}

void Node::snapshot_ready(const Ticket &of, std::vector<char> &&blob)
{
	Lane *l = lane_of(of, Of::kv_cache);
	if (!l || !l->run->work.kv.snapshotting)
		return;
	Run &run = *l->run;
	run.work.kv.snapshotting = false;
	const Name n = snapshot_name(l->told.request(), res.shard, run.work.kv.cache);
	run.snapshot_of = res.shard;
	run.snapshot_bytes = (uint32_t)blob.size();
	run.snapshots.put(n, std::move(blob), Values::Kept::asked, run.out.awaited.count(n) ? now : 0);	// (0: no one asked for it)
	settle();
}

// a snapshot it holds whole is written to its storage if it is of a checkpoint step no earlier than the completed one, of
// its shard, or of a shard it keeps copies of
bool Node::checkpoint_to_store(const Lane &l, int32_t q, int32_t c) const
{
	if (!l.run->req || !checkpoint_step(l.run->steps, l.terms.checkpoint_every, c) || c < l.told.completed)
		return false;
	if (on_shard() && q == res.shard)
		return true;
	const std::vector<int32_t> cs = keeps_copies_of(q) ? copied_steps(l) : std::vector<int32_t>{};
	return std::find(cs.begin(), cs.end(), c) != cs.end();
}

// The one way a checkpoint comes into its storage: whatever snapshot it holds whole (packed of its own KV cache, taken to
// start or to catch up, or a copy asked for) that is to be stored, once the storage has room for it
void Node::store_snapshots(Lane &l)
{
	Checkpoints &cps = l.run->cps;
	for (const auto &[n, h] : l.run->snapshots.that_go())
		if (checkpoint_to_store(l, n.at, n.step) && !read_back(l, n) && store.checkpoint_room(0, h.bytes().size()))
			cps.put(cps.id(n.at, n.step), std::vector<char>(h.bytes()), store);
}

void Node::checkpoint_written(const CheckpointId &c)
{
	if (Lane *l = lane_of(c))	// (of a run over meanwhile it was dropped with the run, and is no one's)
		l->run->cps.wrote(c);
	settle();
}

void Node::checkpoint_read_done(const CheckpointId &c, bool ok, std::vector<char> &&data)
{
	Lane *l = lane_of(c);
	if (!l)
		return;
	Run &run = *l->run;
	if (c.shard == res.shard && run.work.kv.reading == c.step)
		run.work.kv.reading = NONE;
	// (asked for by no one: its own to take, and no one's time on it)
	const Name n = snapshot_name(l->told.request(), c.shard, c.step);
	const Values::Held *h = run.snapshots.held(n);
	const auto job = run.out.jobs.find(n);
	if (ok)
		made_for(run.out, run.snapshots, n, std::move(data), h ? h->used : job != run.out.jobs.end() ? job->second.used : 0);
	else {
		run.cps.unreadable(c, store);
		not_made_for(run.out, run.snapshots, n, nullptr);
	}
	settle();
}

// A snapshot it holds whole stays while it is for something, each reason read of its state as it is (none is noted with
// the snapshot but when it was last asked for), so that it holds one of each kind at most (protocol/memory.h): one to be
// put to its storage, until it is put; the one it is to take, until it has; one others ask it for, a timeout after it
// was last asked for. Of those, one its storage holds too (or is writing) is read again when asked for, so it reads one
// for others at a time (serve_made), and while another waits to be read the one held goes once no one has asked for
// it for a few times what an answer takes. One its storage does not hold is its shard's KV cache as a node packed it for
// one left behind: kept on to give while the node goes on itself (left behind too, it is about to take one, and makes
// room for it)
bool Node::snapshot_needed(const Lane &l, const Name &n, const Values::Held &s) const
{
	const bool back = read_back(l, n);
	if (checkpoint_to_store(l, n.at, n.step) && !back)
		return true;
	if (n.at == res.shard && kv_cache_to_take(l).step == n.step)
		return true;
	if (s.used == 0)
		return false;
	if (!back) {
		const Work &work = l.run->work;
		return on_shard() && n.at == res.shard && res.ready() && work.attempt == l.told.attempt &&
		       graph.goes_on(res.shard, work.attempt, work.kv.cache, l.told, l.terms.retention_steps) && now - s.used <= peers.ev.timeout;
	}
	const bool another_waits = std::any_of(l.run->out.jobs.begin(), l.run->out.jobs.end(), [&](const auto &kv) {
		return kv.first.kind == Kind::snapshot && !kv.second.making;
	});
	return now - s.used <= (another_waits ? times.quiet_after(terms.link) : peers.ev.timeout);
}

// How fast the low watermark moves, as the lane is told it: at each poll period; of the attempt it is told, anew from
// the next
void Node::pace(Lane &l)
{
	Run::Pace &p = l.run->pace;
	if (p.from == NONE || p.attempt != l.told.attempt) {
		p = Run::Pace{ l.told.attempt, l.told.watermark, 0, -1 };
		return;
	}
	if (++p.periods < Timing::pace_periods)
		return;
	p.steps = l.told.watermark - p.from;
	p.from = l.told.watermark;
	p.periods = 0;
}

// ---- a shard's checkpoints kept off it

bool Node::keeps_copies_of(int32_t q) const
{
	return terms.checkpoint_copies && layout.keeps_copies(id, role_.has_value(), res.shard, q);
}

// the checkpoint steps it keeps a copy of: the completed one, from which a new attempt starts; and the one being
// completed, which the coordinator names and every such node copies (Told::completing), the same until it is completed
std::vector<int32_t> Node::copied_steps(const Lane &l) const
{
	std::vector<int32_t> out;
	const Told &t = l.told;
	if (!l.run || !l.run->req)
		return out;
	if (t.completed >= 0)
		out.push_back(t.completed);
	if (t.completing > t.completed)
		out.push_back(t.completing);
	return out;
}

// the first of them its storage has not been given; none while it holds one that waits for its storage (one at a time, in
// its memory too)
void Node::want_copies(const Lane &l, std::vector<Want> &out) const
{
	if (!terms.checkpoint_copies || id >= (int)layout.stores.size())
		return;
	for (int32_t q : layout.stores[(size_t)id])
		if (keeps_copies_of(q))
			for (int32_t c : copied_steps(l)) {
				if (stores(l, q, c) || l.run->cps.puts(q, c))
					continue;
				if (!snapshot_held(l, q, c))
					out.push_back(Want{ snapshot_name(l.told.request(), q, c) });
				return;
			}
}

}	// namespace protocol
