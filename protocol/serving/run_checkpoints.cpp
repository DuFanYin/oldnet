// A run's snapshots on a node: X(q, i), shard q's KV cache after step i, packed. One is a value as any other, asked for
// and given by its name, which is the node's to do; what is its own is here, from when one comes to be held whole
// until it is for nothing. The node packs its KV cache between two steps (save): at a checkpoint's step, for its
// storage, and at whatever step a node of its shard asked for. One held whole is put to its storage if it is a
// checkpoint to keep there (store_snapshots), restored if it is the KV cache the node is to take (take_kv_cache), given
// to who asks, and dropped once none of these holds (snapshot_needed). The checkpoints in its storage are the run's list
// (Checkpoints), read again when one is to be taken or is asked for.
//
// A shard's checkpoints are kept off it too (Terms::checkpoint_copies, the group's): a node whose storage the layout
// has hold a shard's weights, and that is not on that shard, keeps the shard's checkpoints (Layout::keeps_copies). They
// are the nodes the coordinator gives the shard to once its own are gone (Coordinator::assign), so the attempt's start is in
// their storage already, and a new attempt starts from the completed checkpoint though every node of a shard is lost at
// once. Such a node asks for them itself, one at a time; the coordinator names the checkpoint being completed and
// completes it only once such a copy of every shard is stored (View::checkpoints, Coordinator::decide_on).
//
// The other file of a lane's run (protocol/serving/run.h): the same state, the half that says how its KV cache comes
// and goes.
#include "protocol/serving/run.h"

#include <algorithm>
#include <cmath>
#include <format>

#include "protocol/base/bytes.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// ---- what it holds, and says it holds

const std::vector<char> *Lane::snapshot_held(int32_t q, int32_t c) const
{
	return run->snapshots.get(snapshot_name(told.request(), q, c));
}

bool Lane::stores(int32_t q, int32_t step) const
{
	return run->cps.holds(q, step);
}

bool Lane::read_back(const Name &n) const
{
	return run->cps.holds(n.at, n.step) || run->cps.puts(n.at, n.step);
}

int32_t Lane::packed() const
{
	int32_t latest = NONE;
	for (const auto &[n, h] : run->snapshots.that_go())
		if (n.at == host.res.shard)
			latest = std::max(latest, n.step);
	return latest;
}

// the request's checkpoints its storage holds, as its record tells them: the completed one and the attempt's start first
// (a new attempt starts from them) with the one being completed (the coordinator completes it by what is said of it),
// then the latest; a step with every shard its storage holds of it, or not at all (LaneRecord::stored), so the steps
// that fit
void Lane::told_stored(LaneRecord &r) const
{
	for (const CheckpointId &c : run->cps.written())
		r.stored.emplace_back(c.shard, c.step);
	auto first = [&](const std::pair<int32_t, int32_t> &a) {
		return a.second == told.completed || a.second == told.attempt.start || a.second == told.completing;
	};
	std::sort(r.stored.begin(), r.stored.end(), [&](const auto &a, const auto &b) {
		return first(a) != first(b) ? first(a) : a.second != b.second ? a.second > b.second : a.first < b.first;
	});
	const size_t steps_most = (size_t)stored_steps_most(host.layout, terms), most = stored_most(host.layout, terms);
	const size_t room = stored_room - storage_bytes(host.res.said());
	size_t told = 0, steps = 0;	// of the first `steps` steps
	std::vector<int32_t> shards;	// ... the shards they name
	while (told < r.stored.size() && steps < steps_most) {
		size_t end = told;
		for (; end < r.stored.size() && r.stored[end].second == r.stored[told].second; end++)
			if (std::find(shards.begin(), shards.end(), r.stored[end].first) == shards.end())
				shards.push_back(r.stored[end].first);
		if (end > most || stored_bytes_of(shards.size(), steps + 1) > room)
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
// takes none: with a KV cache it computes from it, and with none it takes the attempt's start (TakeStart). Left behind
// with a KV cache it takes none; with none, the start all the same
Lane::KvCacheChoice Lane::kv_cache_to_take(const Outside &o) const
{
	if (!on_shard(o))
		return {};
	const Work &work = run->work;
	const int32_t start = told.attempt.start;
	if (goes_on())
		return { work.kv.cache != NONE ? NONE : start };
	return { work.kv.cache == NONE ? start : NONE };
}

// TakeStart: a step under way too (its values may be gone with the steps the low watermark is past); the compute
// side leaves it as it restores (ComputeSide::restore), and its answers are of the KV cache version before. One it
// lacks is read of its storage, or asked of the nodes that hold it or are to pack it (wants)
bool Lane::take_kv_cache(const Outside &o)
{
	Work &work = run->work;
	const KvCacheChoice t = work.kv.snapshotting ? KvCacheChoice{} : kv_cache_to_take(o);
	if (t.step == NONE)
		return false;
	if (t.step == EMPTY) {	// the empty KV cache: the compute side begins at position 0
		work.kv.cache = work.kv.since = EMPTY;
		return true;
	}
	const std::vector<char> *blob = snapshot_held(host.res.shard, t.step);
	if (!blob) {
		if (stores(host.res.shard, t.step)) {
			if (work.kv.reading == t.step)
				return false;
			work.kv.reading = t.step;
			host.store.checkpoint_read(CheckpointId{ k, told.admission, host.res.shard, t.step }, true);
			return true;
		}
		return false;
	}
	std::vector<char> bytes(*blob);
	take_tokens(t.step, bytes);
	work.kv = KvCache(++host.version_counter, t.step);
	host.cmp.restore(run->id, work.kv.version, run->steps.end(t.step), std::move(bytes));
	host.net.log(std::format("node {}: takes X({}, {}) {}", host.id, host.res.shard, t.step, "to start"));
	return true;
}

// The last stage's snapshot after step c carries, after the KV cache's bytes, the token of every step from the prompt's
// last to c: that stage has made the step's token when its KV cache is after the step. So a node of the last stage holds
// the token of every step its KV cache is after, whether it computed the step or took the KV cache, and an attempt that
// starts from a checkpoint finds with it the tokens its first steps take (stage 0's input, the rows of the tables): no
// one who was there before is needed for them, nor the requester
size_t Lane::tokens_with(int32_t c) const
{
	return stage() == host.graph.LAST() ? (size_t)std::max(0, c - (run->steps.M() - 1) + 1) : 0;
}

void Lane::take_tokens(int32_t c, std::vector<char> &bytes)
{
	const size_t n = std::min(tokens_with(c), bytes.size() / 4), kv = bytes.size() - 4 * n;
	for (size_t k = 0; k < n; k++)
		if (const int32_t i = run->steps.M() - 1 + (int32_t)k; !run->tokens.count(i))
			put(token_name(told.request(), i), std::vector<char>(bytes.begin() + (long)(kv + 4 * k), bytes.begin() + (long)(kv + 4 * k + 4)));
	bytes.resize(kv);
}

// ---- packed, and put to its storage

// Save: its KV cache packed between two steps, one of a lane's at a time. A checkpoint step's, once it is no earlier
// than the completed one, for its storage (store_snapshots): while none of its shard waits for the storage or is being
// written there, so that the storage has room for it. And the step's a node of its shard asked for, while the node
// makes it by its own record (Graph::makes: it holds no other whole), the judgment its asker left the ask by. The two
// are two reasons: one does not keep the other from being packed, and a step that is both is packed once
bool Lane::save(const Outside &o)
{
	Run &run = *this->run;
	Work &work = run.work;
	if (work.kv.step || work.kv.snapshotting || work.kv.cache < 0)
		return false;
	const Name n = snapshot_name(told.request(), host.res.shard, work.kv.cache);
	if (run.snapshots.held(n) || read_back(n))
		return false;
	const auto to_put = [&](const auto &kv) { return kv.first.at == host.res.shard && checkpoint_to_store(o, host.res.shard, kv.first.step) && !read_back(kv.first); };
	bool pack = checkpoint_to_store(o, host.res.shard, n.step) &&
		    std::none_of(run.cps.putting().begin(), run.cps.putting().end(), [&](const CheckpointId &p) { return p.shard == host.res.shard; }) &&
		    std::none_of(run.snapshots.that_go().begin(), run.snapshots.that_go().end(), to_put);
	if (!pack && o.kv_cache_asked) {
		Self self;
		self.shard = host.res.shard;
		self.role = o.role;
		self.loaded = host.res.ready();
		LaneRecord rec = work_record();
		rec.packed = packed();
		pack = host.graph.makes(host.id, self, rec, told, terms.retention_steps, n);
	}
	if (!pack)
		return false;
	work.kv.snapshotting = true;
	host.cmp.snapshot(run.id, work.kv.version);
	return true;
}

// the compute side's answer: its KV cache, packed; taken by a lane that packs still (KvCache::snapshotting)
bool Lane::snapshot_ready(const Outside &o, std::vector<char> &&blob)
{
	Run &run = *this->run;
	if (!run.work.kv.snapshotting)
		return false;
	run.work.kv.snapshotting = false;
	const Name n = snapshot_name(told.request(), host.res.shard, run.work.kv.cache);
	for (size_t k = 0; k < tokens_with(n.step); k++)	// (take_tokens)
		put_int(blob, run.tokens.at(run.steps.M() - 1 + (int32_t)k));
	run.snapshots.put(n, std::move(blob), Values::Kept::asked, o.kv_cache_asked ? o.now : 0);	// (0: no one asked for it)
	return true;
}

// a snapshot it holds whole is written to its storage if it is of a checkpoint step no earlier than the completed one, of
// its shard, or of a shard it keeps copies of
bool Lane::checkpoint_to_store(const Outside &o, int32_t q, int32_t c) const
{
	if (!run->req || !checkpoint_step(run->steps, terms.checkpoint_every, c) || c < told.completed)
		return false;
	if (on_shard(o) && q == host.res.shard)
		return true;
	const std::vector<int32_t> cs = keeps_copies_of(o, q) ? copied_steps() : std::vector<int32_t>{};
	return std::find(cs.begin(), cs.end(), c) != cs.end();
}

// The one way a checkpoint comes into its storage: whatever snapshot it holds whole (packed of its own KV cache, taken to
// start, or a copy asked for) that is to be stored, once the storage has room for it
void Lane::store_snapshots(const Outside &o)
{
	Checkpoints &cps = run->cps;
	for (const auto &[n, h] : run->snapshots.that_go())
		if (checkpoint_to_store(o, n.at, n.step) && !read_back(n) && host.store.checkpoint_room(0, h.bytes().size()))
			cps.put(cps.id(n.at, n.step), std::vector<char>(h.bytes()), host.store);
}

// the storage's answer to a checkpoint's read: the one it read to take is read no more; one that could not be read is
// no checkpoint. The bytes are a snapshot it holds from here, which is for who keeps what the node reads for others to
// put (it may have been read for one that asked)
void Lane::checkpoint_read_done(const CheckpointId &c, bool ok)
{
	if (c.shard == host.res.shard && run->work.kv.reading == c.step)
		run->work.kv.reading = NONE;
	if (!ok)
		run->cps.unreadable(c, host.store);
}

// A snapshot it holds whole stays while it is for something, each reason read of its state as it is (none is noted with
// the snapshot but when it was last asked for), so that it holds one of each kind at most (checkpoints_held_most): one to be
// put to its storage, until it is put; the one it is to take, until it has; one others ask it for, a timeout after it
// was last asked for. Of those, one its storage holds too (or is writing) is read again when asked for, so it reads one
// for others at a time (RunExchange::make), and while another waits to be read the one held goes once no one has asked for
// it for a few times what an answer takes. One its storage does not hold is its shard's KV cache as a node packed it for
// one left behind: kept on to give while the node goes on itself (left behind too, it is about to take one, and makes
// room for it)
bool Lane::snapshot_needed(const Outside &o, const Name &n, const Values::Held &s) const
{
	const bool back = read_back(n);
	if (checkpoint_to_store(o, n.at, n.step) && !back)
		return true;
	if (n.at == host.res.shard && kv_cache_to_take(o).step == n.step)
		return true;
	if (s.used == 0)
		return false;
	if (!back) {
		const Work &work = run->work;
		return on_shard(o) && n.at == host.res.shard && host.res.ready() && work.attempt == told.attempt &&
		       goes_on() && o.now - s.used <= host.times.timeout;
	}
	return o.now - s.used <= (o.checkpoint_waits ? host.times.quiet_after(host.terms.link) : host.times.timeout);
}

// ---- a shard's checkpoints kept off it

bool Lane::keeps_copies_of(const Outside &o, int32_t q) const
{
	return host.terms.checkpoint_copies && host.layout.keeps_copies(host.id, o.role, host.res.shard, q);
}

// the checkpoint steps it keeps a copy of: the completed one, from which a new attempt starts; and the one being
// completed, which the coordinator names and every such node copies (Told::completing), the same until it is completed
std::vector<int32_t> Lane::copied_steps() const
{
	std::vector<int32_t> out;
	const Told &t = told;
	if (!run || !run->req)
		return out;
	if (t.completed >= 0)
		out.push_back(t.completed);
	if (t.completing > t.completed)
		out.push_back(t.completing);
	return out;
}

// the first of them its storage has not been given; none while it holds one that waits for its storage (one at a time, in
// its memory too)
std::optional<Name> Lane::copy_wanted(const Outside &o) const
{
	if (!host.terms.checkpoint_copies || host.id >= (int)host.layout.stores.size())
		return std::nullopt;
	for (int32_t q : host.layout.stores[(size_t)host.id])
		if (keeps_copies_of(o, q))
			for (int32_t c : copied_steps()) {
				if (stores(q, c) || run->cps.puts(q, c))
					continue;
				if (!snapshot_held(q, c))
					return snapshot_name(told.request(), q, c);
				return std::nullopt;
			}
	return std::nullopt;
}

}	// namespace protocol
