// Checkpoints, the node's side (docs/protocol.md, "Checkpoints"): a request recomputed starts again from a step every
// shard has a checkpoint of (the completed checkpoint), not from the empty KV cache. The coordinator's side (Locations,
// The completed checkpoint, The start) is in coordinator.cpp. Here too: the KV cache a node of the shard gives one that
// lacks it or is behind it (KV cache transfer: KvCacheTransfer; BulkPulling::ask_kv_cache, PullServing::kv_cache_ask_msg,
// give_snapshot), which goes as a checkpoint goes. The KV cache chain's rules are KvCacheChain's (kv_cache_chain.h);
// here the core takes their events in order.
#include "protocol/node/node.h"

#include <algorithm>
#include <optional>

#include "protocol/node/delivery/pushing_nodes.h"


namespace protocol {

// ---- In flight

// Read: sent to each node that pulled it meanwhile, the pieces it wants, the way its pull came (as an answer given at
// once: through the node that passed the pull on), a pushing node's copy (Where), and started from if it is still the
// one this node would start from. One that could not be read, or that is not whole, is forgotten (a pull of it is then
// told it is not here): kept, it would be started from and pulled again and again, and the node's record would say it
// can progress all along.
void Node::checkpoint_read_done(uint64_t t, uint32_t request_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	const auto r = checkpoints_.reading().find({ request_id, q, step });
	const bool to_start = r != checkpoints_.reading().end() && r->second.start;
	const std::optional<StoredCheckpoints::Reading> rd = checkpoints_.read_done(request_id, q, step, ok, data);
	auto it = requests_.find(request_id);
	if (it == requests_.end())
		return;
	NodeRequest &c = it->second;
	if (!rd) {
		if (to_start)
			advance(c);
		return;
	}
	if (!rd->to.empty() || !rd->push.empty()) {
		const ValueName n{ v_checkpoint, 0, q, step };
		transport_.up.hold_given(c.id, n, std::make_shared<const std::vector<char>>(data));
		const MsgHeader h = transport_.msg(MsgKind::checkpoint, c.id, c.attempt, c.coordinators.age(now)).h;
		for (const auto &[k, ws] : rd->to)
			for (const PullItem &w : ws)
				pull_serving.answer_checkpoint(h, q, step, k, data, w);
		for (int x : rd->push)
			pushing_.push_copy(c, n, x, data);
		transport_.pace();
	}
	if (rd->start && q == assignment_.shard() && assignment_.context().ready) {
		const KvCacheSource::Source b = start_source(c, checkpoints_.of(c.id), assignment_.context());
		if (b.own && b.step == step && restore_checkpoint(c, step, data, -1))
			return;
	}
	if (rd->start)
		advance(c);
}

// ---- Where

void Node::checkpoint_written(uint64_t t, uint32_t request_id, int32_t q, int32_t step)
{
	clock_.event_at(t);
	checkpoints_.written(request_id, q, step);
}

// The snapshot for a checkpoint is in: kept here, and sent by the shard's pushing node of its output (Pushing) to the nodes
// off the shard that store it by the layout (each its own copy, the storage takes the checkpoint itself), in pieces,
// behind everything else this node sends (In flight), the copies in the order begun (Pushing::push_copies)
void Node::checkpoint_ready(NodeRequest &c, std::vector<char> &&blob)
{
	const int32_t step = c.kv_cache.done();
	// a node's copy of a checkpoint is the first it keeps: one taken again of the step (its KV cache taken at an
	// earlier one and the step computed again) goes, as it would at the storage, so that the pieces it gives of its
	// copy are all of one (v_checkpoint: what is missing is pulled of the same node)
	if (checkpoints_.has(c.id, assignment_.shard(), step))
		return;
	std::vector<char> data = pack_snapshot(kv_cache_chain_.kv_cache_of(c, std::move(blob)));
	const bool pushes = set.pushing_nodes > 0 && pushes_here(c, id, true, assignment_.context());
	const std::pair<uint32_t, ValueName> b{ c.id, ValueName{ v_checkpoint, 0, assignment_.shard(), step } };
	if (pushes)	// its bytes for a copy begun now and the pieces its taker asks
		transport_.up.hold_given(b.first, b.second, std::make_shared<const std::vector<char>>(data));
	if (checkpoints_.save(c.id, assignment_.shard(), step, std::move(data)))
		log.transition("Save", c.id, c.attempt, "shard={} step={} from={}", assignment_.shard(), step, id);
	if (!pushes)
		return;
	pushing_.push_copies(c);
	if (!c.replication.copying(step))
		transport_.up.forget(b.first, b.second);	// read again when its turn comes
}

// A checkpoint came, or a piece of one: pushed to this node as a storage location of the shard, or the answer to its pull. Kept
// when the request keeps its step (the storage takes its data); started from when it is the start this node pulls. Its
// pieces are put together as a value's are (piece_in), of one node's copy: how a KV cache is packed is the compute side's,
// and two nodes' copies may differ in it. What is missing of it is pulled from that node (BulkPulling::review_pieces).
// A copy only kept is taken only if the storage has room for it (copy_room): else what comes of it goes, and none of it
// is asked for.
void Node::checkpoint_msg(NodeRequest &c, Msg &m, const ReturnPath &from)
{
	const ValueName got = bulk_header(m.h).name;
	const int32_t q = got.at, step = got.step;
	if (got.slice || q < 0 || q >= layout.S || step < 0)
		return;
	const ValueName n{ v_checkpoint, 0, q, step };
	const bool restore =
		fetching(c, checkpoints_.of(c.id), assignment_.context()) && q == assignment_.shard() && step == attempt_start(c.attempt);
	const bool keep = kv_cache_chain_.retains_checkpoint(c, q, step);
	if (!restore && !keep) {	// what came of it goes
		c.values.drop_incoming(n);
		return;
	}
	if (!restore && m.h.part && !c.values.incoming(n) && !copy_room(m)) {
		counts_.copies_refused += (m.h.part & 0xffff) == 0;
		return;
	}
	if (!pulling_.piece_in(c, n, m, from, requests_))
		return;
	log.transition("Take", c.id, c.attempt, "value={} from={}", trace_name(n), m.h.src);
	if (keep && (restore ? checkpoints_.save(c.id, q, step, m.data) : checkpoints_.save(c.id, q, step, std::move(m.data))))
		log.transition("Save", c.id, c.attempt, "shard={} step={} from={}", q, step, m.h.src);
	if (restore)
		restore_checkpoint(c, step, m.data, m.h.src);
}

// The storage has room for the copy of which piece m came first: after what waits to be written and the copies coming
// to this node, each of its pieces' count of the most a piece holds (protocol/io.h: what the storage's cap holds)
bool Node::copy_room(const Msg &m) const
{
	const size_t most = (size_t)link.datagram_max;
	size_t incoming = 0;
	for (const auto &[r, c] : requests_)
		for (const auto &[n, v] : c.values.all_incoming())
			if (n.kind == v_checkpoint)
				incoming += (size_t)v.count * most;
	return store.checkpoint_room(incoming, (size_t)(m.h.part >> 16) * most);
}

// The request's KV cache is the checkpoint's, its own (from < 0) or one node `from` sent, which it keeps (Where).
// False: it is not one (its own is forgotten then, as one not read whole is)
bool Node::restore_checkpoint(NodeRequest &c, int32_t step, const std::vector<char> &data, int from)
{
	std::optional<Snapshot> s = kv_cache_chain_.restore(c, step, data, from);
	if (!s)
		return false;
	take_kv_cache(c, step, std::move(*s));
	return true;
}

// The KV cache goes: the snapshot being taken of it comes to nothing (Where, KV cache transfer), and nobody who asked
// for it is given it
void Node::snapshot_dropped(NodeRequest &c)
{
	c.kv_cache.snapshot_ends();
	c.kv_cache.checkpoint_snapshot_ends();
	c.transfer.asks_end();
}

void Node::snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t n_past,
			  std::vector<char> &&blob)
{
	clock_.event_at(t);
	NodeRequest *cp = request_of_kv_cache(load_epoch, request_id, kv_cache_version);
	if (!cp)
		return;
	NodeRequest &c = *cp;
	c.kv_cache.snapshot_ends();
	const bool now_ = c.kv_cache.can_progress(assignment_.ready(), c.wait) && n_past == c.kv_cache.n_past() && !c.computing.on(), transfer = now_ && !c.transfer.asked_by().empty();
	if (c.kv_cache.checkpoint_snapshot_step() == c.kv_cache.done() && now_) {	// the checkpoint (a copy only if a snapshot is asked too)
		log.transition("Snapshot", c.id, c.attempt, "step={} for=checkpoint", c.kv_cache.done());
		checkpoint_ready(c, transfer ? std::vector<char>(blob) : std::move(blob));
	}
	c.kv_cache.checkpoint_snapshot_ends();
	if (transfer) {	// Z(q, i), to each node that asked
		log.transition("Snapshot", c.id, c.attempt, "step={} for=transfer", c.kv_cache.done());
		pull_serving.give_snapshot(c, pack_snapshot(kv_cache_chain_.kv_cache_of(c, std::move(blob))));
	}
	c.transfer.asks_end();
	advance(c);
}

// A KV cache of this node's shard given to it, Z(q, d), or a piece of it, or word that it is in flight (no data):
// put together of the giver's copy, the rest asked of the giver at this node's pace (BulkPulling::ask_pieces, review_pieces);
// whole, taken if it still would be (takes_kv_cache)
void Node::kv_cache_msg(NodeRequest &c, Msg &m, const ReturnPath &from)
{
	const uint64_t now = clock_.now();
	const BulkHeader b = bulk_header(m.h);
	const ValueName &n = b.name;
	const int32_t d = n.step;
	if (n.kind != v_kv_cache || n.at != assignment_.shard() || m.h.attempt != c.attempt || !layout.is_node(m.h.src))
		return;
	if (!takes_kv_cache(c, d, assignment_.context())) {	// what came of it goes
		c.values.drop_incoming(n);
		return;
	}
	if (m.data.empty() && !m.h.part) {	// in flight from m.h.src, until then (and missing_timeout_ms after)
		c.transfer.in_flight(m.h.src, d, now + (uint64_t)std::max<int64_t>(b.in_flight_ms, 0) * 1000000 + ms_ns(set.missing_timeout_ms));
		return;
	}
	if (!pulling_.piece_in(c, n, m, from, requests_))
		return;
	Snapshot s;
	if (!unpack_snapshot(m.data, s))
		return;
	log.logf("request {}: takes node {}'s KV cache at step {} (had {})", c.id, m.h.src, d,
	     !c.kv_cache.held() ? "none" : c.wait.lost() ? "one it could not progress from" : "one less far");
	log.transition("Take", c.id, c.attempt, "value={} from={}", trace_name(n), m.h.src);
	log.transition("CatchUp", c.id, c.attempt, "step={} from={}", d, m.h.src);
	take_kv_cache(c, d, std::move(s));
}

// The KV cache after step `step` replaces the KV cache this node had of the request (the values it holds stay: they are of no
// KV cache); the compute side is given its blob; once it is in place, the node begins to catch up, and its record, told at
// once (lag_begins), says what it holds now: the KV cache, no wait at a lost value, no KV cache coming; and the steps after it
// go on
void Node::take_kv_cache(NodeRequest &c, int32_t step, Snapshot &&s)
{
	wait_ends(c);
	computing_.kv_cache_taken(c, step, s.n_past);	// the head's rows being computed, forgotten too: given again (head_next)
	snapshot_dropped(c);
	c.transfer.transfer_ends();
	computing_.shape_in(c, s.M, s.last);
	cmp.restore(c.id, c.kv_cache.version(), c.kv_cache.n_past(), std::move(s.blob));
	drop_values(c);
	lag_begins(c);
	computing_.head_next(c);
	advance(c);
}

}	// namespace protocol
