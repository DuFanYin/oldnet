// Checkpoints, the node's side (docs/protocol.md, "Checkpoints"): a request recomputed starts again from a step every
// shard has a checkpoint of (the completed checkpoint), not from the empty KV cache. The coordinator's side (Locations,
// The completed checkpoint, The start) is in coordinator.cpp. Here too: the KV cache a node of the shard gives one that
// lacks it or is behind it (KV cache transfer: KvCacheTransfer; BulkPulling::ask_kv_cache, PullServing::kv_cache_ask_msg,
// give_snapshot), which goes as a checkpoint goes. The KV cache chain's rules are KvCacheChain's (kv_cache_chain.h);
// here the core takes their events in order.
#include "protocol/node/node.h"

#include <algorithm>
#include <optional>


namespace protocol {

// ---- In flight

// Read: sent to each node that pulled it meanwhile, the pieces it wants, the way its pull came (as an answer given at
// once: through the node that passed the pull on), this node's copies (Where), and started from if it is still the
// one this node would start from. One that could not be read, or that is not whole, is forgotten (a pull of it is then
// told it is not here): kept, it would be started from and pulled again and again, and the node's record would say it
// can progress all along.
void Node::checkpoint_read_done(uint64_t t, uint32_t request_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data)
{
	const Event e(*this, t);
	const auto r = checkpoints_.reading().find({ request_id, q, step });
	const bool to_start = r != checkpoints_.reading().end() && r->second.start;
	const std::optional<StoredCheckpoints::Reading> rd = checkpoints_.read_done(request_id, q, step, ok, data);
	auto it = requests_.find(request_id);
	if (it == requests_.end())
		return;
	RequestDelivery &d = it->second;
	NodeRequest &c = d.request;
	if (!rd) {
		if (to_start)
			schedule(d);
		return;
	}
	if (!rd->to.empty() || !rd->push.empty()) {	// its bytes held on the link up for the pieces pulled again
		const ValueName n{ v_checkpoint, 0, q, step };
		transport.up.hold_given(c.id(), n, std::make_shared<const std::vector<char>>(data));
		giving.checkpoint_read(c, n, data, rd->to);
		for (int x : rd->push)
			CheckpointCopies(checkpoint_copies, d).send_one(n, x, data);
	}
	if (rd->start && q == assignment_.shard() && assignment_.context().ready) {
		const KvCacheSource::Source b = start_source(c, checkpoints_.of(c.id()), assignment_.context());
		if (b.own && b.step == step && kv_cache_chain.take_start_from(c, step, data, -1)) {
			kv_cache_taken(d);
			computing.head_next(c);
			schedule(d);
			return;
		}
	}
	if (rd->start)
		schedule(d);
}

// ---- Where

void Node::checkpoint_written(uint64_t t, uint32_t request_id, int32_t q, int32_t step)
{
	const Event e(*this, t);
	checkpoints_.written(request_id, q, step);
}

// The snapshot for a checkpoint is in: kept here, and sent by the shard's node that sends its copies (CheckpointCopies) to
// the nodes off the shard that store it by the layout (each its own copy, the storage takes the checkpoint itself), in
// pieces, behind everything else this node sends (In flight), the copies in the order begun (CheckpointCopies::send)
void Node::checkpoint_ready(RequestDelivery &d, std::vector<char> &&blob)
{
	NodeRequest &c = d.request;
	const int32_t step = c.kv_cache().done();
	// a node's copy of a checkpoint is the first it keeps: one taken again of the step (its KV cache taken at an
	// earlier one and the step computed again) goes, as it would at the storage, so that the pieces it gives of its
	// copy are all of one (v_checkpoint: what is missing is pulled of the same node)
	if (checkpoints_.has(c.id(), assignment_.shard(), step))
		return;
	std::vector<char> data = pack_snapshot(kv_cache_chain.kv_cache_of(c, std::move(blob)));
	const ValueName n{ v_checkpoint, 0, assignment_.shard(), step };
	const bool copies = CheckpointCopies(checkpoint_copies, d).hold(n, data);	// its bytes for a copy begun now and the pieces its taker asks
	kv_cache_chain.save(c, assignment_.shard(), step, std::move(data), id);
	if (copies)
		CheckpointCopies(checkpoint_copies, d).saved(n);
}

// A checkpoint came, or a piece of one: pushed to this node as a storage location of the shard, or the answer to its pull. Kept
// when the request keeps its step (the storage takes its data); started from when it is the start this node pulls. Its
// pieces are put together as a value's are (piece_in), of one node's copy: how a KV cache is packed is the compute side's,
// and two nodes' copies may differ in it. What is missing of it is pulled from that node (BulkPulling::review_pieces).
// A copy only kept is taken only if the storage has room for it (Policies::copy_room): else what comes of it goes, and none of it
// is asked for.
void Node::checkpoint_msg(RequestDelivery &d, Msg &m, const ReturnPath &from)
{
	NodeRequest &c = d.request;
	const ValueName got = bulk_header(m.h).name;
	const int32_t q = got.at, step = got.step;
	if (got.slice || q < 0 || q >= layout.S || step < 0)
		return;
	const ValueName n{ v_checkpoint, 0, q, step };
	const bool restore =
		fetching(c, checkpoints_.of(c.id()), assignment_.context()) && q == assignment_.shard() && step == attempt_start(c.attempt());
	const bool keep = retains_checkpoint(c, checkpoints_, q, step);
	if (NotGiven none; restore && decode(m, none)) {	// it gives as many as it may now: an answer; another node is asked
		d.asked.answered(m.h.src, clock_.now());
		if (none.why == giving_most)
			d.asked.giving_most(m.h.src, clock_.now() + ms_ns(set.poll_ms));
		return;
	}
	if (!restore && !keep) {	// what came of it goes
		d.receiving.drop_incoming(n);
		return;
	}
	if (!restore && m.h.part && !d.receiving.incoming(n) && !policies_.copy_room(m)) {
		counts_.copies_refused += (m.h.part & 0xffff) == 0;
		return;
	}
	const Pulling::PieceIn in = Pulling(pulling, d).piece_in(n, m, from);
	bulk_pacing.piece(in.bulk, requests_);
	if (!in.whole)
		return;
	if (kv_cache_chain.checkpoint_in(c, n, std::move(m.data), m.h.src, keep, restore)) {
		kv_cache_taken(d);
		computing.head_next(c);
		schedule(d);
	}
}

void Node::snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t request_id, uint32_t kv_cache_version, int32_t n_past,
			  std::vector<char> &&blob)
{
	const Event e(*this, t);
	RequestDelivery *cp = request_of_kv_cache(load_epoch, request_id, kv_cache_version);
	if (!cp)
		return;
	RequestDelivery &d = *cp;
	NodeRequest &c = d.request;
	const KvCacheChain::SnapshotFor f = kv_cache_chain.snapshot_in(c, n_past, !d.transfer.asked_by().empty());
	if (f.checkpoint)	// the checkpoint (a copy only if a snapshot is asked too)
		checkpoint_ready(d, f.transfer ? std::vector<char>(blob) : std::move(blob));
	if (f.transfer)	// Z(q, i), to each node that asked
		PullServing(pull_serving, d).give_snapshot(kv_cache_chain.snapshot_for_transfer(c, std::move(blob)));
	d.transfer.giving_ends();
	schedule(d);
}

// A KV cache of this node's shard given to it, Z(q, d), or a piece of it, or word that it is in flight (no data):
// put together of the giver's copy, the rest asked of the giver at this node's pace (BulkPacing::ask_pieces, review_pieces);
// whole, taken if it still would be (takes_kv_cache)
void Node::kv_cache_msg(RequestDelivery &d, Msg &m, const ReturnPath &from)
{
	NodeRequest &c = d.request;
	const uint64_t now = clock_.now();
	const BulkHeader b = bulk_header(m.h);
	const ValueName &n = b.name;
	const int32_t step = n.step;
	if (n.kind != v_kv_cache || n.at != assignment_.shard() || m.h.attempt != c.attempt() || !layout.is_node(m.h.src))
		return;
	if (!takes_kv_cache(c, step, assignment_.context())) {	// what came of it goes
		d.receiving.drop_incoming(n);
		return;
	}
	if (m.data.empty() && !m.h.part) {	// in flight from m.h.src, until then (and missing_timeout_ms after)
		d.transfer.told_in_flight(m.h.src, step, now + (uint64_t)std::max<int64_t>(b.in_flight_ms, 0) * 1000000 + ms_ns(set.missing_timeout_ms));
		return;
	}
	const Pulling::PieceIn in = Pulling(pulling, d).piece_in(n, m, from);
	bulk_pacing.piece(in.bulk, requests_);
	if (!in.whole)
		return;
	Snapshot s;
	if (!unpack_snapshot(m.data, s))
		return;
	kv_cache_chain.catch_up(c, n, std::move(s), m.h.src);
	kv_cache_taken(d);
	computing.head_next(c);
	schedule(d);
}

// A KV cache taken (KvCacheChain: TakeStart of a checkpoint, CatchUp), and what follows: what delivery learned of
// what it waited for goes, so do the KV cache it was to give the nodes that asked and the one it was given; the values
// trimmed (Retain); it begins to catch up (lag_begins), and its record, told as news at the tick's end, says what it
// holds now: the KV cache, no wait at a lost value, no KV cache coming. Then the request goes on (the caller's
// scheduling: the head's rows being computed, forgotten with the KV cache it had, given again if some are due, then the
// next step). DropValues here closes the transition, as the model has it close every action (the loop has it every
// tick besides).
void Node::kv_cache_taken(RequestDelivery &d)
{
	wait_changed(d);
	d.transfer.giving_ends();
	d.transfer.transfer_ends();
	drop_values(d);
	lag_begins(d);
}

}	// namespace protocol
