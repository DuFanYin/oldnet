// Checkpoints: a request recomputed starts again from a step every shard has a checkpoint of (the common checkpoint),
// not from the empty state. Definitions and rules (docs/protocol.md, "Checkpoints"; in quotes the heading there where
// the name here differs); this file is the node's side of them, the client's (Tell the holders, The common checkpoint,
// The start) is in client.cpp. Here too: the whole state a node of the shard gives one that lacks it or is behind it
// (state transfer: ask_state, state_req_msg, PullServing::give_snapshot), which goes as a checkpoint goes.
//
// The checkpoint X(q, i) ("When"): shard q's state after step i, the state alone. Values are fixed (a value's name
//    decides its bits), so it does not depend on the attempt it was taken in; how it is packed is the compute side's,
//    and the pieces of one are put together of one node's copy. Taken at the prompt's last step and every
//    Settings::checkpoint_every generated tokens after it, on every shard alike, and in the prompt after every
//    checkpoint_every chunks (prompt_checkpoints). X(q, -1) is the empty state: every node holds it, it has no bytes
//    and is never pulled.
// The holders of X(q, i): the nodes that hold it, whatever shard they are on: a checkpoint is a value, taken from
//    anyone who has it. The layout's storers of q are where the shard's pusher sends a copy, so that a checkpoint
//    leaves the shard; once there, a copy is like any other. A checkpoint is pulled from the holders this node knows
//    of: the directory's nodes on q and storers of q, and those its client told it of (Tell the holders).
// On its way: a checkpoint goes in pieces as a value does, behind everything else its node sends: its pieces leave only
//    when the node's link up is free, as it reckons; and at its taker's pace: unasked, its first pieces alone (a
//    millisecond of the link), the taker asking the rest a window at a time, so that what comes to its link down from
//    all its givers together is at most what it takes in a trip and a millisecond (BulkPulling::ask_pieces). A node giving one to a
//    node (reading it, its pieces waiting or not yet off its link up) does not give it to that node again meanwhile,
//    nor says it is not here: it says it is coming, and for how long more (NAME_COMING), as of a value; what is asked
//    by piece it sends, but a piece still waiting for that taker it does not queue again: it says those are coming and
//    for how long more, and the taker counts the giver gone only gone_ms after that (BulkPull::told). A whole
//    state given (state transfer, below) goes the same way, and so does what a node passes on of either
//    (Transport::relay_msg).
//
// Take and keep ("Where"): a node on q that has done a checkpoint step, its state usable, takes a snapshot and keeps
//    it, if the request keeps the step (Drop); the shard's pusher sends it, in pieces, to the storers off the shard,
//    its link serving the copies in the order begun, behind all else it sends, a copy begun when the link has room: of
//    the newest that can become common, else the oldest, past those out or on their way; else the newest to more
//    storers (Pushing::push_copies, Checkpointing::next); the bytes of two checkpoints at most held for them at once
//    (Checkpointing::copy_begins: "How many at once"); looked for each tick, so a node that becomes the pusher sends
//    those it holds. A node keeps every checkpoint it is sent or pulls of a step the request keeps, unless, a copy pushed
//    to it, its storage has no room for it after what waits and the copies coming (copy_room); of one that comes in
//    pieces it asks the rest of the node they came from, at its own pace (On its way; one it cannot have of that node
//    is one copy less: a matter of budget). The storage may refuse one; one it has not written yet is lost with the
//    process.
// Tell the holders ("Holders"): in answer to a client's poll, the checkpoints it holds of the polled request, each with
//    whether its storage has written it. The client tells a node without a state the holders it counts of its shard's
//    checkpoint the attempt starts from.
// The common checkpoint: the client's, told in its polls; a node takes only greater ones. It only rises, across attempts
//    too: a recomputation starts from it, or from the empty state when some shard's is not to be had.
// Drop ("Dropping"): those a recomputation can no longer start from (CheckpointsKept): before the common checkpoint, but
//    the attempt's start; a request's when its client has every token (POLL_DONE: the request is over, Node::over) or
//    when it expires; those of a request the node does not know, expire_s after they were put; one that cannot be read.
//    Not when the node leaves a shard. A storage wiped holds none when the node starts.
// The start ("Recompute"): the client's (client.cpp); the attempt carries it (make_attempt).
// Get ("Where a shard's state comes from"): a node without a state of the request in its attempt takes the attempt's
//    start: the empty state, its own checkpoint of the start's step, or that checkpoint pulled of a holder; or the whole
//    state of a node of its shard (state transfer). A pulled one is asked of its holders one at a time, the rest asked
//    by piece of the holder it came from; meanwhile its record says it can go on. When every holder that is there has
//    said it has not, its record says it cannot, and its client recomputes. A checkpoint is read off the node's loop
//    and taken when read if it is still the one; a pulled one is taken when it comes if it is still the one. A node with
//    a state takes no checkpoint: one that cannot go on says so, and one behind a node of its shard takes that one's
//    whole state.
#include "protocol/node/node.h"

#include <algorithm>
#include <optional>

#include "protocol/node/pushers.h"

using namespace base;

namespace protocol {

// ---- On its way

// Read: sent to each node that pulled it meanwhile, the pieces it wants, the way its pull came (as an answer given at
// once: through the node that passed the pull on), a pusher's copy (Take and keep), and started from if it is still the
// one this node would start from. One that could not be read, or that is not whole, is forgotten (a pull of it is then
// told it is not here): kept, it would be started from and pulled again and again, and the node's record would say it
// can go on all along.
void Node::checkpoint_read_done(uint64_t t, uint32_t req_id, int32_t q, int32_t step, bool ok, std::vector<char> &&data)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	const auto r = checkpoints_.reading().find({ req_id, q, step });
	const bool to_start = r != checkpoints_.reading().end() && r->second.start;
	const std::optional<StoredCheckpoints::Reading> rd = checkpoints_.read_done(req_id, q, step, ok, data);
	auto it = requests_.find(req_id);
	if (it == requests_.end())
		return;
	NodeRequest &c = it->second;
	if (!rd) {
		if (to_start)
			advance(c);
		return;
	}
	if (!rd->to.empty() || !rd->push.empty()) {
		const ValueName n{ V_CHECKPOINT, 0, q, step };
		transport_.up.keep(c.id, n, std::make_shared<const std::vector<char>>(data));
		const MsgHeader h = transport_.msg(K_CHECKPOINT, c.id, c.attempt, c.clients.age(now)).h;
		for (const auto &[k, ws] : rd->to)
			for (const PullItem &w : ws)
				checkpoints_.answer(h, q, step, k, data, w);
		for (int x : rd->push)
			pushing_.push_copy(c, n, x, data);
		transport_.pace();
	}
	if (rd->start && q == membership_.shard() && membership_.facts().ready) {
		const StateRecovery::Source b = c.start_source(checkpoints_.of(c.id), membership_.facts());
		if (b.own && b.step == step && restore_checkpoint(c, step, data, -1))
			return;
	}
	if (rd->start)
		advance(c);
}

// ---- Take and keep

void Node::checkpoint_written(uint64_t t, uint32_t req_id, int32_t q, int32_t step)
{
	clock_.event_at(t);
	checkpoints_.written(req_id, q, step);
}

// A step done: at a checkpoint step, its state usable and the step one the request keeps, the snapshot taken next
// (between steps) is the checkpoint of it
void Node::take_checkpoint(NodeRequest &c, int32_t step)
{
	c.checkpointing.take(step, c.checkpoints_kept(), c.usable(membership_.facts()), c.shape.M(), c.shape.last(), set);
}

// The snapshot for a checkpoint is in: kept here, and sent by the shard's pusher of its output (Pushing) to the nodes
// off the shard that store it by the layout (each its own copy, the storage takes the checkpoint itself), in pieces,
// behind everything else this node sends (On its way), the copies in the order begun (Pushing::push_copies)
void Node::checkpoint_ready(NodeRequest &c, std::vector<char> &&blob)
{
	const int32_t step = c.state.done();
	// a node's copy of a checkpoint is the first it keeps: one taken again of the step (its state taken at an
	// earlier one and the step computed again) goes, as it would at the storage, so that the pieces it gives of its
	// copy are all of one (V_CHECKPOINT: what is missing is pulled of the same node)
	if (checkpoints_.holds(c.id, membership_.shard(), step))
		return;
	std::vector<char> data = pack_snapshot(state_of(c, std::move(blob)));
	const bool pushes = set.pushers > 0 && pushes_here(c, id, true, membership_.facts());
	const std::pair<uint32_t, ValueName> b{ c.id, ValueName{ V_CHECKPOINT, 0, membership_.shard(), step } };
	if (pushes)	// its bytes for a copy begun now and the pieces its taker asks
		transport_.up.keep(b.first, b.second, std::make_shared<const std::vector<char>>(data));
	checkpoints_.keep(c.id, membership_.shard(), step, std::move(data));
	if (!pushes)
		return;
	pushing_.push_copies(c);
	if (!c.checkpointing.copying(step))
		transport_.up.forget(b.first, b.second);	// read again when its turn comes
}

// Whether this node would keep checkpoint X(q, step) of the request, were it sent it: of a step the request keeps, and
// one it has not
bool Node::keeps_checkpoint(const NodeRequest &c, int32_t q, int32_t step) const
{
	return c.checkpoints_kept().keeps(step) && !checkpoints_.holds(c.id, q, step);
}

// A checkpoint came, or a piece of one: pushed to this node as a storer of the shard, or the answer to its pull. Kept
// when the request keeps its step (the storage takes its data); started from when it is the start this node pulls. Its
// pieces are put together as a value's are (piece_in), of one node's copy: how a state is packed is the compute side's,
// and two nodes' copies may differ in it. What is missing of it is pulled from that node (BulkPulling::review_pieces).
// A copy only kept is taken only if the storage has room for it (copy_room): else what comes of it goes, and none of it
// is asked for.
void Node::checkpoint_msg(NodeRequest &c, Msg &m, const ReturnPath &from)
{
	const ValueName got = value_name(m.h);
	const int32_t q = got.at, step = got.step;
	if (got.slice || q < 0 || q >= lay.S || step < 0)
		return;
	const ValueName n{ V_CHECKPOINT, 0, q, step };
	const bool restore =
		c.fetching(checkpoints_.of(c.id), membership_.facts()) && q == membership_.shard() && step == attempt_start(c.attempt);
	const bool keep = keeps_checkpoint(c, q, step);
	if (!restore && !keep) {	// what came of it goes
		c.incoming.drop(n);
		return;
	}
	if (!restore && m.h.part && !c.incoming.has(n) && !copy_room(m)) {
		counts_.copies_refused += (m.h.part & 0xffff) == 0;
		return;
	}
	if (!piece_in(c, n, m, from))
		return;
	if (keep) {
		if (restore)
			checkpoints_.keep(c.id, q, step, m.data);
		else
			checkpoints_.keep(c.id, q, step, std::move(m.data));
	}
	if (restore)
		restore_checkpoint(c, step, m.data, m.h.src);
}

// The storage has room for the copy of which piece m came first: after what waits to be written and the copies coming
// to this node, each of its pieces' count of the most a piece holds (protocol/io.h: what the storage's cap holds)
bool Node::copy_room(const Msg &m) const
{
	const size_t most = (size_t)link.datagram_max;
	size_t coming = 0;
	for (const auto &[r, c] : requests_)
		for (const auto &[n, v] : c.incoming.all())
			if (n.kind == V_CHECKPOINT)
				coming += (size_t)v.count * most;
	return store.checkpoint_room(coming, (size_t)(m.h.part >> 16) * most);
}

// ---- The common checkpoint

// A client's poll tells its common checkpoint: only greater ones are taken (it only rises), and the checkpoints a
// recomputation can no longer start from go (Drop)
void Node::common_heard(NodeRequest &c, int32_t common)
{
	if (common <= c.common)
		return;
	c.common = common;
	drop_checkpoints(c.id, c.checkpoints_kept());
}

// ---- Drop

// A request's checkpoints of the steps it no longer keeps, of every shard (CheckpointsKept{}: all of them); what of them
// is coming in pieces, or waits to be sent (On its way)
void Node::drop_checkpoints(uint32_t req_id, const CheckpointsKept &kept)
{
	if (auto r = requests_.find(req_id); r != requests_.end())
		r->second.incoming.drop_checkpoints(kept);
	checkpoints_.drop(req_id, kept);
}

// This node leaves its shard, and is no longer its pusher: the copies on their way go on as answers to pulls, if asked
void Node::shard_left(NodeRequest &c)
{
	for (const auto &p : c.checkpointing.copies())
		transport_.up.push_ended({ c.id, ValueName{ V_CHECKPOINT, 0, membership_.shard(), p.step }, p.to });
	c.checkpointing.shard_left();
}

// The request's state is the checkpoint's, its own (from < 0) or one node `from` sent, which it keeps (Take and keep).
// False: it is not one (its own is forgotten then, as one not read whole is)
bool Node::restore_checkpoint(NodeRequest &c, int32_t step, const std::vector<char> &data, int from)
{
	Snapshot s;
	if (!unpack_snapshot(data, s)) {
		if (from < 0)
			checkpoints_.forget(c.id, membership_.shard(), step);
		return false;
	}
	log.logf("request %u: starts from %s checkpoint at step %d", c.id, from < 0 ? "its own" : ("node " + std::to_string(from) + "'s").c_str(),
	     step);
	if (from >= 0)
		checkpoints_.keep(c.id, membership_.shard(), step, data);
	take_state(c, step, std::move(s));
	return true;
}

// The state goes: the snapshot being taken of it comes to nothing (Take and keep, state transfer), and nobody who asked
// for it is given it
void Node::snapshot_dropped(NodeRequest &c)
{
	c.state.snapshot_ends();
	c.checkpointing.snapshot_ends();
	c.transfer.asks_end();
}

// After step `step`: its checkpoint (Take and keep), and a state asked for while the step ran: the snapshot is taken
// (true: the request goes on once it is, snapshot_ready)
bool Node::snapshot_after(NodeRequest &c, int32_t step)
{
	take_checkpoint(c, step);
	if ((c.checkpointing.taking() == step || !c.transfer.asked_by().empty()) && !c.state.snapshot_pending() && c.usable(membership_.facts())) {
		c.state.snapshot_begins();
		cmp.snapshot(c.id, c.state.version());
		return true;
	}
	return false;
}

void Node::state_req_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	const uint64_t now = clock_.now();
	if (!set.state_transfer || !lay.is_node(m.h.src) || m.h.from != membership_.shard())	// not of this shard
		return;
	c.arrivals.state_asked_by(m.h.src, now);	// it is catching up (catching_up)
	if (!c.usable(membership_.facts()) || c.state.done() <= asker_done(m.h))	// or it is as far as this node
		return;
	// A state given to it and still of use is on its way: not given again, it is told so
	if (const ValueName *g = c.transfer.given_to(m.h.src);
	    g && g->step > asker_done(m.h) && checkpoints_.given_coming({ c.id, *g, m.h.src })) {
		pull_serving.say_state_coming(c, from, *g);
		return;
	}
	c.transfer.asked(m.h.src, from.via);
	if (!c.state.snapshot_pending() && !c.computing.on()) {
		c.state.snapshot_begins();
		cmp.snapshot(c.id, c.state.version());
	}
}

void Node::snapshot_ready(uint64_t t, uint32_t load_epoch, uint32_t req_id, uint32_t state_version, int32_t n_past,
			  std::vector<char> &&blob)
{
	clock_.event_at(t);
	NodeRequest *cp = of_state(load_epoch, req_id, state_version);
	if (!cp)
		return;
	NodeRequest &c = *cp;
	c.state.snapshot_ends();
	const bool now_ = c.usable(membership_.facts()) && n_past == c.state.n_past() && !c.computing.on(), transfer = now_ && !c.transfer.asked_by().empty();
	if (c.checkpointing.taking() == c.state.done() && now_)	// the checkpoint (a copy only if a snapshot is asked too)
		checkpoint_ready(c, transfer ? std::vector<char>(blob) : std::move(blob));
	c.checkpointing.snapshot_ends();
	if (transfer)	// Z(q, i), to each node that asked
		pull_serving.give_snapshot(c, pack_snapshot(state_of(c, std::move(blob))));
	c.transfer.asks_end();
	advance(c);
}

// A whole state of this node's shard given to it, Z(q, d), or a piece of it, or word that it is on its way (no data):
// put together of the giver's copy, the rest asked of the giver at this node's pace (BulkPulling::ask_pieces, review_pieces);
// whole, taken if it still would be (takes_state)
void Node::state_msg(NodeRequest &c, Msg &m, const ReturnPath &from)
{
	const uint64_t now = clock_.now();
	const ValueName n = value_name(m.h);
	const int32_t d = n.step;
	if (n.kind != V_STATE || n.at != membership_.shard() || m.h.attempt != c.attempt || !lay.is_node(m.h.src))
		return;
	if (!c.takes_state(d, membership_.facts())) {	// what came of it goes
		c.incoming.drop(n);
		return;
	}
	if (m.data.empty() && !m.h.part) {	// on its way from m.h.src, until then (and quiet_ms after)
		c.transfer.on_its_way(m.h.src, d, now + (uint64_t)std::max(coming_ms(m.h), 0) * 1000000 + ms_ns(set.quiet_ms));
		return;
	}
	if (!piece_in(c, n, m, from))
		return;
	Snapshot s;
	if (!unpack_snapshot(m.data, s))
		return;
	log.logf("request %u: takes node %d's state at step %d (had %s)", c.id, m.h.src, d,
	     !c.state.held() ? "none" : c.wait.stuck() ? "one it could not go on from" : "one less far");
	take_state(c, d, std::move(s));
}

// what a state is made of: the state alone
Snapshot Node::state_of(const NodeRequest &c, std::vector<char> &&blob) const
{
	Snapshot s;
	s.M = c.shape.M();
	s.last = c.shape.last();
	s.n_past = c.state.n_past();
	s.blob = std::move(blob);
	return s;
}

// The state after step `step` replaces the state this node had of the request (the values it holds stay: they are of no
// state); the compute side is given its blob; once it is in place, the node begins to catch up, and its record, told at
// once (lag_begins), says what it holds now: the state, no wait at a dead end, no state coming; and the steps after it
// go on
void Node::take_state(NodeRequest &c, int32_t step, Snapshot &&s)
{
	wait_ends(c);
	state_taken(c, step, s.n_past);	// the head's rows being computed, forgotten too: given again (head_next)
	snapshot_dropped(c);
	c.transfer.transfer_ends();
	shape_in(c, s.M, s.last);
	cmp.restore(c.id, c.state.version(), c.state.n_past(), std::move(s.blob));
	trim(c);
	lag_begins(c);
	head_next(c);
	advance(c);
}

}	// namespace protocol
