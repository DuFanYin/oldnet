// Checkpoints: a request recomputed goes on from a step every shard has a checkpoint of, not from the empty
// state, and a shard whose nodes are all gone goes on from a checkpoint by itself, without a recomputation. Three
// definitions and six rules (docs/protocol.md, "Checkpoints"; in quotes the heading there where the name here differs);
// this file is the node's side of them, the client's (Tell the holders, The common checkpoint, The start) is in
// client.cpp. Each switch of Settings that leaves a part out is named where its rule is. Here too: the whole state a
// node of the shard gives one that lacks it (state transfer: ask_state, state_req_msg, PullServing::give_state), which goes as a
// checkpoint goes.
//
// The checkpoint X(q, i) ("When"): shard q's state after step i, with the tokens of the steps up to i that the node
//    taking it has (on stage 0 and the last stage the generated tokens; on the others usually none). Values
//    are fixed (a value's name decides its bits), so it does not depend on the attempt it was taken in. Taken at
//    the prompt's last step and every Settings::checkpoint_every generated tokens after it, on every shard alike,
//    and in the prompt after every chunks_kept chunks (prompt_checkpoints).
//    X(q, -1) is the empty state: every node holds it, it has no bytes and is never pulled (empty_checkpoint).
// The holders of X(q, i): the nodes that hold it, whatever shard they are on (any_holder; without it, only the
//    givers: the nodes on q and those whose storage holds q by the layout, Layout::gives_checkpoint). The layout's
//    storers of q are where the shard's pusher sends a copy, so that a checkpoint leaves the shard; once there, a copy
//    is like any other. A checkpoint is pulled from the holders this node knows of: the directory's nodes on q and
//    storers of q, and those its client told it of (any_holder: a holder off the layout is known by the client's
//    telling: Tell the holders).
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
//    it, unless the step is older than the drop line (Drop); the shard's pusher sends it, in pieces, to the storers off
//    the shard, its link serving the copies in the order begun, behind all else it sends, a copy begun when the link
//    has room: of the newest a node could start from were the shard lost (Get's bound, as the pusher knows it), else
//    the oldest, past those out or on their way; else the newest to more storers (Pushing::push_copies, Checkpointing::next);
//    the bytes of two checkpoints at most held for them at once (Checkpointing::copy_begins: "How many at once");
//    looked for each tick, so a node that becomes the pusher sends those it holds. A node keeps every checkpoint
//    it is sent or pulls (without any_holder: while it is a giver of its shard), unless it is older than the drop line
//    or, a copy pushed to it, its storage has no room for it after what waits and the copies coming (copy_room); of one
//    that comes in pieces it asks the rest of the node they came from, at its own pace (On its way; one it cannot have
//    of that node is one copy less: a matter of budget). The storage may refuse one; one it has not written yet is lost
//    with the process.
// Tell the holders ("Holders"): in answer to a client's poll, the checkpoints it holds of the polled request, each with
//    whether its storage has written it. The client tells a node without a usable state the holders it counts of its
//    shard's checkpoints (any_holder).
// The common checkpoint: the client's, told in its polls with the level below it, the one it told before in the attempt
//    (keep_level_below). A node takes them from a poll of its attempt only, and only greater ones; taking a greater attempt
//    sets both to that attempt's start.
// Drop ("Dropping"): those older than the level below heard (without keep_level_below: the common checkpoint), of every
//    shard; a request's when its client has every token (POLL_DONE: the request is over, Node::over) or when it
//    expires; those of a request the node does not know, expire_s after they were put; one that cannot be read.
//    Not when the node leaves a shard (without any_holder: those of a shard it leaves and does not store by the
//    layout, as it is no longer a giver of it). A storage wiped holds none when the node starts.
// The start ("Dead ends", "Recompute"): the client's (client.cpp); the attempt carries it (make_attempt).
// Get ("Where a shard's state comes from"): a node without a usable state of the request (none, or one that cannot go
//    on: stuck_recovers) takes the farthest state of its shard it can get, from the attempt's start up to the farther of
//    the last stage's step and the common checkpoint it heard: its own checkpoints, the empty state in an attempt from
//    -1, the checkpoint of the attempt's start or of the common checkpoint, and those the client told it holders of;
//    its own at an equal step; none behind the kept line (kept_from: the values of the steps after it are gone). One
//    with a state takes only one farther on than it, and one whose state is usable only its own, between two steps (at
//    the end of the step it computes; read from its storage before another step, it saves the steps between).
//    Meanwhile its record says its state usable, a stuck node's not. A pulled one is asked of its holders one at a
//    time, the rest asked by piece of the holder it came from; when every holder that is there has said it has not,
//    the step is at a dead end, and the next farthest is taken (one whose holders all said so is not taken again until
//    another is known). When there is nothing to take, its record says unusable. A checkpoint is read off the node's
//    loop and taken when read if it is still the one; a pulled one is taken when it comes if it is still the one.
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
// told it is not here): kept, it would be started from and pulled again and again, and the node's record would say its
// state usable all along. A node that holds a state and read its own checkpoint computed nothing meanwhile: one farther
// on, read between two steps (Node::advance), or its shard's start, its shard to start over (no step is made then: the
// hold rule's NoShardMustStartOver). Not started from, it goes on.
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
	if (!rd) {	// unread, and forgotten: where it takes its state from is asked again
		if (to_start) {
			conclude_recovery(c);
			from_checkpoint(c);
			advance(c);
		}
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
	if (rd->start && q == membership_.shard()) {
		const StateSource &b = c.recovery.state_source();
		if (b.kind == StateSource::OWN_CHECKPOINT && b.step == step && restore_checkpoint(c, step, data, -1))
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

// A step done: at a checkpoint step, its state usable and the step not older than the drop line, the snapshot taken
// next (between steps) is the checkpoint of it
void Node::take_checkpoint(NodeRequest &c, int32_t step)
{
	c.checkpointing.take(step, c.common.drop_line(set.keep_level_below), c.usable(membership_.facts()), c.shape.M(), c.shape.last(), set);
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
	std::vector<char> data = pack_snapshot(state_of(c, c.state.done(), std::move(blob)));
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

// Whether this node would keep checkpoint X(q, step) of the request, were it sent it (StoredCheckpoints::keeps)
bool Node::keeps_checkpoint(const NodeRequest &c, int32_t q, int32_t step) const
{
	return checkpoints_.keeps(c.id, q, step, c.common.drop_line(set.keep_level_below));
}

// A checkpoint came, or a piece of one: pushed to this node as a storer of the shard, or the answer to its pull. Kept
// while this node keeps the shard's and it is not older than the drop line (the storage takes its data, unless the node
// starts from it); started from when it is the one pulled. Its pieces are put together as a value's are (piece_in), of
// one node's copy: the bytes of two nodes' copies of a checkpoint may differ (the tokens each had). What is missing of
// it is pulled from that node (BulkPulling::review_pieces). A copy only kept is taken only if the storage has room for it
// (copy_room): else what comes of it goes, and none of it is asked for.
void Node::checkpoint_msg(NodeRequest &c, Msg &m, const ReturnPath &from)
{
	const ValueName got = value_name(m.h);
	const int32_t q = got.at, step = got.step;
	if (got.slice || q < 0 || q >= lay.S || step < 0)
		return;
	const ValueName n{ V_CHECKPOINT, 0, q, step };
	const bool restore = c.fetching(membership_.facts()) && q == membership_.shard() && step == c.recovery.state_source().step;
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

// A client's poll tells its common checkpoint and the level below it: taken from a poll of this attempt only (a poll of
// an older attempt is late, its common checkpoint is not this attempt's), and only greater ones; those older than the
// drop line go (Drop)
void Node::common_heard(NodeRequest &c, uint64_t attempt, int32_t common, int32_t below)
{
	if (attempt != c.attempt)
		return;
	const int32_t line = c.common.drop_line(set.keep_level_below);
	c.common.heard(common, below);
	if (const int32_t now_line = c.common.drop_line(set.keep_level_below); now_line > line)
		drop_checkpoints(c.id, now_line);
}

// ---- Drop

// A request's checkpoints of steps before `below`, of every shard (INT32_MAX: all of them); what of them is coming in
// pieces, or waits to be sent (On its way)
void Node::drop_checkpoints(uint32_t req_id, int32_t below)
{
	if (auto r = requests_.find(req_id); r != requests_.end())
		r->second.incoming.drop_checkpoints_below(below);
	checkpoints_.drop_below(req_id, below);
}

// ---- Get

// The hold rule, asked (hold_rule.h), on what this node's evidence says (build_evidence) and what is needed (Need):
// whether its shard must start over (must_start_over) and the start state of the earliest step it must make; the state
// source: that start state when its shard must start over (the model's StartOver), else its shard's front when it may
// catch up (CatchUp, no shard starting over: NoShardMustStartOver) and has no state or lags (it waits for its next
// step's input while a node of its shard is farther on); and the outputs of its stage to pull: those of its own
// state's steps it has not that are needed, at every stage (what a stage hands on stands for its sum, the head's input
// at the last: need.cpp; with one stage there is none to pull) (the model's PullOutput; when every node there says it
// has not, the step must be made again, StateRecovery::outputs_held_by_none). A state source (StateSource): its own
// checkpoint (the empty state among them), a holder's checkpoint, pulled, or the state a node of its shard holds,
// given whole (state transfer). A node with no state concludes nothing until it has heard where the request is: a
// client's poll since it came to its shard, a record of a node of its shard, or the request from its requester at its
// start. An evidence that is empty would put its shard's front at the empty state: computing from there would make
// again what was made, and its record, saying its shard must start over from there, would stop the others
// (NoShardMustStartOver). Kept in the request (StateRecovery::concluded).
void Node::conclude_recovery(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	if (c.over || !membership_.ready() || membership_.shard() < 0) {
		c.recovery.concluded({}, false, NO_STATE, {});
		return;
	}
	const Evidence ev = build_evidence(c);
	const int g = lay.stage(ev.shard);
	for (int32_t k : std::vector<int32_t>(c.recovery.outputs_held_by_none().begin(), c.recovery.outputs_held_by_none().end()))
		if (k <= ev.common || c.kept.has(ValueName{ V_HIDDEN, 0, g, k }))
			c.recovery.output_held_again(k);
	bool heard = c.state.held() || c.peers.poll_heard() || c.clients.heard_requester_only();
	for (const auto &[x, p] : c.peers.all())
		heard = heard || (x != id && directory_[x].shard == ev.shard && directory_[x].ready && contacts_.there(x, now));
	if (!heard) {
		c.recovery.concluded({}, false, NO_STATE, {});
		return;
	}
	const Need need(ev);
	const bool shard_must_start_over = must_start_over(ev, need);
	const int32_t j = need.first_make(0);
	const int32_t start_state = j == NO_STATE ? NO_STATE : ev.start_state_of(j);
	auto state_source_of = [&](int32_t step) {
		const StoredCheckpoints::Held *held = checkpoints_.of(c.id);
		if (step == -1 || (step >= 0 && held && held->count({ ev.shard, step })))
			return StateSource{ step, StateSource::OWN_CHECKPOINT };
		if (step >= 0 && set.state_transfer && step != ev.mine && ev.memory.count(step))
			return StateSource{ step, StateSource::STATE_TRANSFER };
		if (step >= 0 && ev.storage.count(step))
			return StateSource{ step, StateSource::PULLED_CHECKPOINT };
		return StateSource{};
	};
	// the farthest state up to step f it can take, past its own: f itself where it can be had (from another node's
	// memory only with state transfer; without, the farthest in storage, the steps after it computed again)
	auto farthest_state_source_at_or_before = [&](int32_t f) {
		std::set<int32_t> can = ev.storage;
		can.insert(-1);
		if (set.state_transfer)
			can.insert(ev.memory.begin(), ev.memory.end());
		for (auto it = can.upper_bound(f); it != can.begin();) {
			const int32_t s = *--it;
			if (ev.mine != NO_STATE && s <= ev.mine)
				break;
			if (const StateSource b = state_source_of(s); b.step != NO_STATE)
				return b;
		}
		return StateSource{};
	};
	// it takes its shard's front, where the rule lets it, when it has no state, when what it takes is its own checkpoint
	// (read from its own storage: nobody else spends anything, and it saves the steps between), or when it waits for
	// its next step's input and a node of its shard is farther on (NodeRequest::lags)
	StateSource from;
	if (shard_must_start_over)
		from = state_source_of(start_state);
	else if (catch_up(ev, need) && no_shard_must_start_over(ev, need))
		if (const StateSource f = farthest_state_source_at_or_before(ev.front[(size_t)ev.shard]);
		    f.step != NO_STATE &&
		    (!c.state.held() || f.kind == StateSource::OWN_CHECKPOINT || c.lags(membership_.facts())))
			from = f;
	std::vector<int32_t> outputs_to_pull;
	if (lay.G > 1 && c.state.held())
		for (int32_t k = std::max(ev.common + 1, 0); k <= ev.mine; k++)
			if (need.needed_sum(k) && !c.recovery.outputs_held_by_none().count(k) &&
			    !c.kept.has(ValueName{ V_HIDDEN, 0, g, k }))
				outputs_to_pull.push_back(k);
	c.recovery.concluded(from, shard_must_start_over, start_state, std::move(outputs_to_pull));
}

// Where the hold rule says, a node with no state, or one whose shard must start over (its state is past the start): its
// own checkpoint is read from the storage off the loop, and taken when read if it is still the one (its state, its
// shard can change meanwhile); the empty state is taken at once
void Node::from_checkpoint(NodeRequest &c)
{
	const StateSource b = c.recovery.state_source();
	if (b.kind != StateSource::OWN_CHECKPOINT || (c.state.held() && !c.recovery.must_start_over()))	// one catching up reads it between two steps (advance)
		return;
	if (b.step < 0)
		take_empty(c);
	else
		checkpoints_.read_to_start(c.id, membership_.shard(), b.step);
}

// The empty state, where the hold rule says: the request computed from its first step, the values this node has staying
// (drop_state)
void Node::take_empty(NodeRequest &c)
{
	log.logf("request %u: starts from the empty state", c.id);
	drop_state(c);
	c.state.hold_empty();
	log.tracef("state req=%u why=empty", c.id);
	advance(c);
}

// This node leaves its shard, and is no longer its pusher: the copies on their way go on as answers to pulls, if asked;
// what it knew of where the shard's state is, and what the client's polls told it, are of the shard it leaves
void Node::shard_left(NodeRequest &c)
{
	for (const auto &p : c.checkpointing.copies())
		transport_.up.push_ended({ c.id, ValueName{ V_CHECKPOINT, 0, membership_.shard(), p.step }, p.to });
	c.checkpointing.shard_left();
	c.recovery.shard_left();
	c.peers.shard_left();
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
	if (transfer)	// Z(q, i) with every token it has and the values it made (transfer_values), to each node that asked
		pull_serving.give_snapshot(c, pack_snapshot(state_of(c, INT32_MAX, std::move(blob), set.transfer_values)));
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

// what a state is made of, with the tokens this node has of the steps up to `upto` (as a checkpoint carries them); with
// `values` (a state given, transfer_values), the values it made that it keeps, of the steps up to its own: what computing those
// steps would have left on the node taking it (Keep), whatever other nodes hold. Leaving out those another node there
// holds by its record trusts a record up to gone_ms old: a node of the stage killed a moment before counts as a
// holder, and its stage's sums go with the giver
Snapshot Node::state_of(const NodeRequest &c, int32_t farthest_state_source_at_or_before, std::vector<char> &&blob, bool values) const
{
	Snapshot s;
	s.M = c.shape.M();
	s.last = c.shape.last();
	s.n_past = c.state.n_past();
	for (const auto &[st, y] : c.kept.tokens())
		if (st <= farthest_state_source_at_or_before && y.token != NO_TOKEN)
			s.tokens.push_back({ st, y.token });
	if (values) {	// in name order
		c.kept.each([&](const ValueName &n, const Value &v) {
			if (v.mine && n.step <= c.state.done())
				s.vals.push_back(SnapshotValue{ n, v.pos, v.T, v.final, v.again, v.data });
		});
		std::sort(s.vals.begin(), s.vals.end(), [](const SnapshotValue &a, const SnapshotValue &b) { return a.n < b.n; });
	}
	s.blob = std::move(blob);
	return s;
}

// The state after step `step` replaces whatever this node had of the request; the compute side is given its blob; once
// what it holds is in place, the node begins to catch up, and its record, told at once (lag_begins), says what it holds
// now: the state, its values and tokens, no wait at a dead end, no state coming; and the steps after it go on
void Node::take_state(NodeRequest &c, int32_t step, Snapshot &&s)
{
	const uint64_t now = clock_.now();
	wait_ends(c);
	state_taken(c, step, s.n_past);	// the head's rows being computed, forgotten too: given again (head_next)
	snapshot_dropped(c);
	c.transfer.transfer_ends();
	shape_in(c, s.M, s.last);
	for (const auto &[st, tok] : s.tokens)
		set_token(c, st, tok, 0, false);
	c.kept.values_given(step, std::move(s.vals), now);
	cmp.restore(c.id, c.state.version(), c.state.n_past(), std::move(s.blob));
	drop_unneeded_values(c);
	conclude_recovery(c);
	lag_begins(c);
	head_next(c);
	advance(c);
}

}	// namespace protocol
