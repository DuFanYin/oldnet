// The node's records and assignments (node.h): the records that come, taken into the directory (and what they say of
// each request into its PeerRecords), the directory's anti-entropy (directory.h), an assignment taken or refused,
// the coordinator's role taken over and held no more (succession.h), and a shard loaded. Assignment holds what is this
// node's own (assignment.h); the directory what it has of the others; the core here hands each its part, in order,
// and sends.
#include "protocol/node/node.h"

#include <algorithm>
#include <memory>
#include <optional>


namespace protocol {

std::vector<NodeProgress> Node::can_progress_nodes(bool peers) const
{
	std::vector<NodeProgress> out;
	for (const auto &[k, d] : requests_) {
		const NodeRequest &c = d.request;
		if (c.over())
			continue;
		if (can_progress_from(c, assignment_.ready()))
			out.push_back(NodeProgress{ k, id, c.attempt(), c.kv_cache().done() });
		if (peers)
			for (const auto &[x, p] : c.heard.peers.all())
				if (x != id && p.can_progress && p.attempt == c.attempt())
					out.push_back(NodeProgress{ k, x, p.attempt, p.done });
	}
	return out;
}

// A MsgKind::record from a node, by why it is told: the anti-entropy's three (a digest, versions, others' records), its
// record asked for (answered with this node's), or the sender's own record (record_in)
void Node::record_msg(const Msg &m, const ReturnPath &from)
{
	if (!layout.is_node(m.h.src))
		return;
	const uint16_t why = why_of(m.h);
	if (why == rec_digest)
		record_exchange.digest_msg(m);
	else if (why == rec_versions || why == rec_versions2)
		record_exchange.versions_msg(m);
	else if (why == rec_of)
		record_exchange.records_of_msg(m);
	else if (why == rec_ask)
		record_exchange.answer_ask(from);
	else
		record_in(m, from, why);
}

// The sender's own record (why: rec_told, rec_ready, rec_no): into the directory, and each request's part into its
// PeerRecords; a "no" is its answer to a pull of this node's too
void Node::record_in(const Msg &m, const ReturnPath &from, uint16_t why)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	RecordMsg r;
	if (!decode(m, r))
		return;
	const NodeRecord &rec = r.record;
	record_exchange.learn(src, rec.shard, rec.ready, rec.version);
	// a record older than the one here, or of its version but not the same, is not taken. One of its
	// version but not the same is of an earlier life of the node, whose storage was wiped since and its
	// incarnation with it; an older one or one told no more times may be too, or may be one told late or
	// twice in this life, which comes among ones taken. The node is told what is here, so that it learns
	// that its records are taken for old: for one not the same, or when nothing of it was taken for a poll
	// period (all an earlier life's are refused)
	const DirectoryEntry &e = directory_[src];
	const bool other = rec.version == e.version && (rec.shard != e.shard || rec.ready != e.ready);
	if (other || !directory_.told(src, rec.version, rec.counter)) {	// an older telling of it
		if (other || !directory_.taken_lately(src, now, ms_ns(set.poll_ms)))
			record_exchange.older_record(src);
		return;
	}
	directory_.taken(src, now);
	if (why == rec_ready)
		record_exchange.ready_answer(src, rec.shard);
	for (const RequestStatus &s : rec.requests) {
		auto it = requests_.find(s.request_id);
		if (it == requests_.end())		// a record does not start a request here: its values and
			continue;		// its coordinator's polls do
		RequestDelivery &d = it->second;
		NodeRequest &c = d.request;
		if (s.over) {		// Drop, told on
			if (!c.over())
				over(d, src);
			continue;
		}
		if (s.attempt > c.attempt()) {
			follow(d, s.attempt);
			if (kv_cache_chain.take_start(c))	// the attempt's start taken, if it can be now
				schedule(d);
		}
		c.heard.peers.record_in(src, PeerStatus{ s.attempt, s.done, s.can_progress, s.has_input, now, s.catching,
						   e.shard >= 0 && layout.last_stage(e.shard), s.retained_stages });
		if (why == rec_no && m.h.request_id == s.request_id && s.attempt == c.attempt())
			Pulling(pulling, d).answer_in(from, rec.shard, s.can_progress, r.names, (int32_t)r.in_flight_ms);	// Pull: its answer to a pull of this node's
	}
}

// Assign, the node's side (Assignment::refuses): refused, the coordinator is answered with this node's record, as a poll's
// answer (RecordExchange::refuse); else this node moves
void Node::assign_msg(const Msg &m, const ReturnPath &from)
{
	AssignMsg asked;
	decode(m, asked);	// the stayers as far as they are whole
	const int q = asked.shard;
	if (q < 0 || q >= layout.S || q == assignment_.shard())
		return;
	if (assignment_.refuses(asked, can_progress_nodes(false))) {
		counts_.refused++;
		record_exchange.refuse(from, m.h.request_id, q);
		return;
	}
	assign(q, m.h.request_id, m.h.src);
}

// Assign, the node's side: to shard q, by the coordinator `by` of request request_id. It leaves its shard (every KV cache
// goes; the values and the checkpoints it holds stay: a value is taken from anyone who has it), and the new record is
// told to the old neighbours too
void Node::assign(int q, uint32_t request_id, int by)
{
	counts_.moves++;
	log.logf("assigned to shard {} (was on {}) by {}", q, assignment_.shard(), by);
	const NodeRequest *c = request(request_id);
	log.transition("Assign", request_id, c ? c->attempt() : 0, "shard={} by={}", q, by);
	std::vector<int> whom = leaving_shard();
	move_to(q);
	told_moved(std::move(whom));
}

// to shard q: loaded from its storage, or pulled into it first (of the nodes that hold it: ShardPulling), the pull of
// another shard let go
void Node::move_to(int q)
{
	shard_pulling_.stop();
	rows_pulling_.stop();
	if (assignment_.move_to(q)) {
		shard_pulling_.begin(q);
		bulk_pacing.ask_pieces(requests_);	// its first ranges' pieces
	}
}

// This node leaves its shard (for another, or for none, its device holding a coordinator): every request's KV cache goes, and
// what it pushes of the shard; its values and checkpoints stay. The neighbours it leaves, to be told where it is now
// (told_moved) with those it comes to.
std::vector<int> Node::leaving_shard()
{
	std::vector<int> whom = own_record_.neighbours();
	for (auto &[k, d] : requests_) {
		actions_.drop_kv_cache(d.request);
		kv_cache_dropped(d);
		CheckpointCopies(checkpoint_copies, d).shard_left();
	}
	return whom;
}

void Node::told_moved(std::vector<int> whom)
{
	for (int n : own_record_.neighbours())
		if (std::find(whom.begin(), whom.end(), n) == whom.end())
			whom.push_back(n);
	own_record_.news();	// they have it as it is now
	record_exchange.tell(rec_told, whom);
}

// The coordinator's role (protocol/succession.h), every tick: a request it can take over (CoordinatorRole::can_take_over),
// taken over when the scheduler's policy has it due (Policies::take_over_due), whether this node can be spared from
// its shard (Assignment::spare) judged once a tick, and only if asked
void Node::coordinator_role_due()
{
	int spare = -1;
	auto can_spare = [&] {
		if (spare < 0)
			spare = assignment_.spare(can_progress_nodes(true));
		return spare > 0;
	};
	for (auto &[k, d] : requests_) {
		NodeRequest &c = d.request;
		if (coordinator_role.can_take_over(c) && policies_.take_over_due(c, can_spare))
			take_over(c);
	}
}

// The coordinator's role taken over: its device holds the request's coordinator, from what this node has of the request
// (CoordinatorStart: every node has it), and this node leaves its shard first (as for an assignment) unless it is on none
void Node::take_over(const NodeRequest &c)
{
	const uint64_t now = clock_.now();
	log.logf("request {}: no coordinator heard of for {:.3f} s (place {}): takes the coordinator's role over", c.id(),
		 (now - c.heard.coordinators.last()) / 1e9, c.heard.coordinators.place());
	log.transition("TakeOver", c.id(), c.attempt(), "place={}", c.heard.coordinators.place());
	CoordinatorStart s = coordinator_role.start(c);
	if (assignment_.holds_coordinators())
		assignment_.coordinator_role_begins(c.id());
	else {
		std::vector<int> whom = leaving_shard();
		assignment_.coordinator_role_begins(c.id());
		told_moved(std::move(whom));
	}
	coordinator_host.coordinator_begins(now, std::move(s));
}

// StepDown: a coordinator before this node's own in the order (on node `to`) polls; this node's coordinator steps down for it
// (protocol/succession.h)
void Node::step_down(const NodeRequest &c, int to)
{
	log.logf("request {}: the coordinator on node {}, before this one in the order, polls: this one steps down", c.id(),
		 layout.device_of(to));
	log.transition("StepDown", c.id(), c.attempt(), "to={}", layout.device_of(to));
	coordinator_host.coordinator_ends(clock_.now(), c.id());
	coordinator_role_ends(c.id());
}

// Its device holds the request's coordinator no more: with none left, this node is back on the shard of its weights (ready
// at once if they are loaded, as when a load is done: it takes the requests' KV caches), and tells its neighbours
void Node::coordinator_role_ends(uint32_t request_id)
{
	if (assignment_.coordinator_role_ends(request_id) && !assignment_.holds_coordinators())
		record_exchange.tell_neighbours(assignment_.ready() ? rec_ready : rec_told);
}

void Node::coordinator_ended(uint64_t t, uint32_t request_id)
{
	const Event e(*this, t);
	log.logf("request {}: its coordinator here is done", request_id);
	const auto r = requests_.find(request_id);
	log.transition("EndCoordinatorRole", request_id, r != requests_.end() ? r->second.request.attempt() : 0);
	coordinator_role_ends(request_id);
}

// Stay on one shard: a load done (of the load epoch it was in), or not; a shard its storage now holds
void Node::loaded(uint64_t t, uint32_t load_epoch, bool ok)
{
	const Event e(*this, t);
	if (load_epoch != assignment_.load_epoch())
		return;
	if (!ok) {
		load_failed();
		return;
	}
	assignment_.loaded();
	if (assignment_.ready())
		record_exchange.tell_neighbours(rec_ready);	// and their records back at once
}

// Its shard cannot be computed here: its load failed, or its weights or its tables' rows cannot be had of any node now
// (ShardPulling::failed, TableRowsPulling::failed). Back to its home shard, as for an assignment, if its storage holds it
void Node::load_failed()
{
	shard_pulling_.stop();
	rows_pulling_.stop();
	if (assignment_.load_failed()) {
		std::vector<int> whom = leaving_shard();
		move_to(layout.home(id));
		told_moved(std::move(whom));
	}
}

// A MsgKind::shard: a piece of a range of the shard it pulls (whole: into its storage), or word that a node gives none
void Node::shard_msg(Msg &m, const ReturnPath &from)
{
	bulk_pacing.piece(shard_pulling_.piece_in(m, from), requests_);
}

// A MsgKind::rows: a piece of a step's rows it asked (whole: the step may begin), or word that a node gives none
void Node::rows_msg(Msg &m)
{
	if (const std::optional<uint32_t> r = rows_pulling_.piece_in(m))
		if (auto it = requests_.find(*r); it != requests_.end())
			schedule(it->second);
}

void Node::rows_read_done(uint64_t t, uint32_t request_id, int g, int32_t step, bool ok, std::vector<char> &&data)
{
	const Event e(*this, t);
	rows_giving.read_done(request_id, g, step, ok, std::move(data));
}

// A pull of no request: of ranges of a shard this node's storage holds (BulkGiving::give_shard_range)
void Node::shard_pull_msg(const Msg &m, const ReturnPath &from)
{
	PullMsg p;
	if (!decode(m, p))
		return;
	for (const PullItem &w : p.items)
		if (w.name.kind == v_shard)
			giving.give_shard_range(w, from);
}

// Range r of shard q read from the storage for the nodes that pulled it meanwhile: its bytes held on the link up for the
// pieces pulled again, given to each the way its pull came; not read: none given
void Node::shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data)
{
	const Event e(*this, t);
	const std::optional<StoredShards::Reading> rd = stored_shards_.read_done(q, r);
	if (!rd)
		return;
	const ValueName n{ v_shard, 0, q, r };
	if (!ok) {
		for (const auto &[asker, items] : rd->to)
			giving.shard_range_none(n, asker, not_stored);
		return;
	}
	auto bytes = std::make_shared<const std::vector<char>>(std::move(data));
	transport.up.hold_given(0, n, bytes);
	giving.shard_range_read(n, *bytes, rd->to);
}

// Range r of shard q, pulled, is written into the storage: the shard, once all of it is, loaded from there
void Node::shard_written(uint64_t t, int q, int r)
{
	const Event e(*this, t);
	if (shard_pulling_.written(q, r))
		assignment_.load_pulled();
	else
		bulk_pacing.ask_pieces(requests_);	// the ranges begun as one fewer waits to be written
}

}	// namespace protocol
