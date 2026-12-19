// The node's records and assignments (node.h): the records that come, taken into the directory (and what they say of
// each request into its PeerRecords), the directory's anti-entropy (directory.h), an assignment taken or refused,
// the coordinator's role taken over and held no more (succession.h), and a shard loaded. Assignment holds what is this
// node's own (assignment.h); the directory what it has of the others; the core here hands each its part, in order,
// and sends.
#include "protocol/node/node.h"

#include <algorithm>


namespace protocol {

std::vector<NodeProgress> Node::can_progress_nodes(bool peers) const
{
	std::vector<NodeProgress> out;
	for (const auto &[k, c] : requests_) {
		if (c.over)
			continue;
		if (c.kv_cache.can_progress(assignment_.ready(), c.wait))
			out.push_back(NodeProgress{ k, id, c.attempt, c.kv_cache.done() });
		if (peers)
			for (const auto &[x, p] : c.peers.all())
				if (x != id && p.can_progress && p.attempt == c.attempt)
					out.push_back(NodeProgress{ k, x, p.attempt, p.done });
	}
	return out;
}

// A MsgKind::record from a node, by why it is told: the anti-entropy's three (a digest, versions, others' records), or the
// sender's own record (record_in)
void Node::record_msg(const Msg &m, const ReturnPath &from)
{
	if (!layout.is_node(m.h.src))
		return;
	const uint16_t why = why_of(m.h);
	if (why == rec_digest)
		record_exchange_.digest_msg(m);
	else if (why == rec_versions || why == rec_versions2)
		record_exchange_.versions_msg(m);
	else if (why == rec_of)
		record_exchange_.records_of_msg(m);
	else
		record_in(m, from, why);
}

// The sender's own record (why: rec_periodic, rec_ready, rec_no): into the directory, and each request's part into its
// PeerRecords; a "no" is its answer to a pull of this node's too
void Node::record_in(const Msg &m, const ReturnPath &from, uint16_t why)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	RecordMsg r;
	if (!decode(m, r))
		return;
	const NodeRecord &rec = r.record;
	record_exchange_.learn(src, rec.shard, rec.ready, rec.version);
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
			record_exchange_.older_record(src);
		return;
	}
	directory_.taken(src, now);
	if (why == rec_ready)
		record_exchange_.ready_answer(src, rec.shard);
	for (const RequestStatus &s : rec.requests) {
		auto it = requests_.find(s.request_id);
		if (it == requests_.end())		// a record does not start a request here: its values and
			continue;		// its coordinator's polls do
		NodeRequest &c = it->second;
		if (s.over) {		// Drop, told on
			if (!c.over)
				over(c, src);
			continue;
		}
		if (s.attempt > c.attempt)
			follow(c, s.attempt);
		const uint64_t ago = s.done_ago_ms >= 0 ? ms_ns(s.done_ago_ms) : now;
		c.peers.record_in(src, PeerStatus{ s.attempt, s.done, s.can_progress, s.has_input, now, ago < now ? now - ago : 0,
						   s.for_pushing, e.shard >= 0 && layout.last_stage(e.shard), s.retained_stages });
		if (why == rec_no && m.h.request_id == s.request_id && s.attempt == c.attempt)
			pulling_.answer_in(c, from, rec.shard, s.can_progress, r.names, (int32_t)r.in_flight_ms);	// Pull: its answer to a pull of this node's
	}
}

// Assign, the node's side (Assignment::refuses): refused, the coordinator is answered with this node's record, as a poll's
// answer (the coordinator takes it as one); else this node moves
void Node::assign_msg(const Msg &m, const ReturnPath &from)
{
	AssignMsg asked;
	decode(m, asked);	// the stayers as far as they are whole
	const int q = asked.shard;
	if (q < 0 || q >= layout.S || q == assignment_.shard())
		return;
	if (assignment_.refuses(asked, can_progress_nodes(false))) {
		counts_.refused++;
		Msg a = transport_.msg(MsgKind::record, m.h.request_id);	// to the assigning coordinator: its request named
		RecordMsg no;
		no.why = rec_refuse;
		no.refused = q;
		no.record = own_record_.next_record(true, m.h.request_id);
		encode(a, no);
		transport_.answer(from, std::move(a), false);
		return;
	}
	counts_.moves++;
	log.logf("assigned to shard {} (was on {}) by {}", q, assignment_.shard(), m.h.src);
	const auto r = requests_.find(m.h.request_id);
	log.transition("Assign", m.h.request_id, r != requests_.end() ? r->second.attempt : 0, "shard={} by={}", q, m.h.src);
	move_to(q, assignment_.stores(q) ? -1 : asked.fetch_from);
}

// to another shard: every KV cache goes; the values and the checkpoints it holds stay (a value is taken from anyone who
// has it), their copies still to send go to none (Where: it no longer shares its shard's copies); the new record
// is told to the old neighbours too
void Node::move_to(int q, int from)
{
	std::vector<int> whom = leaving_shard();
	assignment_.move_to(q, from);
	told_moved(std::move(whom));
}

// This node leaves its shard (for another, or for none, its device holding a coordinator): every request's KV cache goes, and
// what it pushes of the shard; its values and checkpoints stay. The neighbours it leaves, to be told where it is now
// (told_moved) with those it comes to.
std::vector<int> Node::leaving_shard()
{
	std::vector<int> whom = own_record_.neighbours();
	for (auto &[k, c] : requests_) {
		drop_kv_cache(c);
		checkpoint_copies_.shard_left(c);
	}
	return whom;
}

void Node::told_moved(std::vector<int> whom)
{
	for (int n : own_record_.neighbours())
		if (std::find(whom.begin(), whom.end(), n) == whom.end())
			whom.push_back(n);
	record_exchange_.tell(rec_periodic, whom);
}

// The requests this node knows of and lacks, every poll period (it restarted, or heard of one only from its coordinator's
// polls, other nodes' messages or its requester's pulls): each pulled of the coordinators it hears, else of the other nodes
// of its shard. Any node may become a request's coordinator (protocol/succession.h), so every node needs the request itself;
// stage 0 waits for it as its next step's input too (next_input_missing).
void Node::requests_lacked()
{
	for (auto &[k, c] : requests_)
		for (int x : coordinator_role_.lacked_from(c))
			transport_.ask_to(x, request_pull(c));
}

// The coordinator's role (protocol/succession.h), every tick: a request this node has whole (it can be its coordinator), not
// over, whose coordinator its device does not hold, taken over when due (RequestCoordinators::takes_over), whether this node
// can be spared from its shard (Assignment::spare) judged once a tick, and only if asked
void Node::coordinator_role_due()
{
	int spare = -1;
	auto can_spare = [&] {
		if (spare < 0)
			spare = assignment_.spare(can_progress_nodes(true));
		return spare > 0;
	};
	for (auto &[k, c] : requests_)
		if (coordinator_role_.due(c, can_spare))
			take_coordinator_role(c);
}

// The coordinator's role taken over: its device holds the request's coordinator, from what this node has of the request
// (CoordinatorStart: every node has it), and this node leaves its shard first (as for an assignment) unless it is on none
void Node::take_coordinator_role(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	log.logf("request {}: no coordinator heard of for {:.3f} s (place {}): takes the coordinator's role over", c.id,
		 (now - c.coordinators.last()) / 1e9, c.coordinators.place());
	log.transition("TakeOver", c.id, c.attempt, "place={}", c.coordinators.place());
	CoordinatorStart s = coordinator_role_.start(c);
	if (assignment_.holds_coordinators())
		assignment_.coordinator_role_begins(c.id);
	else {
		std::vector<int> whom = leaving_shard();
		assignment_.coordinator_role_begins(c.id);
		told_moved(std::move(whom));
	}
	coordinator_host.coordinator_begins(now, std::move(s));
}

// Its device holds the request's coordinator no more: with none left, this node is back on the shard of its weights (ready
// at once if they are loaded, as when a load is done: it takes the requests' KV caches), and tells its neighbours
void Node::coordinator_role_ends(uint32_t request_id)
{
	if (assignment_.coordinator_role_ends(request_id) && !assignment_.holds_coordinators())
		record_exchange_.tell(assignment_.ready() ? rec_ready : rec_periodic, own_record_.neighbours());
}

void Node::coordinator_ended(uint64_t t, uint32_t request_id)
{
	clock_.event_at(t);
	log.logf("request {}: its coordinator here is done", request_id);
	const auto r = requests_.find(request_id);
	log.transition("EndCoordinatorRole", request_id, r != requests_.end() ? r->second.attempt : 0);
	coordinator_role_ends(request_id);
}

// Stay on one shard: a load done (of the load epoch it was in), or not; a shard its storage now holds
void Node::loaded(uint64_t t, uint32_t load_epoch, bool ok)
{
	clock_.event_at(t);
	if (load_epoch != assignment_.load_epoch())
		return;
	if (!ok) {
		if (assignment_.load_failed())
			move_to(layout.home(id), -1);
		return;
	}
	assignment_.loaded();
	if (assignment_.ready())
		record_exchange_.tell(rec_ready, own_record_.neighbours());	// and their records back at once
}

void Node::stored(uint64_t t, int shard)
{
	clock_.event_at(t);
	assignment_.stored(shard);
}

}	// namespace protocol
