// The node's records and assignments (node.h): the records that come, taken into the directory (and what they say of
// each request into its PeerRecords), the directory's anti-entropy (directory.h), an assignment taken or refused,
// the client's role taken over and held no more (succession.h), and a shard loaded. Membership holds what is this
// node's own (membership.h); the directory what it has of the others; the core here hands each its part, in order,
// and sends.
#include "protocol/node/node.h"

#include <algorithm>

using namespace base;

namespace protocol {

std::vector<StayingNode> Node::usable_states(bool peers) const
{
	std::vector<StayingNode> out;
	for (const auto &[k, c] : requests_) {
		if (c.over)
			continue;
		if (c.state.usable(membership_.ready(), c.wait))
			out.push_back(StayingNode{ k, id, c.attempt, c.state.done() });
		if (peers)
			for (const auto &[x, p] : c.peers.all())
				if (x != id && p.usable && p.attempt == c.attempt)
					out.push_back(StayingNode{ k, x, p.attempt, p.done });
	}
	return out;
}

// A K_RECORD from a node, by why it is told: the anti-entropy's three (a digest, versions, others' records), or the
// sender's own record (record_in)
void Node::record_msg(const Msg &m, const ReturnPath &from)
{
	if (!lay.is_node(m.h.src))
		return;
	const uint16_t why = why_of(m.h);
	if (why == REC_DIGEST)
		record_exchange_.digest_msg(m);
	else if (why == REC_VERSIONS || why == REC_VERSIONS2)
		record_exchange_.versions_msg(m);
	else if (why == REC_OF)
		record_exchange_.records_of_msg(m);
	else
		record_in(m, from, why);
}

// The sender's own record (why: REC_PERIODIC, REC_READY, REC_NO): into the directory, and each request's part into its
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
	if (why == REC_READY)
		record_exchange_.ready_answer(src, rec.shard);
	for (const RequestStatus &s : rec.requests) {
		auto it = requests_.find(s.req_id);
		if (it == requests_.end())		// a record does not start a request here: its values and
			continue;		// its client's polls do
		NodeRequest &c = it->second;
		if (s.over) {		// Drop, told on
			if (!c.over)
				over(c, src);
			continue;
		}
		if (s.attempt > c.attempt)
			new_attempt(c, s.attempt);
		c.peers.record_in(src, PeerStatus{ s.attempt, s.done, s.usable, s.has_input, now,
						   c.state.usable(membership_.ready(), c.wait) ? c.state.done() : NO_STATE, s.catching,
						   e.shard >= 0 && lay.last_stage(e.shard), s.kept_stages });
		if (why == REC_NO && m.h.req_id == s.req_id && s.attempt == c.attempt)
			pulling_.answer_in(c, from, rec.shard, s.usable, r.names, (int32_t)r.coming_ms);	// Pull: its answer to a pull of this node's
	}
}

// Assign, the node's side (Membership::refuses): refused, the client is answered with this node's record, as a poll's
// answer (the client takes it as one); else this node moves
void Node::assign_msg(const Msg &m, const ReturnPath &from)
{
	AssignMsg asked;
	decode(m, asked);	// the stayers as far as they are whole
	const int q = asked.shard;
	if (q < 0 || q >= lay.S || q == membership_.shard())
		return;
	if (membership_.refuses(asked, usable_states(false))) {
		counts_.refused++;
		Msg a = transport_.msg(K_RECORD, m.h.req_id);	// to the assigning client: its request named
		RecordMsg no;
		no.why = REC_REFUSE;
		no.refused = q;
		no.record = own_record_.next_record(true, m.h.req_id);
		encode(a, no);
		transport_.answer(from, std::move(a), false);
		return;
	}
	counts_.moves++;
	log.logf("assigned to shard %d (was on %d) by %d", q, membership_.shard(), m.h.src);
	const auto r = requests_.find(m.h.req_id);
	log.transition("Assign", m.h.req_id, r != requests_.end() ? r->second.attempt : 0, "shard=%d by=%d", q, m.h.src);
	move_to(q, membership_.stores(q) ? -1 : asked.fetch_from);
}

// to another shard: every state goes; the values and the checkpoints it holds stay (a value is taken from anyone who
// has it), their copies still to push go to none (Take and keep: it is no longer its shard's pusher); the new record
// is told to the old neighbours too
void Node::move_to(int q, int from)
{
	std::vector<int> whom = leaving_shard();
	membership_.move_to(q, from);
	told_moved(std::move(whom));
}

// This node leaves its shard (for another, or for none, its device holding a client): every request's state goes, and
// what it pushes of the shard; its values and checkpoints stay. The neighbours it leaves, to be told where it is now
// (told_moved) with those it comes to.
std::vector<int> Node::leaving_shard()
{
	std::vector<int> whom = own_record_.neighbours();
	for (auto &[k, c] : requests_) {
		drop_state(c);
		pushing_.shard_left(c);
	}
	return whom;
}

void Node::told_moved(std::vector<int> whom)
{
	for (int n : own_record_.neighbours())
		if (std::find(whom.begin(), whom.end(), n) == whom.end())
			whom.push_back(n);
	record_exchange_.tell(REC_PERIODIC, whom);
}

// The requests this node knows of and lacks, every poll period (it restarted, or heard of one only from its client's
// polls, other nodes' messages or its requester's pulls): each pulled of the clients it hears, else of the other nodes
// of its shard. Any node may become a request's client (protocol/succession.h), so every node needs the request itself;
// stage 0 waits for it as its next step's input too (next_input_missing).
void Node::requests_lacked()
{
	for (auto &[k, c] : requests_)
		for (int x : client_role_.lacked_from(c))
			transport_.ask_to(x, request_pull(c));
}

// The client's role (protocol/succession.h), every tick: a request this node has whole (it can be its client), not
// over, whose client its device does not hold, of which it has heard no client for its time (takes_over_at, woken
// then): taken over if this node can be spared from its shard (Membership::spare), judged once a tick
void Node::client_role_due()
{
	int spare = -1;
	for (auto &[k, c] : requests_) {
		if (!client_role_.due(c))
			continue;
		if (spare < 0)
			spare = membership_.spare(usable_states(true));
		if (spare)
			take_client_role(c);
	}
}

// The client's role taken over: its device holds the request's client, from what this node has of the request
// (ClientStart: every node has it), and this node leaves its shard first (as for an assignment) unless it is on none
void Node::take_client_role(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	log.logf("request %u: no client heard of for %.3f s (place %d): takes the client's role over", c.id,
		 (now - c.clients.last()) / 1e9, c.clients.place());
	log.transition("TakeOver", c.id, c.attempt, "place=%d", c.clients.place());
	ClientStart s = client_role_.start(c);
	if (membership_.holds_clients())
		membership_.client_role_begins(c.id);
	else {
		std::vector<int> whom = leaving_shard();
		membership_.client_role_begins(c.id);
		told_moved(std::move(whom));
	}
	client_host.client_begins(now, std::move(s));
}

// Its device holds the request's client no more: with none left, this node is back on the shard of its weights (ready
// at once if they are loaded, as when a load is done: it takes the requests' states), and tells its neighbours
void Node::client_role_ends(uint32_t req_id)
{
	if (membership_.client_role_ends(req_id) && !membership_.holds_clients())
		record_exchange_.tell(membership_.ready() ? REC_READY : REC_PERIODIC, own_record_.neighbours());
}

void Node::client_ended(uint64_t t, uint32_t req_id)
{
	clock_.event_at(t);
	log.logf("request %u: its client here is done", req_id);
	const auto r = requests_.find(req_id);
	log.transition("EndClientRole", req_id, r != requests_.end() ? r->second.attempt : 0);
	client_role_ends(req_id);
}

// Stay on one shard: a load done (of the load epoch it was in), or not; a shard its storage now holds
void Node::loaded(uint64_t t, uint32_t load_epoch, bool ok)
{
	clock_.event_at(t);
	if (load_epoch != membership_.load_epoch())
		return;
	if (!ok) {
		if (membership_.load_failed())
			move_to(lay.home(id), -1);
		return;
	}
	membership_.loaded();
	if (membership_.ready())
		record_exchange_.tell(REC_READY, own_record_.neighbours());	// and their records back at once
}

void Node::stored(uint64_t t, int shard)
{
	clock_.event_at(t);
	membership_.stored(shard);
}

}	// namespace protocol
