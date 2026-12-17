// The node's records and assignments (node.h): the records that come, taken into the directory (and what they say of
// each request into its PeerProgress), the directory's anti-entropy (directory.h), an assignment taken or refused,
// the client's role taken over and held no more (succession.h), and a shard loaded. Membership holds what is this
// node's own (membership.h); the directory what it has of the others; the core here hands each its part, in order,
// and sends.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstring>

#include "protocol/succession.h"

using namespace base;

namespace protocol {

// Anti-entropy: every poll period, one node picked at random is told the digest of the versions of the records here
void Node::versions_due()
{
	if (lay.N < 2)
		return;
	const int n = directory_.digest_to();
	Msg m = transport_.msg(K_RECORD);
	m.h.flags = REC_DIGEST;
	WireWriter w;
	for (int g = 0; g < directory_.groups(); g++)
		w.put<uint64_t>(directory_.digest(g, membership_.version()));
	m.data = std::move(w.d);
	transport_.to(n, std::move(m), false);
}

// Told another node's digest: this node's versions of the groups whose digests differ go back
void Node::digest_msg(const Msg &m)
{
	WireReader r(m.data);
	std::vector<int> differ;
	for (int g = 0; g < directory_.groups(); g++) {
		const uint64_t theirs = r.get<uint64_t>();
		if (!r.ok)
			return;
		if (theirs != directory_.digest(g, membership_.version()))
			differ.push_back(g);
	}
	if (differ.empty())
		return;
	Msg a = transport_.msg(K_RECORD);
	a.h.flags = REC_VERSIONS;
	a.data = directory_.versions(directory_.answered(differ, link.datagram_max), membership_.version());
	transport_.to(m.h.src, std::move(a), false);
}

// Told the versions another node has of some groups: the records of them this node has newer go back to it
// (REC_OF, as many as a datagram holds); of the groups where it has some newer, this node's versions go back
// too (REC_VERSIONS2), unless they were themselves an answer.
void Node::versions_msg(const Msg &m)
{
	WireReader r(m.data);
	WireWriter w;
	int k = 0;
	std::vector<int> older;
	uint64_t seen = 0;
	w.put<int32_t>(0);
	const int32_t n = r.get<int32_t>();
	for (int i = 0; i < n && r.ok; i++) {
		const int32_t g = r.get<int32_t>();
		if (!r.ok || g < 0 || g >= directory_.groups())
			return;
		bool newer = false;
		for (int x = g * DIGEST_GROUP; x < std::min(lay.N, (g + 1) * DIGEST_GROUP); x++) {
			const uint64_t theirs = r.get<uint64_t>(), mine = directory_.version_of(x, membership_.version());
			if (!r.ok)
				return;
			if (x == id && theirs > mine)	// a record of an earlier life of this node
				seen = std::max(seen, theirs);
			newer = newer || theirs > mine;
			if (mine <= theirs || w.d.size() + 20 > (size_t)link.datagram_max)
				continue;
			w.put<int32_t>(x);
			w.put<int32_t>(x == id ? membership_.shard() : directory_[x].shard);
			w.put<uint32_t>(x == id ? membership_.ready() : directory_[x].ready);
			w.put<uint64_t>(mine);
			k++;
		}
		if (newer)
			older.push_back(g);
	}
	if (seen)
		membership_.learnt_self(seen);
	if (k) {
		memcpy(w.d.data(), &k, 4);
		Msg a = transport_.msg(K_RECORD);
		a.h.flags = REC_OF;
		a.data = std::move(w.d);
		transport_.to(m.h.src, std::move(a), false);
	}
	if (!older.empty() && m.h.flags == REC_VERSIONS) {
		Msg a = transport_.msg(K_RECORD);
		a.h.flags = REC_VERSIONS2;
		a.data = directory_.versions(Directory::fitting(older, 0, link.datagram_max), membership_.version());
		transport_.to(m.h.src, std::move(a), false);
	}
}

// Node x became ready on shard q (REC_READY). It is told this node's record, and the records this node has of
// the nodes on q's neighbouring shards, as many as a datagram holds (REC_OF, step 1): within a round trip, not
// a poll period, it knows its neighbours (who pushes, how far each is), and tells its record to those it did
// not know (records_of_msg), which then push to it
void Node::ready_answer(int x, int32_t q)
{
	membership_.tell(REC_PERIODIC, { x });
	if (q < 0 || q >= lay.S)
		return;
	WireWriter w;
	w.put<int32_t>(0);
	int k = 0;
	for (int y : directory_.neighbours(q)) {
		if (y == x || !directory_[y].version || !directory_[y].ready)
			continue;
		if (w.d.size() + 20 > (size_t)link.datagram_max)
			break;
		w.put<int32_t>(y);
		w.put<int32_t>(directory_[y].shard);
		w.put<uint32_t>(directory_[y].ready);
		w.put<uint64_t>(directory_[y].version);
		k++;
	}
	if (!k)
		return;
	memcpy(w.d.data(), &k, 4);
	Msg a = transport_.msg(K_RECORD);
	a.h.flags = REC_OF;
	a.h.step = 1;
	a.data = std::move(w.d);
	transport_.to(x, std::move(a), false);
}

// other nodes' records passed on, unchanged; the newer version counts. In answer to this node's REC_READY
// (step 1): those it did not have on its neighbouring shards are told its record
void Node::records_of_msg(const Msg &m)
{
	WireReader r(m.data);
	const int32_t k = r.get<int32_t>();
	uint64_t seen = 0;
	for (int i = 0; i < k && r.left >= 20; i++) {
		const int32_t x = r.get<int32_t>(), s = r.get<int32_t>();
		const bool rd = r.get<uint32_t>() != 0;
		const uint64_t v = r.get<uint64_t>();
		if (x != id) {
			const bool fresh = directory_[x].version == 0;
			learn(x, s, rd, v);
			if (fresh && m.h.step == 1 && membership_.ready() && rd && s >= 0 && s < lay.S) {
				const std::vector<int> nb = directory_.neighbours(membership_.shard());
				if (std::find(nb.begin(), nb.end(), x) != nb.end())
					membership_.tell(REC_PERIODIC, { x });
			}
			continue;
		}
		// this node's own record, as another node has it
		const uint64_t told = m.h.attempt;	// in answer to an older record: its counter + 1
		if (membership_.earlier_life(v, s, rd, told))
			seen = std::max(seen, v);
	}
	if (seen)
		membership_.learnt_self(seen);
}

// A node whose record here is newer than the one it told, or of its version but not the same, is told the
// one here (REC_OF, with its counter), once a poll period at most
void Node::older_record(int src)
{
	const uint64_t now = clock_.now();
	if (!directory_.tells_older(src, now, ms_ns(set.poll_ms)))
		return;
	const DirectoryEntry &e = directory_[src];
	counts_.told_older++;
	WireWriter w;
	w.put<int32_t>(1);
	w.put<int32_t>(src);
	w.put<int32_t>(e.shard);
	w.put<uint32_t>(e.ready);
	w.put<uint64_t>(e.version);
	Msg a = transport_.msg(K_RECORD);
	a.h.flags = REC_OF;
	a.h.attempt = (uint64_t)e.counter + 1;
	a.data = std::move(w.d);
	transport_.to(src, std::move(a), false);
}

// Node x's record into the directory. A newer version means the node has since moved, restarted or
// loaded its shard: it holds no state of the time of its last record, and what that record said of its
// progress, on the shard it was on, no longer counts.
void Node::learn(int x, int32_t shard, bool ready, uint64_t version)
{
	if (directory_.learn(x, shard, ready, version))
		for (auto &[k, c] : requests_)
			c.peers.forget(x);
}

void Node::record_msg(const Msg &m, const ReturnPath &from)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	if (!lay.is_node(src))
		return;
	if (m.h.flags == REC_DIGEST) {
		digest_msg(m);
		return;
	}
	if (m.h.flags == REC_VERSIONS || m.h.flags == REC_VERSIONS2) {
		versions_msg(m);
		return;
	}
	if (m.h.flags == REC_OF) {
		records_of_msg(m);
		return;
	}
	NodeRecord rec;
	std::vector<ValueName> names;
	if (!unpack_record(m.data, rec, names))
		return;
	learn(src, rec.shard, rec.ready, rec.version);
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
			older_record(src);
		return;
	}
	directory_.taken(src, now);
	if (m.h.flags == REC_READY)
		ready_answer(src, rec.shard);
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
		c.peers.record_in(src, PeerStatus{ s.attempt, s.done, s.usable, s.has_input, s.getting, now,
						   membership_.usable(c) ? c.state.done() : NO_STATE, s.catching,
						   e.shard >= 0 && lay.last_stage(e.shard), s.top });
		if (m.h.flags == REC_NO && m.h.req_id == s.req_id && s.attempt == c.attempt)
			pulling_.answer_in(c, from, rec.shard, s.usable, names, m.h.aux);	// Pull: its answer to a pull of this node's
	}
}

// Assign, the node's side (Membership::refuses): refused, the client is answered with this node's record, as a poll's
// answer (the client takes it as one); else this node moves
void Node::assign_msg(const Msg &m, const ReturnPath &from)
{
	const Assignment asked = assign_of(m.h);
	const int q = asked.shard;
	if (q < 0 || q >= lay.S || q == membership_.shard())
		return;
	std::vector<StayingNode> keep;
	unpack_keep(m.data, keep);
	if (membership_.refuses(asked, keep)) {
		counts_.refused++;
		Msg a = transport_.msg(K_RECORD, m.h.req_id);	// to the assigning client: its request named
		a.h.flags = REC_REFUSE;
		a.h.to = q;
		a.data = pack_record(membership_.next_record(true, m.h.req_id));
		transport_.answer(from, std::move(a), false);
		return;
	}
	counts_.moves++;
	log.logf("assigned to shard %d (was on %d) by %d", q, membership_.shard(), m.h.src);
	move_to(q, membership_.stores(q) ? -1 : asked.fetch_from);
}

// to another shard: every state goes; the checkpoints it holds stay (Drop: any_holder; without it those of the shard
// left go unless the node stores it by the layout: it is no longer a giver of it), their copies still to push go to
// none (Take and keep: it is no longer its shard's pusher); the new record is told to the old neighbours too
void Node::move_to(int q, int from)
{
	std::vector<int> whom = leaving_shard(q);
	membership_.move_to(q, from);
	told_moved(std::move(whom));
}

// This node leaves its shard for shard q (-1: none, its device holding a client): every request's state goes, and what
// it pushes of the shard; the shard's checkpoints too unless it still gives them (Layout::gives_checkpoint). The
// neighbours it leaves, to be told where it is now (told_moved) with those it comes to.
std::vector<int> Node::leaving_shard(int q)
{
	std::vector<int> whom = directory_.neighbours(membership_.shard());
	for (auto &[k, c] : requests_) {
		drop_state(c, true);
		shard_left(c);
	}
	if (!set.any_holder && membership_.shard() != q && !lay.gives_checkpoint(id, q, membership_.shard()))
		checkpoints_.drop_shard(membership_.shard());
	return whom;
}

void Node::told_moved(std::vector<int> whom)
{
	for (int n : directory_.neighbours(membership_.shard()))
		if (std::find(whom.begin(), whom.end(), n) == whom.end())
			whom.push_back(n);
	membership_.tell(REC_PERIODIC, whom);
}

// The requests this node knows of and lacks, every poll period (it restarted, or heard of one only from its client's
// polls, other nodes' messages or its requester's pulls): each pulled of the clients it hears, else of the other nodes
// of its shard. Any node may become a request's client (protocol/succession.h), so every node needs the request itself;
// stage 0 waits for it as its next step's input too (NodeRequest::next_input_missing).
void Node::requests_lacked()
{
	const uint64_t now = clock_.now();
	for (auto &[k, c] : requests_) {
		if (c.over || c.shape.has_request())
			continue;
		std::vector<int> whom = c.clients.heard_within(now, ms_ns(set.gone_ms));
		if (whom.empty() && membership_.shard() >= 0)
			for (int x : directory_.holders(membership_.shard()))
				if (x != id && contacts_.there(x, now))
					whom.push_back(x);
		for (int x : whom)
			transport_.ask_to(x, request_pull(c));
	}
}

// The client's role (protocol/succession.h), every tick: a request this node has whole (it can be its client), not
// over, whose client its device does not hold, of which it has heard no client for its time (takes_over_at, woken
// then): taken over if this node can be spared from its shard (Membership::spare), judged once a tick
void Node::client_role_due()
{
	const uint64_t round = poll_round_ns(lay, link, set);
	int spare = -1;
	for (auto &[k, c] : requests_) {
		if (c.over || !c.shape.has_request() || membership_.holds_client(k) ||
		    !clock_.reached(c.clients.takes_over_at(ms_ns(set.gone_ms), round)))
			continue;
		if (spare < 0)
			spare = membership_.spare();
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
	ClientStart s;
	s.req_id = c.id;
	s.request = c.shape.request();
	s.request.tokens = c.tokens_in_order();
	s.attempt = c.attempt;
	s.common = c.common.common();
	s.below = c.common.below();
	if (membership_.holds_clients())
		membership_.client_role_begins(c.id);
	else {
		std::vector<int> whom = leaving_shard(-1);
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
		membership_.tell(membership_.ready() ? REC_READY : REC_PERIODIC, directory_.neighbours(membership_.shard()));
}

void Node::client_ended(uint64_t t, uint32_t req_id)
{
	clock_.event_at(t);
	log.logf("request %u: its client here is done", req_id);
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
}

void Node::stored(uint64_t t, int shard)
{
	clock_.event_at(t);
	membership_.stored(shard);
}

}	// namespace protocol
