// The node's records and assignments (node.h): the records that come, taken into the directory (and what they say of
// each request into its PeerRecords), the directory's anti-entropy (directory.h), an assignment taken or refused,
// the client's role taken over and held no more (succession.h), and a shard loaded. Membership holds what is this
// node's own (membership.h); the directory what it has of the others; the core here hands each its part, in order,
// and sends.
#include "protocol/node/node.h"

#include <algorithm>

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
	set_why(m.h, REC_DIGEST);
	std::vector<uint64_t> digests;
	for (int g = 0; g < directory_.groups(); g++)
		digests.push_back(directory_.digest(g, membership_.version()));
	m.data = pack_digest(digests);
	transport_.to(n, std::move(m), false);
}

// Told another node's digest: this node's versions of the groups whose digests differ go back
void Node::digest_msg(const Msg &m)
{
	std::vector<uint64_t> theirs;
	if (!unpack_digest(m.data, directory_.groups(), theirs))
		return;
	std::vector<int> differ;
	for (int g = 0; g < directory_.groups(); g++)
		if (theirs[g] != directory_.digest(g, membership_.version()))
			differ.push_back(g);
	if (differ.empty())
		return;
	Msg a = transport_.msg(K_RECORD);
	set_why(a.h, REC_VERSIONS);
	a.data = pack_versions(directory_.versions(directory_.answered(differ, link.datagram_max), membership_.version()));
	transport_.to(m.h.src, std::move(a), false);
}

// Told the versions another node has of some groups: the records of them this node has newer go back to it
// (REC_OF, as many as a datagram holds); of the groups where it has some newer, this node's versions go back
// too (REC_VERSIONS2), unless they were themselves an answer.
void Node::versions_msg(const Msg &m)
{
	std::vector<GroupVersions> gs;
	if (!unpack_versions(m.data, lay.N, gs))
		return;
	const size_t room = records_of_room(link.datagram_max);
	std::vector<RecordOf> newer_here;
	std::vector<int> older;
	uint64_t seen = 0;
	for (const GroupVersions &g : gs) {
		bool newer = false;
		for (size_t i = 0; i < g.versions.size(); i++) {
			const int x = g.group * DIGEST_GROUP + (int)i;
			const uint64_t theirs = g.versions[i], mine = directory_.version_of(x, membership_.version());
			if (x == id && theirs > mine)	// a record of an earlier life of this node
				seen = std::max(seen, theirs);
			newer = newer || theirs > mine;
			if (mine <= theirs || newer_here.size() >= room)
				continue;
			newer_here.push_back(x == id ? RecordOf{ x, membership_.shard(), membership_.ready(), mine }
						     : RecordOf{ x, directory_[x].shard, directory_[x].ready, mine });
		}
		if (newer)
			older.push_back(g.group);
	}
	if (seen)
		learnt_self(seen);
	if (!newer_here.empty()) {
		Msg a = transport_.msg(K_RECORD);
		set_why(a.h, REC_OF);
		a.data = pack_records_of(newer_here);
		transport_.to(m.h.src, std::move(a), false);
	}
	if (!older.empty() && why_of(m.h) == REC_VERSIONS) {
		Msg a = transport_.msg(K_RECORD);
		set_why(a.h, REC_VERSIONS2);
		a.data = pack_versions(directory_.versions(Directory::fitting(older, 0, link.datagram_max), membership_.version()));
		transport_.to(m.h.src, std::move(a), false);
	}
}

// Node x became ready on shard q (REC_READY). It is told this node's record, and the records this node has of
// the nodes on q's neighbouring shards, as many as a datagram holds (REC_OF, step 1): within a round trip, not
// a poll period, it knows its neighbours (who pushes, how far each is), and tells its record to those it did
// not know (records_of_msg), which then push to it
void Node::ready_answer(int x, int32_t q)
{
	own_record_.tell(REC_PERIODIC, { x });
	if (q < 0 || q >= lay.S)
		return;
	const size_t room = records_of_room(link.datagram_max);
	std::vector<RecordOf> rs;
	for (int y : directory_.neighbours(q)) {
		if (y == x || !directory_[y].version || !directory_[y].ready)
			continue;
		if (rs.size() >= room)
			break;
		rs.push_back(RecordOf{ y, directory_[y].shard, directory_[y].ready, directory_[y].version });
	}
	if (rs.empty())
		return;
	Msg a = transport_.msg(K_RECORD);
	set_why(a.h, REC_OF);
	set_answers_ready(a.h);
	a.data = pack_records_of(rs);
	transport_.to(x, std::move(a), false);
}

// other nodes' records passed on, unchanged; the newer version counts. In answer to this node's REC_READY
// (step 1): those it did not have on its neighbouring shards are told its record
void Node::records_of_msg(const Msg &m)
{
	uint64_t seen = 0;
	for (const RecordOf &o : unpack_records_of(m.data)) {
		const int32_t x = o.node, s = o.shard;
		const bool rd = o.ready;
		const uint64_t v = o.version;
		if (x != id) {
			const bool fresh = directory_[x].version == 0;
			learn(x, s, rd, v);
			if (fresh && answers_ready(m.h) && membership_.ready() && rd && s >= 0 && s < lay.S) {
				const std::vector<int> nb = directory_.neighbours(membership_.shard());
				if (std::find(nb.begin(), nb.end(), x) != nb.end())
					own_record_.tell(REC_PERIODIC, { x });
			}
			continue;
		}
		// this node's own record, as another node has it
		if (own_record_.earlier_life(v, s, rd, counter_here(m.h)))
			seen = std::max(seen, v);
	}
	if (seen)
		learnt_self(seen);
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
	Msg a = transport_.msg(K_RECORD);
	set_why(a.h, REC_OF);
	set_counter_here(a.h, e.counter);
	a.data = pack_records_of({ RecordOf{ src, e.shard, e.ready, e.version } });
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

// A record of an earlier life of this node is newer than its own (OwnRecord::earlier_life): it takes the incarnation
// after (Membership::learnt_self), and tells its neighbours
void Node::learnt_self(uint64_t seen)
{
	membership_.learnt_self(seen);
	own_record_.tell(REC_PERIODIC, directory_.neighbours(membership_.shard()));
}

std::vector<StayingNode> Node::usable_states(bool peers) const
{
	std::vector<StayingNode> out;
	for (const auto &[k, c] : requests_) {
		if (c.over)
			continue;
		if (c.usable(membership_.facts()))
			out.push_back(StayingNode{ k, id, c.state.done() });
		if (peers)
			for (const auto &[x, p] : c.peers.all())
				if (x != id && p.done != NO_STATE)
					out.push_back(StayingNode{ k, x, p.done });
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
		digest_msg(m);
	else if (why == REC_VERSIONS || why == REC_VERSIONS2)
		versions_msg(m);
	else if (why == REC_OF)
		records_of_msg(m);
	else
		record_in(m, from, why);
}

// The sender's own record (why: REC_PERIODIC, REC_READY, REC_NO): into the directory, and each request's part into its
// PeerRecords; a "no" is its answer to a pull of this node's too
void Node::record_in(const Msg &m, const ReturnPath &from, uint16_t why)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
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
	if (why == REC_READY)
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
		c.peers.record_in(src, PeerStatus{ s.done, s.start_state, s.must_start_over, now,
						   c.state.held() ? c.state.done() : NO_STATE, s.catching,
						   e.shard >= 0 && lay.last_stage(e.shard) });
		if (why == REC_NO && m.h.req_id == s.req_id)
			pulling_.answer_in(c, from, rec.shard, s.done != NO_STATE, names, coming_ms(m.h));	// Pull: its answer to a pull of this node's
		conclude_recovery(c);	// what the hold rule says now, on what this record says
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
	if (membership_.refuses(asked, keep, usable_states(false))) {
		counts_.refused++;
		Msg a = transport_.msg(K_RECORD, m.h.req_id);	// to the assigning client: its request named
		set_why(a.h, REC_REFUSE);
		set_refused(a.h, q);
		a.data = pack_record(own_record_.next_record(true, m.h.req_id));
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
	own_record_.tell(REC_PERIODIC, whom);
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
	log.tracef("client-role req=%u why=take place=%d", c.id, c.clients.place());
	ClientStart s;
	s.req_id = c.id;
	s.request = c.shape.request();
	s.request.tokens = c.tokens_in_order();
	s.attempt = c.attempt;
	s.common = s.below = c.common.common();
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
		own_record_.tell(membership_.ready() ? REC_READY : REC_PERIODIC, directory_.neighbours(membership_.shard()));
}

void Node::client_ended(uint64_t t, uint32_t req_id)
{
	clock_.event_at(t);
	log.logf("request %u: its client here is done", req_id);
	log.tracef("client-role req=%u why=done", req_id);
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
		own_record_.tell(REC_READY, directory_.neighbours(membership_.shard()));	// and their records back at once
}

void Node::stored(uint64_t t, int shard)
{
	clock_.event_at(t);
	membership_.stored(shard);
}

// ---- The rules: what the evidence says

// What this node's evidence says of request c (Evidence: the model's world as this node has it). Of its own shard: the
// states in the memory of the nodes on it that are there (its own, and those their records say), the checkpoints of it
// its storage holds and those the client told it holders of (one every holder there said it has not left out), and its
// front the farthest of those. Of the other shards: their front, their start state and whether they must start over,
// by the records of the nodes on them it has (its neighbours') and by what the client's polls told on of every stage
// (a stage's used_after and farthest front stand for its shards': all the rules read of another stage), the lower
// start state and the farther front of the two. Of its stage's output (what it hands on with its all-reduce sums: one
// value of the model, need.cpp), a step is held (sums) when this node holds it, or a node of the stage that is there
// has done it (it keeps it while it is needed), unless every node there said it has not
// (StateRecovery::outputs_held_by_none): that none holds a value is concluded only once they were asked, at every
// stage. Of its shard's partial sums alike. At the last stage the tokens it has stand for the steps whose tokens are
// not collected yet (those of the steps before are the client's, and say nothing of the stage's sums). Of the steps
// the common checkpoint covers none is needed, and none is looked at. A node not ready holds nothing (on no shard).
Evidence Node::build_evidence(const NodeRequest &c) const
{
	const uint64_t now = clock_.now();
	Evidence ev;
	ev.G = lay.G;
	ev.P = lay.P;
	if (c.shape.last() >= 0)
		ev.steps = c.shape.last() + 1;
	ev.collected = std::max(c.peers.collected(), c.shape.M() >= 1 ? c.shape.M() - 1 : 0);
	ev.ended = c.over;
	ev.common = c.common.common();
	ev.front.assign((size_t)lay.S, -1);
	ev.start_state.assign((size_t)lay.S, NO_STATE);
	ev.must_start_over.assign((size_t)lay.S, false);
	ev.shard = membership_.ready() ? membership_.shard() : -1;
	if (c.state.held())
		ev.mine = c.state.done();
	auto lower = [](int32_t &a, int32_t b) {
		if (b != NO_STATE && (a == NO_STATE || b < a))
			a = b;
	};
	const std::vector<StageFronts> &told = c.peers.stages();
	for (int g = 0; g < lay.G && g < (int)told.size(); g++) {
		const int used_after_rank = ev.shard >= 0 && lay.P > 1 && ev.shard == lay.shard(g, 0) ? 1 : 0;	// not on its own shard
		for (int r = 0; r < lay.P; r++) {
			ev.front[(size_t)lay.shard(g, r)] = told[(size_t)g].farthest_front;
			if (r == used_after_rank)
				lower(ev.start_state[(size_t)lay.shard(g, r)], told[(size_t)g].used_after);
		}
	}
	for (int32_t q : c.peers.shards_must_start_over())
		if (q >= 0 && q < lay.S)
			ev.must_start_over[(size_t)q] = true;
	const int g = ev.shard >= 0 ? lay.stage(ev.shard) : -1;
	int32_t stage_done = ev.mine == NO_STATE ? -1 : ev.mine, shard_done = stage_done;
	for (const auto &[x, p] : c.peers.all()) {
		const DirectoryEntry &e = directory_[x];
		if (x == id || e.shard < 0 || e.shard >= lay.S || !e.ready || !contacts_.there(x, now))
			continue;
		const size_t q = (size_t)e.shard;
		if (p.done != NO_STATE) {
			ev.front[q] = std::max(ev.front[q], p.done);
			if (e.shard == ev.shard) {
				ev.memory.insert(p.done);
				shard_done = std::max(shard_done, p.done);
			}
			if (lay.stage(e.shard) == g)
				stage_done = std::max(stage_done, p.done);
		}
		lower(ev.start_state[q], p.start_state);
		ev.must_start_over[q] = ev.must_start_over[q] || p.must_start_over;
	}
	// what the last stage has done, as heard from anything (its records, the values that say it, the tokens the client
	// collected): as far as its shards have been; and every shard's storage holds the common checkpoint
	if (const int32_t top = c.peers.top(); top >= 0)
		for (int r = 0; r < lay.P; r++)
			ev.front[(size_t)lay.shard(lay.G - 1, r)] = std::max(ev.front[(size_t)lay.shard(lay.G - 1, r)], top);
	for (int32_t &f : ev.front)
		f = std::max(f, ev.common);
	if (ev.shard < 0)
		return ev;
	const size_t own = (size_t)ev.shard;
	if (ev.mine != NO_STATE)
		ev.memory.insert(ev.mine);
	if (const StoredCheckpoints::Held *held = checkpoints_.of(c.id))
		for (const auto &[k, x] : *held)
			if (k.first == ev.shard)
				ev.storage.insert(k.second);
	for (const auto &[t, xs] : c.recovery.told())
		if (t >= 0 && !c.recovery.dead_checkpoint(t, membership_.facts()))
			ev.storage.insert(t);
	ev.front[own] = -1;	// its own shard's as it knows it (Need works out its start and whether it must start over)
	for (const std::set<int32_t> *in : { &ev.memory, &ev.storage })
		if (!in->empty())
			ev.front[own] = std::max(ev.front[own], *in->rbegin());
	ev.start_state[own] = NO_STATE;
	ev.must_start_over[own] = false;
	const bool last = g == lay.G - 1;
	const int32_t lo = std::max(ev.common + 1, 0);
	const std::set<int32_t> &held_by_none = c.recovery.outputs_held_by_none();
	for (int32_t k = lo; k <= stage_done; k++)
		if (!held_by_none.count(k))
			ev.sums.insert(k);
	if (last) {
		for (auto it = c.kept.tokens().lower_bound(std::max(lo, ev.collected)); it != c.kept.tokens().end(); ++it)
			if (it->second.token != NO_TOKEN)
				ev.sums.insert(it->first);
	}
	if (lay.P > 1)
		for (int32_t k = lo; k <= shard_done; k++)
			if (!held_by_none.count(k))
				ev.parts.insert(k);
	c.kept.each([&](const ValueName &n, const Value &) {
		if (n.step < lo)
			return;
		if (n.kind == V_HIDDEN && n.at == g)
			ev.sums.insert(n.step);
		else if (lay.P > 1 && n.kind == V_PARTIAL && n.allreduce != HEAD_ALLREDUCE && n.at == ev.shard)
			ev.parts.insert(n.step);
	});
	return ev;
}

}	// namespace protocol
