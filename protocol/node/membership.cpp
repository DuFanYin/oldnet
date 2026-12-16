// Where a node is (membership.h): its record, told; its shard loaded; its side of an assignment.
#include "protocol/node/membership.h"

#include <algorithm>

using namespace base;

namespace protocol {

// Stay on one shard, its memory empty: its record's version new, on its home shard, not ready; it loads that shard
void Membership::start_home(uint32_t incarnation, const std::set<int> &stored)
{
	incarnation_ = incarnation;
	shards_stored = stored;
	shard_ = lay.home(id);
	ready_ = false;
	record_version = (uint64_t)incarnation_ << 32;
	load_epoch_ = 1;
	cmp.load(shard_, -1, load_epoch_);
}

NodeRecord Membership::record(bool with_stores, uint32_t req_id, const std::vector<int> &about) const
{
	const uint64_t now = clock.now();
	NodeRecord r;
	r.shard = shard_;
	r.ready = ready_;
	r.version = record_version;
	r.counter = counter_;
	if (with_stores) {
		r.stores.assign(shards_stored.begin(), shards_stored.end());
		r.checkpoints = checkpoints.said(req_id);
	}
	for (const auto &[k, c] : requests)
		if (!c.over)
			r.requests.push_back(RequestStatus{ k, c.attempt, c.state.held() ? c.state.done() : NO_STATE, said_usable(c),
						   c.state.held() && c.computing.has_input(c.state.done() + 1, c.shape, c.kept, lay, shard_),
						   fetching(c), c.state.catching_up() && !c.state.caught_up(), c.top() });
	auto rq = requests.find(req_id);
	for (int x : about) {
		if (x < 0 || x >= lay.N || x == id || r.heard.size() >= 64)
			continue;
		const DirectoryEntry &e = directory[x];
		NeighbourReport h;
		h.node = x;
		const Contact &k = contacts.of(x);
		const bool knows = k.heard && now >= k.heard && !(clock.stalled() && now - clock.stalled() <= ms_ns(set.gone_ms));
		h.ago_ms = knows ? (int32_t)std::min<uint64_t>((now - k.heard) / 1000000, INT32_MAX) : -1;
		h.shard = e.shard;
		h.ready = e.ready;
		h.version = e.version;
		h.counter = e.counter;
		if (rq != requests.end()) {
			if (const PeerStatus *p = rq->second.peers.of(x)) {
				h.has_said = true;
				h.said = RequestStatus{ req_id, p->attempt, p->done, p->usable, p->has_input, p->getting };
				h.said.top = p->top;
			}
		}
		r.heard.push_back(h);
	}
	return r;
}

bool Membership::said_usable(const NodeRequest &c) const
{
	return usable(c) || (fetching(c) && !c.wait.stuck()) || best_source(c).own;
}

StateRecovery::Source Membership::best_source(const NodeRequest &c) const
{
	return c.best_source(checkpoints.of(c.id), facts_);
}

bool Membership::fetching(const NodeRequest &c) const
{
	return c.fetching(checkpoints.of(c.id), facts_);
}

// this node's record told (why: REC_*), one more telling of it (counter); a poll's answer has the shards its
// storage holds
Msg Membership::told_record(uint16_t why, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	counter_++;
	Msg m = transport.msg(K_RECORD);
	m.h.flags = why;
	m.h.step = echo;
	m.data = pack_record(record(why == REC_POLL, req_id, about));
	return m;
}

void Membership::tell(uint16_t why, const std::vector<int> &whom, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	const Msg m = told_record(why, echo, req_id, about);
	for (int n : whom)
		transport.to(n, Msg(m), false);
}

void Membership::answer_poll(const ReturnPath &from, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	transport.answer(from, told_record(REC_POLL, echo, req_id, about), false);
}

bool Membership::tells_now()
{
	const uint64_t now = clock.now();
	if (now - last_said < ms_ns(set.poll_ms))
		return false;
	last_said = now;
	return true;
}

bool Membership::earlier_life(uint64_t v, int32_t s, bool rd, uint64_t told) const
{
	return v > record_version || (v == record_version && (s != shard_ || rd != ready_ || (told && told - 1 > counter_)));
}

// Another node has a record of this node newer than its own, or of its version and not the same: of an
// earlier life of it (its incarnation is kept in its storage, which was wiped since). Its records would not
// be taken; it takes the incarnation after that one, keeps it in its storage and tells its neighbours.
void Membership::learnt_self(uint64_t seen)
{
	const uint32_t was = incarnation_;
	incarnation_ = (uint32_t)(seen >> 32) + 1;
	record_version = (uint64_t)incarnation_ << 32;
	counts.incarnations_learnt++;
	log.logf("a record of an earlier life of this node is newer than its own (its storage was wiped): incarnation %u, not %u",
		 incarnation_, was);
	store.incarnation_kept(incarnation_);
	tell(REC_PERIODIC, directory.neighbours(shard_));
}

void Membership::load_home_again()
{
	const uint64_t now = clock.now();
	if (!load_again || now < *load_again)
		return;
	load_again.reset();
	log.logf("loads shard %d again", shard_);
	load_epoch_++;
	cmp.load(shard_, -1, load_epoch_);
}

// The shard could not be fetched, or (loaded) cannot be computed here: back to the home shard (Stay on one shard); the
// client, seeing the shard empty, assigns again. The home shard itself: loaded again after a while (no client assigns a
// node to the shard it is on)
bool Membership::load_failed()
{
	const uint64_t now = clock.now();
	log.logf("could not load shard %d%s", shard_, ready_ ? " (it cannot be computed here)" : "");
	if (shard_ != lay.home(id) && stores(lay.home(id)))
		return true;
	if (shard_ == lay.home(id) && !ready_)
		load_again = now + ms_ns(set.load_retry_ms);
	return false;
}

void Membership::loaded()
{
	ready_ = true;
	record_version++;
	log.logf("ready on shard %d", shard_);
	tell(REC_READY, directory.neighbours(shard_));	// and their records back at once
}

// Assign, the node's side. An assignment carries the version of this node's record its client saw, and for each request
// the node that stays on the shard this node leaves, with how far that node's record said its state is. Not taken: the
// record has changed since; or this node holds a usable state of some request and the node named for it is not farther
// on than this node is now (farther, msg.h). A state farther on along the same chain is all that this one could become,
// so nothing is lost by leaving; and since every node that leaves names one that is farther on in
// this one order, the farthest of a shard never leaves, whatever several clients believe at the
// same time.
bool Membership::refuses(const Assignment &asked, const std::vector<StayingNode> &keep) const
{
	if (!set.assign_guard)
		return false;
	bool no = asked.version != record_version;
	for (const auto &[k, c] : requests) {
		if (!usable(c))
			continue;
		bool stays = false;
		const StayingNode this_node{ k, id, c.attempt, c.state.done() };
		for (const StayingNode &kp : keep)
			if (kp.req_id == k && kp.node >= 0 && kp.node != id)
				stays = stays || farther(kp, this_node);
		no = no || !stays;
	}
	return no;
}

// to shard q: not ready, its record's version new, loading q
void Membership::move_to(int q, int from)
{
	shard_ = q;
	ready_ = false;
	record_version++;
	load_epoch_++;
	load_again.reset();
	cmp.load(q, from, load_epoch_);
}

}	// namespace protocol
