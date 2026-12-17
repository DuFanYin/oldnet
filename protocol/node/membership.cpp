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
	weights_ = lay.home(id);
	loaded_ = false;
	placed();
	record_version = (uint64_t)incarnation_ << 32;
	load_epoch_ = 1;
	cmp.load(weights_, -1, load_epoch_);
}

// What its record says of where it is: on the shard whose weights the compute side holds, ready once they are loaded;
// on none while its device holds a client
void Membership::placed()
{
	shard_ = holds_clients() ? -1 : weights_;
	ready_ = !holds_clients() && loaded_;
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
		if (c.over) {	// said, nothing else: the nodes its client did not reach learn it so (Drop)
			RequestStatus s;
			s.req_id = k;
			s.attempt = c.attempt;
			s.over = true;
			r.requests.push_back(s);
		} else
			r.requests.push_back(RequestStatus{ k, c.attempt, c.state.held() ? c.state.done() : NO_STATE, said_usable(c),
						   c.state.held() && c.computing.has_input(c.state.done() + 1, c.shape, c.kept, lay, shard_),
						   fetching(c), c.state.catching_up() && !c.state.caught_up(), c.top(),
						   c.tokens_held() });
	auto rq = requests.find(req_id);
	for (int x : about) {
		if (!lay.is_node(x) || x == id || r.heard.size() >= 64)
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
// storage holds, and names its request (what goes to a client does: ClientRoles)
Msg Membership::told_record(uint16_t why, uint32_t echo, uint32_t req_id, const std::vector<int> &about)
{
	counter_++;
	Msg m = transport.msg(K_RECORD, req_id);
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
	log.logf("loads shard %d again", weights_);
	load_epoch_++;
	cmp.load(weights_, -1, load_epoch_);
}

// The shard could not be fetched, or (loaded) cannot be computed here: back to the home shard (Stay on one shard); the
// client, seeing the shard empty, assigns again. The home shard itself: loaded again after a while (no client assigns a
// node to the shard it is on)
bool Membership::load_failed()
{
	const uint64_t now = clock.now();
	log.logf("could not load shard %d%s", weights_, loaded_ ? " (it cannot be computed here)" : "");
	if (weights_ != lay.home(id) && stores(lay.home(id)))
		return true;
	if (weights_ == lay.home(id) && !loaded_)
		load_again = now + ms_ns(set.load_retry_ms);
	return false;
}

// its weights loaded: ready on their shard, unless its device holds a client (then once it holds none)
void Membership::loaded()
{
	loaded_ = true;
	placed();
	if (!ready_) {
		log.logf("shard %d loaded (on no shard: its device holds a client)", weights_);
		return;
	}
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
	weights_ = q;
	loaded_ = false;
	placed();
	record_version++;
	load_epoch_++;
	load_again.reset();
	cmp.load(q, from, load_epoch_);
}

// Whether this node can be spared from its shard for a client's role: it is on none (it holds a client), or it is not
// one that stays by the guard's rule (stayers_of, msg.h) as its own records have its shard: itself, and the nodes its
// directory has on it that it heard from within gone_ms, each request's usable states being those their records say in
// its attempt; and another node is on the shard. Assign's rule, with the node that stays found by this node from its
// own records: two nodes of a shard never each leave for the other.
bool Membership::spare() const
{
	if (holds_clients())
		return true;
	const uint64_t now = clock.now();
	std::vector<int> ready, loading;
	(ready_ ? ready : loading).push_back(id);
	for (int x : directory.nodes_on(shard_))
		if (contacts.there(x, now))
			(directory[x].ready ? ready : loading).push_back(x);
	if (shard_ < 0 || ready.size() + loading.size() < 2)
		return false;
	std::vector<StayingNode> goods;
	for (const auto &[k, c] : requests) {
		if (c.over)
			continue;
		if (usable(c))
			goods.push_back(StayingNode{ k, id, c.attempt, c.state.done() });
		for (int x : ready)
			if (const PeerStatus *p = x != id ? c.peers.of(x) : nullptr; p && p->usable && p->attempt == c.attempt)
				goods.push_back(StayingNode{ k, x, p->attempt, p->done });
	}
	return !stayers_of(goods, ready, loading).stays(id);
}

// The client's role taken: the first leaves the shard (on none, not ready, its record's version new); the compute side
// keeps its weights (and goes on loading them), so that it is back on it at once when it holds no client
void Membership::client_role_begins(uint32_t r)
{
	const bool first = !holds_clients();
	if (!clients_held.insert(r).second || !first)
		return;
	log.logf("leaves shard %d (its weights kept)", shard_);
	placed();
	record_version++;
}

bool Membership::client_role_ends(uint32_t r)
{
	if (!clients_held.erase(r))
		return false;
	if (holds_clients())
		return true;
	placed();
	record_version++;
	log.logf("back on shard %d%s", shard_, ready_ ? ", ready" : " (loading it)");
	return true;
}

}	// namespace protocol
