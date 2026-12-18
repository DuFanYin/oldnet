// Where a node is (membership.h): its shard loaded; its side of an assignment; the client's role.
#include "protocol/node/assignment/membership.h"

#include <algorithm>

using namespace base;

namespace protocol {

// Stay on one shard, its memory empty: its record's version new, on its home shard, not ready; it loads that shard
void Membership::start_home(uint32_t incarnation, const std::set<int> &stored)
{
	incarnation_ = incarnation;
	shards_stored = stored;
	weights_ = lay.home(id);
	weights_to(Weights::LOADING);
	placed("start");
	record_version = (uint64_t)incarnation_ << 32;
	load_epoch_ = 1;
	cmp.load(weights_, -1, load_epoch_);
}

void Membership::weights_to(Weights w)
{
	phase_ = w;
}

// What its record says of where it is: on the shard whose weights the compute side holds, ready once they are loaded;
// on none while its device holds a client. Traced (why: the transition)
void Membership::placed(const char *why)
{
	static const char *phase[] = { "loading", "loaded", "retry" };
	shard_ = holds_clients() ? -1 : weights_;
	ready_ = !holds_clients() && phase_ == Weights::LOADED;
	log.transition("UpdatePlacement", 0, 0, "why=%s weights=%d phase=%s clients=%zu shard=%d ready=%d", why, weights_, phase[(int)phase_],
		   clients_held.size(), shard_, ready_);
}

// Another node has a record of this node newer than its own, or of its version and not the same: of an
// earlier life of it (its incarnation is kept in its storage, which was wiped since). Its records would not
// be taken; it takes the incarnation after that one and keeps it in its storage (the core tells its neighbours).
void Membership::learnt_self(uint64_t seen)
{
	const uint32_t was = incarnation_;
	incarnation_ = (uint32_t)(seen >> 32) + 1;
	record_version = (uint64_t)incarnation_ << 32;
	counts.incarnations_learnt++;
	log.logf("a record of an earlier life of this node is newer than its own (its storage was wiped): incarnation %u, not %u",
		 incarnation_, was);
	store.incarnation_kept(incarnation_);
}

void Membership::load_home_again()
{
	const uint64_t now = clock.now();
	if (phase_ != Weights::RETRY || now < retry_at_)
		return;
	weights_to(Weights::LOADING);
	placed("retry");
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
	log.logf("could not load shard %d%s", weights_, phase_ == Weights::LOADED ? " (it cannot be computed here)" : "");
	if (weights_ != lay.home(id) && stores(lay.home(id)))
		return true;
	if (weights_ == lay.home(id) && phase_ != Weights::LOADED) {
		weights_to(Weights::RETRY);
		retry_at_ = now + ms_ns(set.load_retry_ms);
		placed("load-failed");
	}
	return false;
}

// its weights loaded: ready on their shard, unless its device holds a client (then once it holds none; the core tells
// its neighbours that it is ready)
void Membership::loaded()
{
	weights_to(Weights::LOADED);
	placed("loaded");
	if (!ready_) {
		log.logf("shard %d loaded (on no shard: its device holds a client)", weights_);
		return;
	}
	record_version++;
	log.logf("ready on shard %d", shard_);
}

// Assign, the node's side. An assignment carries the version of this node's record its client saw, and for each request
// the node that stays on the shard this node leaves, with how far that node's record said its state is. Not taken: the
// record has changed since; or this node holds a usable state of some request and the node named for it is not farther
// on than this node is now (farther, msg.h). A state farther on along the same chain is all that this one could become,
// so nothing is lost by leaving; and since every node that leaves names one that is farther on in
// this one order, the farthest of a shard never leaves, whatever several clients believe at the
// same time.
bool Membership::refuses(const AssignMsg &asked, const std::vector<StayingNode> &mine) const
{
	if (!set.assign_guard)
		return false;
	bool no = asked.version != record_version;
	for (const StayingNode &this_node : mine) {
		bool stays = false;
		for (const StayingNode &kp : asked.keep)
			if (kp.req_id == this_node.req_id && kp.node >= 0 && kp.node != id)
				stays = stays || farther(kp, this_node);
		no = no || !stays;
	}
	return no;
}

// to shard q: not ready, its record's version new, loading q
void Membership::move_to(int q, int from)
{
	weights_ = q;
	weights_to(Weights::LOADING);
	placed("assigned");
	record_version++;
	load_epoch_++;
	cmp.load(q, from, load_epoch_);
}

// Whether this node can be spared from its shard for a client's role: it is on none (it holds a client), or it is not
// one that stays by the guard's rule (stayers_of, msg.h) as its own records have its shard: itself, and the nodes its
// directory has on it that it heard from within gone_ms, each request's usable states being those their records say in
// its attempt (usable: of every node; those of the nodes not on its shard and ready are left out); and another node is on
// the shard. Assign's rule, with the node that stays found by this node from its own records: two nodes of a shard never
// each leave for the other.
bool Membership::spare(const std::vector<StayingNode> &usable) const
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
	for (const StayingNode &g : usable)
		if (g.node == id || std::find(ready.begin(), ready.end(), g.node) != ready.end())
			goods.push_back(g);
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
	placed("client-role");
	record_version++;
}

bool Membership::client_role_ends(uint32_t r)
{
	if (!clients_held.erase(r))
		return false;
	if (holds_clients())
		return true;
	placed("client-role-ends");
	record_version++;
	log.logf("back on shard %d%s", shard_, ready_ ? ", ready" : " (loading it)");
	return true;
}

}	// namespace protocol
