// Where a node is (assignment.h): its shard loaded; its side of an assignment; the coordinator's role.
#include "protocol/node/assignment/assignment.h"

#include <algorithm>


namespace protocol {

// Stay on one shard, its memory empty: its record's version new, on its home shard, not ready; it loads that shard
void Assignment::start_home(uint32_t incarnation)
{
	this->incarnation = incarnation;
	weights_ = layout.home(id);
	weights_to(Weights::loading);
	update_shard("start");
	record_version = (uint64_t)incarnation << 32;
	load_epoch_ = 1;
	cmp.load(weights_, load_epoch_);
}

void Assignment::weights_to(Weights w)
{
	phase = w;
}

// What its record says of where it is: on the shard whose weights the compute side holds, ready once they are loaded;
// on none while its device holds a coordinator. Traced (why: the transition)
void Assignment::update_shard(const char *why)
{
	static const char *phase_names[] = { "loading", "loaded", "retry" };
	shard_ = holds_coordinators() ? -1 : weights_;
	ready_ = !holds_coordinators() && phase == Weights::loaded;
	log.transition("UpdateShard", 0, 0, "why={} weights={} phase={} coordinators={} shard={} ready={:d}", why, weights_, phase_names[(int)phase],
		   coordinators_held.size(), shard_, ready_);
}

// Another node has a record of this node newer than its own, or of its version and not the same: of an
// earlier life of it (its incarnation is kept in its storage, which was wiped since). Its records would not
// be taken; it takes the incarnation after that one and keeps it in its storage (the core tells its neighbours).
void Assignment::learnt_self(uint64_t seen)
{
	const uint32_t was = incarnation;
	incarnation = (uint32_t)(seen >> 32) + 1;
	record_version = (uint64_t)incarnation << 32;
	counts.incarnations_learnt++;
	log.logf("a record of an earlier life of this node is newer than its own (its storage was wiped): incarnation {}, not {}",
		 incarnation, was);
	store.incarnation_put(incarnation);
}

void Assignment::load_home_again()
{
	const uint64_t now = clock.now();
	if (phase != Weights::retry || now < retry_at)
		return;
	weights_to(Weights::loading);
	update_shard("retry");
	log.logf("loads shard {} again", weights_);
	load_epoch_++;
	cmp.load(weights_, load_epoch_);
}

// The shard could not be pulled or loaded, or (loaded) cannot be computed here: back to the home shard (Stay on one shard); the
// coordinator, seeing the shard empty, assigns again. The home shard itself: loaded again after a while (no coordinator assigns a
// node to the shard it is on)
bool Assignment::load_failed()
{
	const uint64_t now = clock.now();
	log.logf("could not load shard {}{}", weights_, phase == Weights::loaded ? " (it cannot be computed here)" : "");
	if (weights_ != layout.home(id) && stores(layout.home(id)))
		return true;
	if (weights_ == layout.home(id) && phase != Weights::loaded) {
		weights_to(Weights::retry);
		retry_at = now + ms_ns(set.load_retry_ms);
		update_shard("load-failed");
	}
	return false;
}

// its weights loaded: ready on their shard, unless its device holds a coordinator (then once it holds none; the core tells
// its neighbours that it is ready)
void Assignment::loaded()
{
	weights_to(Weights::loaded);
	update_shard("loaded");
	if (!ready_) {
		log.logf("shard {} loaded (on no shard: its device holds a coordinator)", weights_);
		return;
	}
	record_version++;
	log.logf("ready on shard {}", shard_);
}

// Assign, the node's side. An assignment carries the version of this node's record its coordinator saw, and for each request
// the node that stays on the shard this node leaves, with how far that node's record said its KV cache is. Not taken: the
// record has changed since; or this node holds a KV cache that can progress of some request and the node named for it is not farther
// on than this node is now (farther, msg.h). A KV cache farther on along the same chain is all that this one could become,
// so nothing is lost by leaving; and since every node that leaves names one that is farther on in
// this one order, the farthest of a shard never leaves, whatever several coordinators believe at the
// same time.
bool Assignment::refuses(const AssignMsg &asked, const std::vector<NodeProgress> &mine) const
{
	bool no = asked.version != record_version;
	for (const NodeProgress &this_node : mine) {
		bool must_stay = false;
		for (const NodeProgress &kp : asked.farthest)
			if (kp.request_id == this_node.request_id && kp.node >= 0 && kp.node != id)
				must_stay = must_stay || farther(kp, this_node);
		no = no || !must_stay;
	}
	return no;
}

// to shard q: not ready, its record's version new, loading q (from its storage now, or once pulled into it)
bool Assignment::move_to(int q)
{
	weights_ = q;
	weights_to(Weights::loading);
	update_shard("assigned");
	record_version++;
	// a load of another shard still going (its home's, after a restart) is not this one: its end goes unheeded, as
	// whatever the compute side did of the shard it leaves (a new epoch); this one is loaded now, or once pulled
	load_epoch_++;
	if (!stores(q))
		return true;
	cmp.load(q, load_epoch_);
	return false;
}

// its shard, pulled into its storage while it was loading it: read from there now
void Assignment::load_pulled()
{
	if (phase != Weights::loading || !stores(weights_))
		return;
	load_epoch_++;
	cmp.load(weights_, load_epoch_);
}

// Whether this node can be spared from its shard for a coordinator's role: it is on none (it holds a coordinator), or it is not
// one that stays by the guard's rule (leave_guard.h) as its own records have its shard: itself, and the nodes its
// directory has on it that it heard from within failure_timeout_ms, each request's KV caches that can progress being those their records say in
// its attempt (can_progress: of every node; those of the nodes not on its shard and ready are left out); and another node is on
// the shard. Assign's rule, with the node that stays found by this node from its own records: two nodes of a shard never
// each leave for the other.
bool Assignment::spare(const std::vector<NodeProgress> &can_progress) const
{
	if (holds_coordinators())
		return true;
	std::vector<int> ready, loading;
	(ready_ ? ready : loading).push_back(id);
	for (int x : directory.nodes_on(shard_))
		if (contacts.alive(x))
			(directory[x].ready ? ready : loading).push_back(x);
	if (shard_ < 0 || ready.size() + loading.size() < 2)
		return false;
	std::vector<NodeProgress> can_progress_nodes;
	for (const NodeProgress &g : can_progress)
		if (g.node == id || std::find(ready.begin(), ready.end(), g.node) != ready.end())
			can_progress_nodes.push_back(g);
	return !leave_guard(can_progress_nodes, ready, loading).must_stay(id);
}

// The coordinator's role taken: the first leaves the shard (on none, not ready, its record's version new); the compute side
// keeps its weights (and goes on loading them), so that it is back on it at once when it holds no coordinator
void Assignment::coordinator_role_begins(uint32_t r)
{
	const bool first = !holds_coordinators();
	if (!coordinators_held.insert(r).second || !first)
		return;
	log.logf("leaves shard {} (its weights kept)", shard_);
	update_shard("coordinator-role");
	record_version++;
}

bool Assignment::coordinator_role_ends(uint32_t r)
{
	if (!coordinators_held.erase(r))
		return false;
	if (holds_coordinators())
		return true;
	update_shard("coordinator-role-ends");
	record_version++;
	log.logf("back on shard {}{}", shard_, ready_ ? ", ready" : " (loading it)");
	return true;
}

}	// namespace protocol
