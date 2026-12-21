// A request at this node as delivery has it (RequestDelivery, Node::requests): the request itself (NodeRequest,
// request/node_request.h), and beside it what delivery keeps of it. The two live and go together: delivery
// keeps nothing of a request the node does not have. The loop holds them; each rule of delivery is made of the
// node's part of it and one request (Pulling(pulling_parts, d)), and takes from it, there alone, the request to read and
// the parts of delivery it writes; pushing finds a request by its id (Pushes). Each part is a class whose state
// only its own methods write; none sends, logs or counts: the loop and the rules do that, in their order.
// Its parts are here, each a class of its own, in the order a request holds them; what comes of a value in pieces
// (Receiving, receiving.h) is apart, as pushing reads it too (Pushes).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <tuple>
#include <vector>

#include "protocol/completed_checkpoint.h"
#include "protocol/msg.h"
#include "protocol/node/base/node_clock.h"
#include "protocol/node/delivery/receiving.h"
#include "protocol/node/delivery/transport.h"
#include "protocol/node/kv_cache/kv_cache_state.h"
#include "protocol/node/kv_cache/stored_checkpoints.h"
#include "protocol/node/membership/directory.h"
#include "protocol/node/membership/node_context.h"
#include "protocol/node/request/kv_cache_chain.h"
#include "protocol/node/request/locations.h"
#include "protocol/node/request/node_request.h"
#include "protocol/node/values/value_store.h"
#include "protocol/pieces.h"
#include "protocol/request_steps.h"
#include "protocol/settings.h"
#include "protocol/value_roles.h"

namespace protocol {

// ---- Promises

// The promises of a request's values (Promises): the nodes that asked about a value this node makes, before it made it,
// while in flight to it, and whether they asked for it (PullMode::ask): told when it is made (PullServing). So the node
// that asked learns of it when it is made, without asking again and again. A promise lapses when the KV cache goes or
// passes the step without it; one of no KV cache (the head's partial sum of a stage before the last), once the last
// stage has done the step (drop_head).
class Promises {
public:
	// the values promised, in the names' order: each (name, the nodes promised it and whether each asked for it)
	const std::map<ValueName, std::map<int, bool>> &all() const { return of; }
	// node x asked about value n (ask: for it), and this node promises it: the promises of its KV cache's steps up to
	// done lapse first (its KV cache passed them without them)
	void promise(const ValueName &n, int x, bool ask, int32_t done, const ValueRoles &r)
	{
		std::erase_if(of, [&](const auto &p) { return r.behind_kv_cache(p.first, done); });
		auto [it, fresh] = of.try_emplace(n);
		adds += fresh;
		bool &a = it->second[x];
		a = a || ask;
	}
	// value n is made: who was promised it, and whether each asked for it; the promises of it go
	std::map<int, bool> take(const ValueName &n)
	{
		auto it = of.find(n);
		if (it == of.end())
			return {};
		std::map<int, bool> askers = std::move(it->second);
		of.erase(it);
		return askers;
	}
	// the KV cache goes: the promises of what it would have made (all: every one; else those of no KV cache stay)
	void kv_cache_dropped(bool all, const ValueRoles &r)
	{
		std::erase_if(of, [&](const auto &p) { return all || r.goes_with_kv_cache(p.first); });
	}
	// on a node of a stage before the last, the promises of the values of no KV cache of the steps up to top, the last
	// stage's (ValueStore::drop_head_values)
	void drop_head(int32_t last_stage_progress, const ValueRoles &r)
	{
		const std::tuple<int32_t, int32_t, uint64_t> now{ last_stage_progress, r.shard(), adds };
		if (head_seen == now)	// nothing goes that did not go when it last looked
			return;
		head_seen = now;
		std::erase_if(of, [&](const auto &p) { return r.head_past(p.first, last_stage_progress); });
	}

private:
	std::map<ValueName, std::map<int, bool>> of;	// by name: the nodes promised it, and whether each asked for it
	uint64_t adds = 0;				// the names promised so far
	std::optional<std::tuple<int32_t, int32_t, uint64_t>> head_seen;	// what drop_head last looked at
};

// ---- Where values went

// Where a request's values went from this node (Sent): of each value it keeps, the nodes it went to and until when it is
// in flight to each, those it was pushed to, and when its push left this node's link up. Written by the rules that
// send it (PullServing as it gives a value pulled; Pushing, above, through these methods as it pushes) and read by
// them. Where a value went is of the instance kept (Value::instance): a value kept in place of another, or kept again after it
// went, starts with none; what is of an instance no longer kept is forgotten (forget_gone).
struct ValueDestinations {
	// when its push left this node's link up (as this node reckons; 0: not pushed)
	uint64_t out() const { return out_; }
	// it went to node x and is in flight until it leaves this node's link up: not sent there again before
	bool in_flight(int x, uint64_t now) const
	{
		auto a = sent.find(x);
		return a != sent.end() && now < a->second;
	}
	// this node's push of it went to node x (Pushing to the late)
	bool pushed_to(int x) const { return pushed.count(x) > 0; }

private:
	friend class Sent;
	uint64_t instance = 0;	// the instance of the value it is of (Value::instance)
	uint64_t out_ = 0;
	std::map<int, uint64_t> sent;	// the nodes it went to, and when it leaves this node's link up
	std::set<int> pushed;		// ... of them, those it was pushed to
};

class Sent {
public:
	// where value n, kept as v, went (none: nowhere)
	const ValueDestinations &of(const ValueName &n, const Value &v) const
	{
		static const ValueDestinations none;
		auto it = of_.find(n);
		return it != of_.end() && it->second.instance == v.instance ? it->second : none;
	}
	// value n, kept as v, went to node x, in flight until `until` (as this node reckons when it leaves its link up)
	void record_sent(const ValueName &n, const Value &v, int x, uint64_t until) { at(n, v).sent[x] = until; }
	// ... pushed there (ValueDestinations::pushed_to)
	void push_went(const ValueName &n, const Value &v, int x, uint64_t until)
	{
		ValueDestinations &d = at(n, v);
		d.sent[x] = until;
		d.pushed.insert(x);
	}
	// ... its push leaves this node's link up at t (ValueDestinations::out)
	void push_leaves(const ValueName &n, const Value &v, uint64_t t) { at(n, v).out_ = t; }
	// Pushing to the late: sum n, which this node keeps, stands for this node's partial sum p (ValueRoles::stands_for),
	// so where that was pushed, and when it went out, the sum was too; unless the sum was pushed itself (or p is gone)
	void carry_pushes(const ValueStore &values, const ValueName &n, const ValueName &p)
	{
		const Value *own = values.of(p);
		if (!own)
			return;
		const ValueDestinations &from = of(p, *own);
		ValueDestinations &sum = at(n, values.at(n));
		if (sum.pushed.empty()) {
			sum.pushed = from.pushed;
			sum.out_ = from.out_;
		}
	}
	// what is of a value no longer kept, or of an instance kept no more, goes: none, while no value went out of the store or
	// was kept in another's place, and none came here, since it last looked
	void forget_gone(const ValueStore &values)
	{
		if (!added && looked == values.outs())
			return;
		added = false;
		looked = values.outs();
		std::erase_if(of_, [&](const auto &d) {
			const Value *v = values.of(d.first);
			return !v || v->instance != d.second.instance;
		});
	}

private:
	std::map<ValueName, ValueDestinations> of_;	// by name: where the instance kept went
	bool added = false;			// ... one came, or another instance, since forget_gone last looked
	std::optional<uint64_t> looked;		// ... the store's outs then

	// where value n, kept as v, went, to change: none yet if of another instance
	ValueDestinations &at(const ValueName &n, const Value &v)
	{
		auto [it, fresh] = of_.try_emplace(n);
		ValueDestinations &d = it->second;
		if (fresh || d.instance != v.instance) {
			d = ValueDestinations{};
			d.instance = v.instance;
			added = true;
		}
		return d;
	}
};

// ---- Whom it asked

// How the pulling of what a request waits for goes at this node (AskedPeers; docs/protocol.md, "Pulling a missing
// value").
// The nodes the wait has asked, and how far the asking went (AskedPeers): by node, how its answers to this node's pulls
// go, when one is waited for and how long the last took; of the wait (ValueWait), whether it was asked about since all
// of it was known to be made, whether everyone who can have it was asked, and when the answers last changed. When to
// ask a node again is read here (ask_due), and when the answers have settled for a lost value (answers_settled). It goes
// with what the wait is for (wait_changed).
class AskedPeers {
public:
	// a node asked (pull) in this wait: when its last answer came (0: none to this wait's questions yet), how many
	// questions in a row it has not answered, and whether it was asked before what the wait is for came to be known
	// made (asked again once it has answered)
	struct Peer {
		uint64_t answered = 0;
		int unanswered = 0;
		bool again = false;
	};

	// x was pulled from, by name or by piece, and has not answered yet
	bool pulled(int x) const { return pulled_at.count(x) > 0; }
	bool none_pulled() const { return pulled_at.empty(); }
	// how many of the wait's questions in a row x has not answered
	int unanswered(int x) const
	{
		auto a = asked.find(x);
		return a != asked.end() ? a->second.unanswered : 0;
	}
	// how long x's answer to a pull from this node takes: as long as its last took; before one came, a round trip at
	// the latest (twice Settings::trip_ms)
	uint64_t answer_time(int x, const Settings &set) const
	{
		auto it = answered_in.find(x);
		return it != answered_in.end() ? it->second : 2 * ms_ns(set.trip_ms);
	}
	// Node x was pulled from and its answer has not come in the time it takes: missing_timeout_ms and as long as its
	// answer takes (answer_time), twice that for each pull in a row it did not answer (it may have failed, or not know
	// the request), a poll period at most
	bool overdue(int x, const NodeClock &clock, const Settings &set) const;
	// Node x is silent: two of its answers in a row are missing (asked again and that answer overdue too, or asked once
	// more since without one). One answer missing is as likely a datagram lost as a failed node or cut off; two in a row, a
	// node that does not answer. Not only while the last is overdue: a node is asked again as soon as it is (ask_due), and
	// the nodes asked first would be silent together only when their answers fell due in one tick
	bool silent(int x, const NodeClock &clock, const Settings &set) const
	{
		const int k = unanswered(x);
		return k >= 2 || (k == 1 && overdue(x, clock, set));
	}
	// Node x is asked now, by its answers: one never asked in this wait, at once; one asked, once its answer is
	// overdue; one that answered, at once if it was asked before what is waited for came to be known made, else a poll
	// period after it (a maker in flight tells when it has made the value: promise)
	bool ask_due(int x, const NodeClock &clock, const Settings &set) const;

	// x is asked about what the wait is for (PullMode::ask, PullMode::say) now: one more unanswered if it was waited for
	void asked_now(int x, uint64_t now);
	// x is pulled from by piece now
	void pulled_now(int x, uint64_t now) { pulled_at[x] = now; }
	// x answered a pull (rec_no), now
	void answered(int x, uint64_t now);
	// what x was asked for came from it, now: its answer, if it was pulled from (as long as it took)
	void answered_by_value(int x, uint64_t now);
	// everything the wait is for came to be known made: each node asked is asked again once it has answered
	void all_known_made()
	{
		for (auto &[x, a] : asked)
			a.again = true;
	}
	// the wait was asked about since all of it was known to be made (PullTiming::all_made)
	bool asked_made() const { return asked_made_; }
	// a node that makes a value it waits for said it will not: everyone who can have it is pulled from
	bool wide() const { return wide_; }
	// everyone who can have what it waits for has been asked, and has had the time to answer (`wait`): since it was
	// asked of everyone, and since the answers last changed (a node not heard for a while, as after a cut, counts as
	// gone until it answers: the first answers back must not end the wait for it)
	bool answers_settled(const NodeClock &clock, uint64_t wait) const
	{
		return t_wide && clock.reached(std::max(t_wide, t_no) + wait);
	}
	// Value grp (an all-reduce's partial sums: their ValueRoles::group) was asked for from a node (PullMode::ask) that has
	// not answered and is not overdue, and that answered the question before (one that missed it is no evidence of an
	// answer coming): what it gives is waited for
	bool asked_for(const ValueName &grp, const NodeClock &clock, const Settings &set, const Receiving &receiving) const;

	// it is asked about once all of it is known to be made
	void asked_as_made() { asked_made_ = true; }
	// it was asked of everyone, now if not before
	void asked_wide(uint64_t now)
	{
		if (wide_ && !t_wide)
			t_wide = now;
	}
	// the answers about what the wait is for changed, now (ValueAnswers::answer)
	void answers_changed(uint64_t now) { t_no = now; }
	// none of the nodes asked first gives hope: everyone who can have what it waits for is asked
	void widen() { wide_ = true; }
	// what the wait is for changed: the nodes asked are as not asked, nobody asked of it yet; how long each took to
	// answer stays (a node pulled from is waited for that long more)
	// x gives as many checkpoints as it may at once (NotGiven, giving_most): asked again a poll period on
	void giving_most(int x, uint64_t again_at) { full_until[x] = again_at; }
	bool gives_none_now(int x, uint64_t now) const
	{
		auto it = full_until.find(x);
		return it != full_until.end() && now < it->second;
	}
	void wait_changed()
	{
		asked.clear();
		pulled_at.clear();
		full_until.clear();
		asked_made_ = false;
		t_no = 0;
		wide_ = false;
		t_wide = 0;
	}

private:
	std::map<int, Peer> asked;
	std::map<int, uint64_t> pulled_at;	// by node: when this node last pulled from it, not answered yet
	std::map<int, uint64_t> full_until;	// by node: it gives no checkpoint now, until then (giving_most)
	std::map<int, uint64_t> answered_in;	// by node: how long its last answer to a pull took (a record, or the
						// first piece of a value pulled from it), kept from one wait to the next
	bool asked_made_ = false;
	uint64_t t_no = 0;		// when the answers last changed: a lost value waits for them to settle
	bool wide_ = false;
	uint64_t t_wide = 0;
};

// ---- What came straight

// What came straight from the other nodes in a request, as this node has it (PeerArrivals): how far each node has made,
// shown by what it made that came from it straight (made_by); and of this stage, the latest step and all-reduces told by
// a value that came. By it a node judges that a value it waits for is made, missing or late (Pulling, PullTiming), and
// whether a node pushes behind (pushing.h). The others' records are evidence, apart (PeerRecords, peer_records.h).
class PeerArrivals {
public:
	// the latest step a partial sum or a sum of this stage's told of, and how many of its all-reduces have their sum at
	// the node that sent it
	int32_t told_step() const { return told_step_; }
	int told_allreduces() const { return told_allreduces_; }
	// by node: what came from it straight that it made showed it has made every value before this point of the making
	// order (ValueRoles::order) in this attempt
	const std::map<int, int64_t> &made() const { return made_by_; }
	// node x makes value n and has made it: something it made after n came from it (made_by)
	bool passed(int x, const ValueName &n, const Directory &directory, const ValueRoles &r) const;
	// Value n is made, as what came straight from the others shows (its pushes are behind it): a node of this stage,
	// computing that step, said its all-reduce has its sum (so each slice of it); a node making it has passed it
	// (passed); it is this stage's input of a step whose all-reduce a node of this stage told of (that node had it; at
	// stage 0, the token of the step before). The pushes missed a node that comes to the front of a step that stopped
	// half done, or one its pushing node did not know of yet: each all-reduce before is waited for otherwise.
	bool shows_made(const ValueName &n, const Directory &directory, const ValueRoles &r) const;

	// a value of this stage's all-reduces of step `step` came from a node that has `done` of that step's all-reduces
	// with their sum
	void allreduces_told(int32_t step, int done);
	// what came straight from node x shows it has made every value before point o of the making order: the point
	// it had shown before (-1: none), if o is beyond it; else nothing
	std::optional<int64_t> made_by(int x, int64_t o);
	// the KV cache goes: what came of how far the others are in this KV cache's steps
	void kv_cache_dropped();

private:
	int32_t told_step_ = -1;
	int told_allreduces_ = 0;
	std::map<int, int64_t> made_by_;
};

// ---- KV cache transfer

// KV cache transfer (KvCacheTransfer): a KV cache given from one node of a shard to another.
// KV cache transfer (KvCacheTransfer): a KV cache given from one node of a shard to another, both sides of it,
// delivery's. At the giver: who asked for the KV cache, and through which node; to whom it gave which copy; when each node
// last asked it for one, for the whole request (which pushing reads: a node that asks is catching up). At the
// taker: when it last asked, how long it waits to ask again (twice as long each time, up to a poll period), and the
// nodes of its shard asked (one more each time: one copy comes, not one from each); and the one a node said is in
// flight. Which KV cache the taker takes is the KV cache chain's (takes_kv_cache, kv_cache_chain.h).
class KvCacheTransfer {
public:
	// The giver: who asked for it, and through which node (-1: directly)
	const std::map<int, int> &asked_by() const { return asked_by_; }
	// to whom it gave its KV cache, which copy (Z(q, step): in flight while given_in_flight says so)
	const ValueName *given_to(int x) const
	{
		auto g = given.find(x);
		return g == given.end() ? nullptr : &g->second;
	}
	// when node x last asked this node for a KV cache (none: it has not), kept for the request: it is catching up until a
	// record of it taken later says otherwise (catching_up, pushing_nodes.h)
	std::optional<uint64_t> kv_cache_asked_at(int x) const
	{
		auto s = kv_cache_asked.find(x);
		return s == kv_cache_asked.end() ? std::nullopt : std::optional<uint64_t>(s->second);
	}
	// The taker: when it last asked, how long it waits to ask again, and the nodes of its shard asked
	uint64_t t_asked() const { return t_asked_; }
	uint64_t gap() const { return gap_; }
	const std::set<int> &tried() const { return tried_; }

	// The giver: x asked for it through `through`; x was given copy n; those who asked are given it now, or nobody is
	// (the snapshot came to nothing)
	void asked(int x, int through) { asked_by_[x] = through; }
	void kv_cache_asked_by(int x, uint64_t now)
	{
		kv_cache_asked[x] = now;
		asked_changes_++;
	}
	uint64_t asked_changes() const { return asked_changes_; }	// how often a node asked it for a KV cache
	void gave(int x, const ValueName &n) { given[x] = n; }
	void giving_ends() { asked_by_.clear(); }
	// The taker: its KV cache able to progress, it asks no more (the next ask starts over); it asks now (one more of its shard:
	// tries); node x said its KV cache after step `step` is in flight, until then; no KV cache is in flight to it, nor asked
	// for: the next ask starts over
	void asking_ends()
	{
		gap_ = 0;
		tried_.clear();
	}
	void asks(uint64_t now, const Settings &set);
	void tries(int x) { tried_.insert(x); }
	void told_in_flight(int x, int32_t step, uint64_t until);
	void transfer_ends();
	// a new attempt: a KV cache given in the attempt before is of no use (In flight), and one asked for starts over
	void attempt_begins()
	{
		given.clear();
		transfer_ends();
	}

	// The taker, of request c: a KV cache it would take is coming (a node there said it is in flight, or its pieces
	// come from a node there, of what comes in pieces: Receiving::all_incoming). Whether to ask for one while its own
	// can progress is the scheduling's policy (Policies::catch_up_due)
	bool in_flight(const NodeRequest &c, const std::map<ValueName, IncomingValue> &incoming, const NodeContext &node) const;

private:
	std::map<int, int> asked_by_;
	std::map<int, ValueName> given;
	std::map<int, uint64_t> kv_cache_asked;
	uint64_t asked_changes_ = 0;
	uint64_t t_asked_ = 0, gap_ = 0;
	std::set<int> tried_;
	// a node said a KV cache is in flight to this one: which node (-1: none), of which step, until when (it will have
	// left that node's link up, and missing_timeout_ms after)
	int from = -1;
	int32_t step = no_step;
	uint64_t until = 0;
};

// ---- Checkpoint replication

// Checkpoint replication (CheckpointReplication): a checkpoint's copies to the storage locations off its shard, sent by
// the shard's nodes, each to its share of them (CheckpointCopies::send).
// Checkpoint replication, as a node of the request's shard (CheckpointReplication; "Checkpoints": Where): its share of
// its checkpoints' copies to the storage locations off the shard (CheckpointCopies::send): the one whose copies go now,
// to which storage locations still, the farthest of which a whole copy has left this node, the copies on their
// way, the storage location last given one. Which step's checkpoint is taken is the KV cache's (KvCacheState::snapshot_checkpoint).
class CheckpointReplication {
public:
	// a copy in flight: of this step, to this storage location, begun then, or the last of it left or was asked then (kept here:
	// what is in flight is forgotten ask_after_ms after it left)
	struct Copy {
		int32_t step;
		int to;
		uint64_t t;
	};
	int32_t push() const { return push_; }		// the one whose copies go now, or went last (choose) ...
	const std::vector<int> &push_left() const { return push_left_; }	// ... to these storage locations still, in turn (none: its round is over)
	const std::vector<Copy> &copies() const { return copies_; }	// in the order begun
	// a copy of the checkpoint of step `step` is in flight
	bool copying(int32_t step) const;

	// The checkpoint whose copies go next (request_delivery.cpp tells which; no_step: none), of its shard's this node
	// holds (held: the request's) of the steps the request keeps (kept); by this node's KV cache, how far the last stage is
	// (last_stage_progress) and the prompt's steps (M)
	int32_t next(const CheckpointRetention &kept, const KvCacheState &kv_cache, int32_t last_stage_progress, const StoredCheckpoints::OfRequest *held,
		     int32_t M, const NodeContext &node) const;
	// Checkpoint t (next's) is the one whose copies go now, to the storage locations `to` (this node's share of them,
	// CheckpointCopiesParts::share, which changes as the shard's nodes come and go) not given a copy of it yet, in turn from
	// the one after the storage location last given a copy; another than before begins its round. One of a step the
	// request no longer keeps goes to none.
	void choose(int32_t t, const CheckpointRetention &kept, std::vector<int> to)
	{
		if (t != no_step && t != push_) {
			push_ = t;
			given.clear();
		}
		push_left_.clear();
		if (push_ == no_step || !kept.retains(push_))
			return;
		std::sort(to.begin(), to.end());
		std::erase_if(to, [&](int x) { return given.count(x) > 0; });
		auto first = std::upper_bound(to.begin(), to.end(), push_turn);
		push_left_.insert(push_left_.end(), first, to.end());
		push_left_.insert(push_left_.end(), to.begin(), first);
	}

	// The copies in flight, of request req on shard `shard`, looked at by what the link up says of each (up) and
	// whether it waits for its read (stored): one ends once its last piece has left this node (the rest its taker asks
	// again, if missing, as of any), or nothing of it was asked for `failure_timeout` after the last of it left (its taker failed, or
	// keeping it no more), or the request no longer keeps its step. Those that end; and whether the link has room for
	// another (none that stays has pieces waiting here)
	struct Reviewed {
		std::vector<BulkId> ended;
		bool room = true;
	};
	Reviewed review(uint32_t req, int32_t shard, const CheckpointRetention &kept, uint64_t now, uint64_t failure_timeout, const Uplink &up,
			const StoredCheckpoints &stored);
	// a copy of the one chosen begins now, to the storage location next in its round, when the steps whose checkpoints' bytes this
	// node holds for its copies (held: given lately, Uplink::checkpoints_given, or being read for a copy) are fewer than
	// checkpoints_given_most or have it among them: that storage location; -1: none begins
	int copy_begins(uint64_t now, const std::set<int32_t> &held);
	// the request's checkpoints go out from the first
	void from_first();
	// this node leaves its shard: no copy is its any more
	void shard_left();
	void attempt_begins() { from_first(); }

private:
	int32_t push_ = no_step;
	std::vector<int> push_left_;
	std::set<int> given;	// the storage locations given a copy of the one chosen
	int32_t out = no_step;
	std::vector<Copy> copies_;
	int push_turn = -1;	// the storage location last given a copy: the next is the one after it
};

// ---- Catching up

// Catching up (CatchingUp; docs/protocol.md, "Catching up"): a node that took a KV cache is catching up until it begins
// a step whose input it did not pull whole (an input pulled whole shows that its push did not come, not that this node
// is behind: a cut from the pushing node makes a node pull every input whole, level with the others or ahead). Its
// record says so (RequestStatus::catching), told as it changes (OwnRecord::news). What pushing reads of a node's state
// (catching_up, pushing_nodes.h), written by the loop and by pulling.
class CatchingUp {
public:
	// it took a KV cache, and has not begun a step since whose input it did not pull whole
	bool catching_up() const { return catching; }

	// it begins to catch up (it took a KV cache): true if it was not catching up already
	bool begins()
	{
		if (catching)
			return false;
		catching = true;
		return true;
	}
	// step i begins: caught up, if it was catching up, once its input came without a pull of it whole
	void step_begins(int32_t i)
	{
		if (catching && pulled != i)
			ends();
	}
	// a value of step i's input (ValueRoles::step_input) was pulled whole
	void pulled_whole(int32_t i) { pulled = std::max(pulled, i); }
	// caught up, or a new attempt began
	void ends()
	{
		catching = false;
		pulled = no_step;
	}

private:
	bool catching = false;
	int32_t pulled = no_step;	// the last step whose input it pulled whole
};

// ---- The request and its delivery

// One request on this node (Node::requests): the request (NodeRequest), and how it is delivered: what of its values is
// coming and how each is pulled, the nodes promised each and where each went, the nodes the wait asked and how far the
// asking went, what came straight from the others (how far each has made, who asked for a KV cache), the KV cache given
// to the nodes of its shard that asked and asked for, its checkpoints' copies to the storage locations off its shard; the request itself coming in
// pieces while the node lacks it; where its values can be, kept while the evidence is as it was (Locations). What pushing holds of it is pushing's own (Pushing: to whom it pushes late, its groups).
struct RequestDelivery {
	NodeRequest request;
	Receiving receiving;
	Promises promised;
	Sent sent;
	AskedPeers asked;
	PeerArrivals arrivals;
	KvCacheTransfer transfer;
	CheckpointReplication replication;
	CatchingUp catching;
	IncomingValue request_pieces;
	Locations places;
};

}	// namespace protocol
