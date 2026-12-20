// The node's policies (policies.h).
#include "protocol/node/policies.h"

#include <algorithm>

#include "protocol/node/delivery/pull_timing.h"
#include "protocol/node/request/computing.h"
#include "protocol/succession.h"

namespace protocol {

// ---- When

// Catching up: a hint, besides a KV cache that cannot progress, to ask the nodes of the shard for one (KV cache
// transfer): it waits (it is not computing), its KV cache has gone on by no step for a poll period (since its last step,
// or since it was taken: not since its wait began, which what else it waits for begins again, the head's input of each
// step before the last stage), and the record of a node of its own shard, there and ready, says that one is farther on
// in this attempt. Never with Settings::catch_up_hint off
bool Policies::catch_up_due(const NodeRequest &c) const
{
	if (!node.set.catch_up_hint || !c.kv_cache().held() || c.wait().values().empty() ||
	    !node.clock.reached(c.kv_cache().went_on_at() + ms_ns(node.set.poll_ms)))
		return false;
	const uint64_t now = node.now();
	for (int x : node.directory.nodes_on(node.shard))	// (a node ready is on a shard: none while on none)
		if (const PeerStatus *p = c.heard.peers.of(x); p && node.directory[x].ready && node.contacts.alive(x, now) &&
		    p->attempt == c.attempt() && p->can_progress && p->done > c.kv_cache().done())
			return true;
	return false;
}

// A lost value is looked for once everyone who can have what it waits for has had the time to answer
// (AskedPeers::answers_settled, the wait of its first value: PullTiming::wait_of)
bool Policies::lost_check_due(const RequestDelivery &d) const
{
	const std::vector<ValueName> &w = d.request.wait().values();
	return !w.empty() && d.asked.answers_settled(node.clock, PullTiming::wait_of(w[0], node.set));
}

// TakeOver (protocol/succession.h), judged every tick: this node may once it has heard of no coordinator for
// failure_timeout_ms (at the request's start the first in the order at once: none can have begun; later one may have,
// and have failed or been cut off from it) and can be spared from its shard (spare, asked only then), and does once its
// place times a poll round has passed since it could: since it heard of none for that long, or since it could be spared
// if it waited for that. So the order holds among nodes that come to it at once, as when they wait for the same fault to
// free them from their shards. A node cut off from the coordinator but hearing of it through others
// (RequestCoordinators::heard_of) never does.
bool Policies::take_over_due(const NodeRequest &c, const std::function<bool()> &spare)
{
	const RequestCoordinators &k = c.heard.coordinators;
	const uint64_t now = node.now(), round_ns = poll_round_ns(node.layout, link, node.set);
	TakeOverWait &w = take_over[c.id()];
	const uint64_t silent = k.last() + (k.start() && k.place() == 0 ? 0 : ms_ns(node.set.failure_timeout_ms));
	if (now < silent) {
		w.may = w.waited = false;
		return false;
	}
	if (!spare()) {
		w.may = false;
		w.waited = true;
		return false;
	}
	if (!w.may)
		w.may_since = w.waited ? now : silent;
	w.may = true;
	return now >= w.may_since + (uint64_t)k.place() * round_ns;
}

// A checkpoint is taken after the prompt's last step and every checkpoint_every generated tokens after it; not after the
// request's last step (nothing comes after it). In the prompt (prompt_checkpoints), after every checkpoint_every chunks,
// so that a recomputation in a long prompt starts from one of its chunks. Never with checkpoint_every 0
bool Policies::checkpoint_due(int32_t i, int32_t M, int32_t last) const
{
	if (node.set.checkpoint_every <= 0 || M < 1 || i < 0 || i >= last)
		return false;
	if (i < M - 1)
		return node.set.prompt_checkpoints && (i + 1) % node.set.checkpoint_every == 0;
	return (i - (M - 1)) % node.set.checkpoint_every == 0;
}

// ---- How much

// Requests in their prompt at once (Settings::prompts_at_once).
//
// Every node of a step's values keeps them for each request in its prompt; a step of a prompt's chunk is the most a
// node holds for a request. The requests go in one order every node takes alike: the request's key (when the
// coordinator began, by its clock), then the request's number.
//
// A node of stage 0 starts a request's step 0 only if
//   (a) fewer than prompts_at_once requests it knows and has not seen through their prompt come before it,
//   (b) it holds fewer than prompts_at_once requests that it has started and are still in their prompt,
//   (c) no request before it is waiting here to be started.
// A node that holds just prompts_at_once when an earlier request comes gives one back (of those whose step 0 it has
// not done and has not heard done anywhere, the latest that comes after the earliest one waiting), to start again from
// the empty KV cache. A request heard to be through step 0 is taken up again whatever (a) and (b) say, and is never
// given back.

static bool before(const NodeRequest &a, const NodeRequest &b)
{
	return a.shape().request().key != b.shape().request().key ? a.shape().request().key < b.shape().request().key : a.id() < b.id();
}

// Through its prompt: the last stage is far enough on in this attempt that the values of the prompt's
// last chunk go (they are kept until every shard's progress is retention_chunks steps past them), or has done the
// request's last step. Not when it has done the prompt's last step: those values are the most a node keeps
// of a request, and while the nodes are busy with other prompts the next step can be long in coming.
bool Policies::finished(const NodeRequest &c) const
{
	return !c.shape().has_request() || c.over() || c.heard.peers.last_stage_progress(c.attempt()) >= std::min(c.shape().last(), c.shape().M() - 1 + node.set.retention_chunks);
}

bool Policies::passed(const NodeRequest &c) const
{
	if (c.kv_cache().done() >= 0 || c.heard.peers.last_stage_progress(c.attempt()) >= 0)
		return true;
	for (const auto &[x, p] : c.heard.peers.all())
		if (p.attempt == c.attempt() && p.done != no_step && p.done >= 0)
			return true;
	return false;
}

bool Policies::holds(const NodeRequest &c) const
{
	return c.shape().has_request() && !finished(c) && (c.kv_cache().done() >= 0 || c.computing().computing(0));
}

bool Policies::waits(const NodeRequest &c) const
{
	return c.shape().has_request() && !finished(c) && c.kv_cache().held() && c.kv_cache().done() == -1 && !c.computing().on() && !passed(c);
}

bool Policies::admitted(const NodeRequest &c) const
{
	if (passed(c))
		return true;
	int earlier = 0, held = 0;
	for (const auto &[k, d] : requests) {
		const NodeRequest &o = d.request;
		if (&o == &c || !o.shape().has_request() || finished(o))
			continue;
		if (before(o, c)) {
			if (waits(o))
				return false;	// (c)
			earlier++;
		}
		if (holds(o))
			held++;
	}
	return earlier < node.set.prompts_at_once && held < node.set.prompts_at_once;
}

std::optional<Policies::GiveBack> Policies::to_give_back() const
{
	if (!node.ready || node.set.prompts_at_once <= 0 || node.layout.stage(node.shard) != 0)	// of stage 0, ready, and on
		return std::nullopt;
	int held = 0;
	const NodeRequest *first = nullptr;
	for (const auto &[k, d] : requests) {
		const NodeRequest &o = d.request;
		if (holds(o))
			held++;
		if (waits(o) && (!first || before(o, *first)))
			first = &o;
	}
	if (held != node.set.prompts_at_once || !first)
		return std::nullopt;
	const NodeRequest *back = nullptr;
	for (const auto &[k, d] : requests) {
		const NodeRequest &o = d.request;
		if (o.computing().computing(0) && o.kv_cache().done() == -1 && holds(o) && !passed(o) && before(*first, o) &&
		    (!back || before(*back, o)))
			back = &o;
	}
	if (!back)
		return std::nullopt;
	return GiveBack{ back->id(), first->id() };
}

// The steps in flight: not step i before the last stage has done step i - steps_in_flight in this attempt
std::optional<int32_t> Policies::held_back_by(const NodeRequest &c, int32_t i) const
{
	const int w = node.set.in_flight_at(i, c.shape().M(), node.layout.G);
	if (i > c.heard.peers.last_stage_progress(c.attempt()) + w)
		return i - w;
	return std::nullopt;
}

// A partial sum (a slice of one, of the sum) that came before its all-reduce, m, is kept only while there is room (one of
// the next all-reduce, next_allreduce, always: Computing::takes): of the all-reduces beyond, Settings::early_partials_kb
// in all, those coming in pieces at their whole size, a value let in for its first piece. What is not kept is pulled by
// name when its all-reduce comes.
bool Policies::early_room(const RequestDelivery &d, const Msg &m) const
{
	const NodeRequest &c = d.request;
	const AllreduceAt next = next_allreduce(c, node.roles());
	const int32_t shard = node.shard;
	auto ahead = [&](const ValueName &o, bool mine) {	// a slice of a sum this node used is its own
		return ((o.kind == v_partial && o.at != shard) || (o.kind == v_sum && o.slice && !mine)) &&
		       (o.step != next.step || o.allreduce != next.allreduce);
	};
	size_t bytes = m.h.part ? (size_t)(m.h.part >> 16) * (size_t)link.datagram_max : m.data.size();
	c.values().each([&](const ValueName &o, const Value &v) {
		if (ahead(o, v.mine))
			bytes += v.data.size();
	});
	for (const auto &[o, k] : d.receiving.all_incoming())
		if (ahead(o, false))
			bytes += (size_t)k.count * (size_t)link.datagram_max;
	return bytes <= (size_t)node.set.early_partials_kb * 1024;
}

// The storage has room for the copy of which piece m came first: after what waits to be written and the copies coming
// to this node, each of its pieces' count of the most a piece holds (protocol/io.h: what the storage's cap holds)
bool Policies::copy_room(const Msg &m) const
{
	const size_t most = (size_t)link.datagram_max;
	size_t incoming = 0;
	for (const auto &[r, d] : requests)
		for (const auto &[n, v] : d.receiving.all_incoming())
			if (n.kind == v_checkpoint)
				incoming += (size_t)v.count * most;
	return store.checkpoint_room(incoming, (size_t)(m.h.part >> 16) * most);
}

}	// namespace protocol
