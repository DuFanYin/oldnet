// The node itself (node.h): its start; a message, handled as it came (ReturnPath); a tick, each thing's and rule's
// share in its order; woken; a request's life.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstring>

#include "protocol/node/pushing/pushing_nodes.h"
#include "protocol/succession.h"


namespace protocol {

// Stay on one shard: with its memory empty, a node loads its home shard; nobody assigns it
void Node::start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed)
{
	clock_.event_at(t);
	clock_.start();
	checkpoints_.from_storage(checkpointed);	// those its storage holds when the process starts
	directory_.restart(incarnation);
	assignment_.start_home(incarnation, stored);
}

// A request as this node has it; a greater attempt is taken (Follow the attempt). A node that first hears of a request
// while ready starts from the empty KV cache (from a checkpoint, when the attempt starts from one); one that is loading
// its shard has none.
NodeRequest &Node::request_at(uint32_t request_id, uint64_t attempt)
{
	const uint64_t now = clock_.now();
	auto it = requests_.find(request_id);
	if (it == requests_.end()) {
		NodeRequest &c = requests_[request_id];
		c.id = request_id;
		c.attempt = attempt;
		c.t_attempt = now;
		c.peers.attempt_begins(attempt);
		c.coordinators = RequestCoordinators(now, layout_place(layout, request_id, id));
		if (log.tracing())	// Drop: one line for each change that drops values
			c.values.tell_drops([this, &c](const std::vector<ValueName> &gone) {
				std::string names;
				for (const ValueName &n : gone)
					names += (names.empty() ? "" : ",") + trace_name(n);
				log.transition("Drop", c.id, c.attempt, "values={} low_watermark={}", names, c.peers.low_watermark());
			});
		log.transition("LearnRequest", request_id, attempt);
		take_start(c);
		return c;
	}
	if (attempt > it->second.attempt && !it->second.over)
		follow(it->second, attempt);
	return it->second;
}

// The attempt's start (KvCacheChain::take_start): the empty KV cache taken, it goes on from it
void Node::take_start(NodeRequest &c)
{
	if (kv_cache_chain_.take_start(c))
		advance(c);
}

// The KV cache goes, and what this node would have made of it: the promises of it, what it waits for; the head's rows
// being computed given again (Computing::head_next). The values it holds stay: a value is the request's, of no KV cache or shard,
// and goes by retention (Retain), at a new attempt (follow), with the request, or with the node's memory.
void Node::drop_kv_cache(NodeRequest &c)
{
	computing_.forget(c);
	snapshot_dropped(c);
	c.values.kv_cache_dropped(false, assignment_.roles());
	waits_dropped(c);
	computing_.head_next(c);
}

// A coordinator has every token of the request (poll_done): its KV cache, values and checkpoints go, its tokens stay (other
// coordinators of it may pull them) until it expires (Settings::expire_s), and nothing more is done for it
void Node::over(NodeRequest &c, int told_by)
{
	if (told_by >= 0)
		log.logf("request {} is over: its coordinator has every token (node {} says so)", c.id, told_by);
	else
		log.logf("request {} is over: its coordinator has every token", c.id);
	drop_kv_cache(c);
	c.values.drop_values();
	c.values.kv_cache_dropped(true, assignment_.roles());
	drop_checkpoints(c, CheckpointRetention{});	// Drop: a request's, once its coordinator has every token
	pushing_.request_over(c);	// pushing to the late ends
	c.over = true;
	log.transition("EndRequest", c.id, c.attempt);
}

// Drop: the checkpoints a recomputation can no longer start from (kept), in the KV cache chain and the storage
// (KvCacheChain::drop_checkpoints), and what of them waits to go on the link up or is kept there for pieces asked again
void Node::drop_checkpoints(NodeRequest &c, const CheckpointRetention &kept)
{
	kv_cache_chain_.drop_checkpoints(c, kept);
	transport_.up.unsend(c.id, kept);
	transport_.up.forget_checkpoints(c.id, kept);
}

// Follow the attempt: the request is computed again from the attempt's start: the empty KV cache, or the checkpoint of the
// attempt's start step. Its values go with the KV cache, but the tokens (the integrated model's Follow):
// every shard's progress is at the start in the new attempt, so each value after it is made again there by its own shard,
// and kept by its makers by retention; one before it no shard needs (stage 0 takes the collected tokens). A value made
// in the new attempt that came before this node followed it goes too: pulled again of its makers if needed.
void Node::follow(NodeRequest &c, uint64_t attempt)
{
	const uint64_t now = clock_.now();
	const uint64_t was = c.attempt;
	drop_kv_cache(c);
	c.values.drop_values();
	c.attempt = attempt;
	c.t_attempt = now;
	log.transition("Follow", c.id, c.attempt, "from_attempt={} kv_cache=none", attempt_count(was));
	drop_checkpoints(c, checkpoint_retention(c));	// the start before is kept no more, unless the completed one or later
	c.kv_cache.catch_up_ends();
	c.peers.attempt_begins(attempt);	// the last stage and every shard are at the start: the attempt starts after it
	// nothing told of the locations in it (Locations, The attempt's start); its checkpoints go out from the first (Where);
	// a KV cache given in the attempt before is of no use (In flight), and one asked for starts over
	c.recovery.attempt_begins();
	c.replication.attempt_begins();
	c.transfer.attempt_begins();
	take_start(c);
}

// A node that has not run for two poll periods (stopped, or its machine busy elsewhere) handles then what
// waited for it, as if it had just come. For failure_timeout_ms it tells no coordinator that it heard from a node (NeighbourReport):
// how long ago it did, it cannot tell
void Node::ran(uint64_t t)
{
	clock_.ran(t, ms_ns(set.poll_ms));
}

void Node::message(uint64_t t, Msg &&m)
{
	clock_.event_at(t);
	handle(std::move(m), -1);
}

// a message that came straight (via -1), or passed on to this node by node via
void Node::handle(Msg &&m, int via)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	if (!clock_.started() || src < 0 || src == id)
		return;
	ran(now);
	const ReturnPath from{ src, via };
	const bool heard_you = take_heard(m.h);
	contacts_.heard_from(from, heard_you, now);
	if (m.h.type == MsgKind::value || m.h.type == MsgKind::checkpoint || (m.h.type == MsgKind::kv_cache && !m.data.empty()))	// a value, a
		down_.came(now);	// checkpoint or a KV cache, or a piece of one: the missing timeout starts again (Pull)
	switch ((MsgKind)m.h.type) {
	case MsgKind::record:
		record_msg(m, from);
		return;
	case MsgKind::assign:
		assign_msg(m, from);
		return;
	case MsgKind::relay: {		// passed on to this node: taken as if its sender had sent it here
		Msg inner;
		if (transport_.relay_msg(m, inner))
			handle(std::move(inner), src);
		return;
	}
	default:
		break;
	}
	const bool learnt = requests_.count(m.h.request_id) == 0;	// m tells this node of the request first
	NodeRequest *r = request_of_msg(m);
	if (!r)
		return;
	NodeRequest &c = *r;
	if (m.h.type != MsgKind::request && !c.over && !c.shape.has_request() && (layout.is_requester(src) || learnt))
		pull_request_of(c, from);
	switch ((MsgKind)m.h.type) {
	case MsgKind::request:
		request_in(c, m);
		break;
	case MsgKind::value:
		value_in(c, std::move(m), from);
		break;
	case MsgKind::pull:
		pull_serving.pull_msg(c, m, from);
		break;
	case MsgKind::poll:
		poll_msg(c, m, from);
		break;
	case MsgKind::checkpoint:
		checkpoint_msg(c, m, from);
		break;
	case MsgKind::kv_cache_ask:
		pull_serving.kv_cache_ask_msg(c, m, from);
		break;
	case MsgKind::kv_cache:
		kv_cache_msg(c, m, from);
		break;
	default:
		break;
	}
}

// The request message m is of, as it lives on this node. A request lives on a node while a coordinator's message reached
// it, itself or through other nodes, within Settings::expire_s (from when it came, before any coordinator). Nodes pass that
// age on; they cannot make it newer. Its requester's messages make it no newer either: the request, which begins it
// here, and its pulls of the tokens, which are answered while it lives and make it known where it is not (the request
// lost in flight: pull_request_of). nullptr: m is of a request expired, not known and of another node's or a
// coordinator's, or over and m is not a pull (its tokens are answered) nor a poll
NodeRequest *Node::request_of_msg(const Msg &m)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	const bool known = requests_.count(m.h.request_id) != 0;
	if (layout.is_requester(src) && !known && m.h.type != MsgKind::request && m.h.type != MsgKind::pull)
		return nullptr;
	uint64_t seen = now;
	if (layout.is_node(src)) {
		const uint64_t age = (uint64_t)m.h.age * 1000000000ULL;
		if (age >= s_ns(set.expire_s))
			return nullptr;
		seen = age > now ? 0 : now - age;
	}
	NodeRequest &c = request_at(m.h.request_id, m.h.attempt);
	if (c.over && m.h.type != MsgKind::poll && m.h.type != MsgKind::pull)
		return nullptr;
	if (!known)	// its coordinators as m tells of them: at the request's start, if the request came from its requester
		c.coordinators = RequestCoordinators(seen, layout_place(layout, c.id, id), layout.is_requester(src) && m.h.type == MsgKind::request);
	else if (!layout.is_requester(src))
		c.coordinators.heard_of(seen);
	if (layout.is_coordinator(src))
		c.coordinators.heard_from(src, now);
	return &c;
}

// A request this node lacks, pulled of the one that sent m, the way m came: its requester whenever it asks for the
// tokens (it has the request; it asks while no token comes, protocol/requester, so a request lost in flight to every node
// is in the network again within a poll period or two); a node or a coordinator when m tells this node of the request
// first (it is there, and takes part in the request: a node that restarted knows of no other yet). A node that lacks it
// pulls it of the others too, every poll period (requests_lacked).
void Node::pull_request_of(NodeRequest &c, const ReturnPath &from)
{
	transport_.answer(from, request_pull(c), false);
}

// a pull of request c itself (v_request): of the one that told this node of it (pull_request_of), of its coordinators
// or its shard's nodes (requests_lacked)
Msg Node::request_pull(const NodeRequest &c)
{
	Msg m = transport_.msg(MsgKind::pull, c.id, c.attempt, c.coordinators.age(clock_.now()));
	PullMsg p;
	p.items.push_back(question(ValueName{ v_request, 0, 0, 0 }));
	encode(m, p);
	return m;
}

// A coordinator's poll of request c: the request over, or what the coordinator says of it (its completed checkpoint, the last
// stage's step it knows and the lowest progress in the poll's attempt, the locations of its shard's start,
// this node's place in the order of succession, the tokens it lacks);
// answered the way it came (RecordExchange::answer_poll). A coordinator before this node's own in the order polls: this node's
// coordinator steps down for it (protocol/succession.h)
void Node::poll_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	PollMsg poll;
	if (!decode(m, poll))
		poll.data = PollData{};
	const PollData &p = poll.data;	// the nodes the coordinator asks of (Settings::ask_neighbours); its shard's locations
	if (poll.done && !c.over)
		over(c);
	if (!c.over) {
		if (kv_cache_chain_.completed_checkpoint_heard(c, poll.completed_checkpoint))	// the coordinator's completed checkpoint, risen
			drop_checkpoints(c, checkpoint_retention(c));
		if (m.h.attempt == c.attempt) {	// the last stage's step and the lowest progress the coordinator knows
			if (poll.last != -1)
				c.peers.raise_last_stage_watermark(poll.last);
			c.peers.raise_low_watermark(poll.lowest_progress);
			if (!p.locations.empty())
				c.recovery.locations_told(p.locations, layout.N);
		}
		c.coordinators.set_place(p.place);
		if (c.shape.M() >= 1)
			for (size_t i = 0; i < p.tokens.size(); i++)
				set_token(c, c.shape.M() - 1 + p.tokens_from + (int32_t)i, p.tokens[i], 0, false, from.src);
	}
	if (coordinator_role_.steps_down_to(c, from.src)) {
		log.logf("request {}: the coordinator on node {}, before this one in the order, polls: this one steps down", c.id,
			 layout.device_of(from.src));
		log.transition("StepDown", c.id, c.attempt, "to={}", layout.device_of(from.src));
		coordinator_host.coordinator_ends(clock_.now(), c.id);
		coordinator_role_ends(c.id);
	}
	record_exchange_.answer_poll(from, poll.number, c.id, p.about);
}

void Node::tick(uint64_t t)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	if (!clock_.started())
		return;
	ran(t);
	if (log.tracing())
		judged(now);
	if (own_record_.tells_now()) {	// Tell, every poll period
		for (auto &[k, c] : requests_)	// what it says for pushing, measured now and told from now on
			c.kv_cache.say_for_pushing(pushing_.to_say(c));
		record_exchange_.tell(rec_periodic, own_record_.neighbours());
		for (auto &[k, c] : requests_)	// a node caught up: its record has said so now
			if (c.kv_cache.caught_up())
				c.kv_cache.catch_up_ends();
		record_exchange_.versions_due();
		requests_lacked();	// the requests it knows of and lacks, pulled (node_records.cpp)
		// a request no coordinator asked about for a long time goes, its checkpoints with it (Drop)
		for (auto it = requests_.begin(); it != requests_.end();) {
			if (it->second.coordinators.expired(now, s_ns(set.expire_s))) {
				log.transition("ExpireRequest", it->first, it->second.attempt);
				drop_kv_cache(it->second);
				drop_checkpoints(it->second, CheckpointRetention{});
				pushing_.request_gone(it->first);
				it = requests_.erase(it);
			} else
				++it;
		}
		// Drop: of requests not known here; those given are no longer in flight once they have left the link up,
		// their bytes kept ask_after_ms more, for the pieces pulled again
		transport_.up.expire(now, ms_ns(set.ask_after_ms));
		checkpoints_.expire([&](uint32_t r) { return requests_.count(r) > 0; });
		contacts_.expire_others(now);
	}
	assignment_.load_home_again();
	clock_.tick_begins();
	coordinator_role_due();	// the coordinator's role, taken over when due (node_records.cpp)
	transport_.pace();	// In flight: what waits for its link up (node_states.cpp), when nothing wakes it for that
	for (auto &[r, c] : requests_)	// ... the copies it sends of its shard's checkpoints (Where)
		checkpoint_copies_.send(c);
	bulk_pulling_.tick(requests_);	// ... and what comes to it in pieces, at its pace
	for (auto &[k, c] : requests_)	// Retain: what nobody can need any more goes, on a shard or not
		if (!c.over)
			drop_values(c);
	if (assignment_.ready() && set.prompts_at_once > 0 && layout.stage(assignment_.shard()) == 0)
		give_back();
	if (assignment_.shard() >= 0)
		for (auto &[k, c] : requests_)
			if (!c.over)
				tick_request(c);
	clock_.wake_for_due(net);
}

// every tick, a request's share on a node of a shard. Ready: the head's rows given; the attempt's start taken, or a
// KV cache asked for; the request goes on. Ready or loading its shard: what it waits for is looked at; that pulled
// for by name, a lost value found (Pulling). Loading, what the first step from the start needs is waited for
// (first_step_missing): whether the start can progress is known while the shard loads, not once it has the
// start. Ready with no KV cache (the start's checkpoint pulled): the head's input of a step whose partial sum of the head
// it promised is waited for (its rows are of no KV cache: head_input_missing), else the token of that step waits for
// this node's rows until it holds a KV cache
void Node::tick_request(NodeRequest &c)
{
	if (assignment_.ready()) {
		computing_.head_next(c);
		take_start(c);
		bulk_pulling_.ask_kv_cache(c);
		if (c.kv_cache.held())
			advance(c);
	}
	wait_for(c);
	pulling_.round(c);
}

// Woken (NodeNetwork::wake_at): at a decision's time (reached), the node ticks, which sends what waits for its link up too;
// else its link up is free, as it reckons, and what waits for it goes
void Node::woken(uint64_t t)
{
	clock_.event_at(t);
	transport_.up.woken(t);
	if (!clock_.started())
		return;
	if (clock_.woken_for_due(t)) {
		tick(t);
		return;
	}
	transport_.pace();
	for (auto &[r, c] : requests_)
		checkpoint_copies_.send(c);
}

// it waits for nothing: the step it waited in is done, or its KV cache goes or is replaced (ValueWait::wait_ends; the nodes
// asked are as not asked: AskedPeers::wait_changed)
void Node::wait_ends(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	c.wait.wait_ends(now, set, c.values);
	c.asked.wait_changed();
}

// For the trace (DeclareFailed, HeardAgain), every tick: the nodes it heard from and takes to have failed (Contacts::
// there), and each request's coordinator, of which it has heard nothing for failure_timeout_ms (as it takes the coordinator's role over)
void Node::judged(uint64_t now)
{
	auto declare = [&](uint32_t req, uint64_t attempt, int of, bool failed) {
		const std::pair<uint32_t, int> k{ req, req ? -1 : of };
		if (failed == (failed_.count(k) > 0))
			return;
		if (failed)
			failed_.insert(k);
		else
			failed_.erase(k);
		log.transition(failed ? "DeclareFailed" : "HeardAgain", req, attempt, "of={}", of);
	};
	for (int n = 0; n < layout.N; n++)
		if (n != id && contacts_.of(n).heard)
			declare(0, 0, n, !contacts_.alive(n, now));
	for (const auto &[k, c] : requests_)
		if (!c.over)
			declare(k, c.attempt, c.coordinators.last_heard(), now - c.coordinators.last() > ms_ns(set.failure_timeout_ms));
}

// the KV cache goes: what it waited for, and what it heard of how far the others are in this KV cache's steps
void Node::waits_dropped(NodeRequest &c)
{
	c.arrivals.kv_cache_dropped();
	wait_ends(c);
}

}	// namespace protocol
