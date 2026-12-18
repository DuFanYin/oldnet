// The node itself (node.h): its start; a message, handled as it came (ReturnPath); a tick, each thing's and rule's
// share in its order; woken; a request's life.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

#include "protocol/succession.h"

using namespace base;

namespace protocol {

// Stay on one shard: with its memory empty, a node loads its home shard; nobody assigns it
void Node::start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed)
{
	clock_.event_at(t);
	clock_.start();
	checkpoints_.from_storage(checkpointed);	// those its storage holds when the process starts
	directory_.restart(incarnation);
	membership_.start_home(incarnation, stored);
}

// A request as this node has it; a greater attempt is taken (Follow the attempt). A node that first hears of a request
// while ready starts from the empty state (from a checkpoint, when the attempt starts from one); one that is loading
// its shard has none.
NodeRequest &Node::request_state(uint32_t req_id, uint64_t attempt)
{
	const uint64_t now = clock_.now();
	auto it = requests_.find(req_id);
	if (it == requests_.end()) {
		NodeRequest &c = requests_[req_id];
		c.id = req_id;
		c.attempt = attempt;
		c.t_attempt = now;
		c.peers.attempt_begins(attempt);
		c.clients = RequestClients(now, layout_place(lay, req_id, id));
		if (log.tracing())	// Drop: one line for each change that drops values
			c.values.tell_drops([this, &c](const std::vector<ValueName> &gone) {
				std::string names;
				for (const ValueName &n : gone)
					names += (names.empty() ? "" : ",") + trace_name(n);
				log.transition("Drop", c.id, c.attempt, "values=%s low_watermark=%d", names.c_str(), c.peers.least_front());
			});
		log.transition("LearnRequest", req_id, attempt);
		take_start(c);
		return c;
	}
	if (attempt > it->second.attempt && !it->second.over)
		new_attempt(it->second, attempt);
	return it->second;
}

// Get: the attempt's start (StateChain::take_start); the empty state taken, it goes on from it
void Node::take_start(NodeRequest &c)
{
	if (state_chain_.take_start(c))
		advance(c);
}

// The state goes, and what this node would have made of it: the promises of it, what it waits for; the head's rows
// being computed given again (Computing::head_next). The values it holds stay: a value is the request's, of no state or shard,
// and goes by the window (Keep), at a new attempt (new_attempt), with the request, or with the node's memory.
void Node::drop_state(NodeRequest &c)
{
	computing_.forget(c);
	snapshot_dropped(c);
	c.values.state_dropped(false, membership_.roles());
	waits_dropped(c);
	computing_.head_next(c);
}

// A client has every token of the request (POLL_DONE): its state, values and checkpoints go, its tokens stay (other
// clients of it may pull them) until it expires (Settings::expire_s), and nothing more is done for it
void Node::over(NodeRequest &c, int told_by)
{
	if (told_by >= 0)
		log.logf("request %u is over: its client has every token (node %d says so)", c.id, told_by);
	else
		log.logf("request %u is over: its client has every token", c.id);
	drop_state(c);
	c.values.drop_values();
	c.values.state_dropped(true, membership_.roles());
	drop_checkpoints(c, CheckpointsKept{});	// Drop: a request's, once its client has every token
	c.late.clear();	// pushing to the late ends
	c.over = true;
	log.transition("EndRequest", c.id, c.attempt);
}

// Drop: the checkpoints a recomputation can no longer start from (kept), in the state chain and the storage
// (StateChain::drop_checkpoints), and what of them waits to go on the link up or is kept there for pieces asked again
void Node::drop_checkpoints(NodeRequest &c, const CheckpointsKept &kept)
{
	state_chain_.drop_checkpoints(c, kept);
	transport_.up.unsend(c.id, kept);
	transport_.up.forget_checkpoints(c.id, kept);
}

// Follow the attempt: the request is computed again from the attempt's start: the empty state, or the checkpoint of the
// attempt's start step. Its values go with the state, but the tokens (the integrated model's Follow):
// every shard's front is at the start in the new attempt, so each value after it is made again there by its own shard,
// and kept by its makers by the window; one before it no shard needs (stage 0 takes the collected tokens). A value made
// in the new attempt that came before this node followed it goes too: pulled again of its makers if needed.
void Node::new_attempt(NodeRequest &c, uint64_t attempt)
{
	const uint64_t now = clock_.now();
	const uint64_t was = c.attempt;
	drop_state(c);
	c.values.drop_values();
	c.attempt = attempt;
	c.t_attempt = now;
	log.transition("Follow", c.id, c.attempt, "from_attempt=%llu kv_cache=none", (unsigned long long)attempt_count(was));
	drop_checkpoints(c, checkpoints_kept(c));	// the start before is kept no more, unless the common one or later
	c.state.catch_up_ends();
	c.peers.attempt_begins(attempt);	// the last stage and every shard are at the start: the attempt starts after it
	// nothing told of the holders in it (Tell the holders, Get); its checkpoints go out from the first (Take and keep);
	// a state given in the attempt before is of no use (On its way), and one asked for starts over
	c.recovery.attempt_begins();
	c.replication.attempt_begins();
	c.transfer.attempt_begins();
	take_start(c);
}

// A node that has not run for two poll periods (stopped, or its machine busy elsewhere) handles then what
// waited for it, as if it had just come. For gone_ms it tells no client that it heard from a node (NeighbourReport):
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
	if (m.h.type == K_VALUE || m.h.type == K_CHECKPOINT || (m.h.type == K_STATE && !m.data.empty()))	// a value, a
		down_.came(now);	// checkpoint or a whole state, or a piece of one: this node's link is not quiet (Pull)
	switch ((MsgKind)m.h.type) {
	case K_RECORD:
		record_msg(m, from);
		return;
	case K_ASSIGN:
		assign_msg(m, from);
		return;
	case K_RELAY: {		// passed on to this node: taken as if its sender had sent it here
		Msg inner;
		if (transport_.relay_msg(m, inner))
			handle(std::move(inner), src);
		return;
	}
	default:
		break;
	}
	NodeRequest *r = request_of_msg(m);
	if (!r)
		return;
	NodeRequest &c = *r;
	if (lay.is_requester(src) && m.h.type != K_REQUEST && !c.over && !c.shape.has_request())
		pull_request_of(c, from);
	switch ((MsgKind)m.h.type) {
	case K_REQUEST:
		request_in(c, m);
		break;
	case K_VALUE:
		value_in(c, std::move(m), from);
		break;
	case K_PULL:
		pull_serving.pull_msg(c, m, from);
		break;
	case K_POLL:
		poll_msg(c, m, from);
		break;
	case K_CHECKPOINT:
		checkpoint_msg(c, m, from);
		break;
	case K_STATE_REQ:
		pull_serving.state_req_msg(c, m, from);
		break;
	case K_STATE:
		state_msg(c, m, from);
		break;
	default:
		break;
	}
}

// The request message m is of, as it lives on this node. A request lives on a node while a client's message reached
// it, itself or through other nodes, within Settings::expire_s (from when it came, before any client). Nodes pass that
// age on; they cannot make it newer. Its requester's messages make it no newer either: the request, which begins it
// here, and its pulls of the tokens, which are answered while it lives and make it known where it is not (the request
// lost on its way: pull_request_of). nullptr: m is of a request expired, not known and of another node's or a
// client's, or over and m is not a pull (its tokens are answered) nor a poll
NodeRequest *Node::request_of_msg(const Msg &m)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	const bool known = requests_.count(m.h.req_id) != 0;
	if (lay.is_requester(src) && !known && m.h.type != K_REQUEST && m.h.type != K_PULL)
		return nullptr;
	uint64_t seen = now;
	if (lay.is_node(src)) {
		const uint64_t age = (uint64_t)m.h.age * 1000000000ULL;
		if (age >= s_ns(set.expire_s))
			return nullptr;
		seen = age > now ? 0 : now - age;
	}
	NodeRequest &c = request_state(m.h.req_id, m.h.attempt);
	if (c.over && m.h.type != K_POLL && m.h.type != K_PULL)
		return nullptr;
	if (!known)	// its clients as m tells of them: at the request's start, if the request came from its requester
		c.clients = RequestClients(seen, layout_place(lay, c.id, id), lay.is_requester(src) && m.h.type == K_REQUEST);
	else if (!lay.is_requester(src))
		c.clients.heard_of(seen);
	if (lay.is_client(src))
		c.clients.heard_from(src, now);
	return &c;
}

// A request this node lacks, its requester asking for its tokens: the request pulled of the requester, which has it.
// The requester asks while no token comes (protocol/requester), so a request lost on its way to every node is in the
// network again within a poll period or two; a node that lacks it pulls it of the others too (requests_lacked).
void Node::pull_request_of(NodeRequest &c, const ReturnPath &from)
{
	transport_.answer(from, request_pull(c), false);
}

// a pull of request c itself (V_REQ): of its requester (pull_request_of), of its clients or its shard's nodes
// (requests_lacked)
Msg Node::request_pull(const NodeRequest &c)
{
	Msg m = transport_.msg(K_PULL, c.id, c.attempt, c.clients.age(clock_.now()));
	PullMsg p;
	p.items.push_back(question(ValueName{ V_REQ, 0, 0, 0 }));
	encode(m, p);
	return m;
}

// A client's poll of request c: the request over, or what the client says of it (its common checkpoint, the last
// stage's step it knows and the least of the shards' fronts in the poll's attempt, the holders of its shard's start,
// this node's place in the order of succession, the tokens it lacks);
// answered the way it came (RecordExchange::answer_poll). A client before this node's own in the order polls: this node's
// client yields to it (protocol/succession.h)
void Node::poll_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	PollMsg poll;
	if (!decode(m, poll))
		poll.data = PollData{};
	const PollData &p = poll.data;	// the nodes the client asks of (Settings::ask_neighbours); its shard's holders
	if (poll.done && !c.over)
		over(c);
	if (!c.over) {
		if (state_chain_.common_heard(c, poll.common))	// the client's common checkpoint, risen
			drop_checkpoints(c, checkpoints_kept(c));
		if (m.h.attempt == c.attempt) {	// the last stage's step and the least of the shards' fronts the client knows
			if (poll.last != -1)
				c.peers.heard_top(poll.last);
			c.peers.heard_least_front(poll.least_front);
			if (!p.holders.empty())
				c.recovery.holders_told(p.holders, lay.N);
		}
		c.clients.placed(p.place);
		if (c.shape.M() >= 1)
			for (size_t i = 0; i < p.tokens.size(); i++)
				set_token(c, c.shape.M() - 1 + p.tokens_from + (int32_t)i, p.tokens[i], 0, false, from.src);
	}
	if (client_role_.yields_to(c, from.src)) {
		log.logf("request %u: the client on node %d, before this one in the order, polls: this one yields", c.id,
			 lay.device_of(from.src));
		log.transition("StepDown", c.id, c.attempt, "to=%d", lay.device_of(from.src));
		client_host.client_ends(clock_.now(), c.id);
		client_role_ends(c.id);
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
		record_exchange_.tell(REC_PERIODIC, own_record_.neighbours());
		for (auto &[k, c] : requests_)	// a node caught up: its record has said so now
			if (c.state.caught_up())
				c.state.catch_up_ends();
		record_exchange_.versions_due();
		requests_lacked();	// the requests it knows of and lacks, pulled (node_records.cpp)
		// a request no client asked about for a long time goes, its checkpoints with it (Drop)
		for (auto it = requests_.begin(); it != requests_.end();) {
			if (it->second.clients.expired(now, s_ns(set.expire_s))) {
				log.transition("ExpireRequest", it->first, it->second.attempt);
				drop_state(it->second);
				drop_checkpoints(it->second, CheckpointsKept{});
				it = requests_.erase(it);
			} else
				++it;
		}
		// Drop: of requests not known here; those given are no longer on their way once they have left the link up,
		// their bytes kept ask_after_ms more, for the pieces pulled again
		transport_.up.expire(now, ms_ns(set.ask_after_ms));
		checkpoints_.expire([&](uint32_t r) { return requests_.count(r) > 0; });
		contacts_.expire_others(now);
	}
	membership_.load_home_again();
	clock_.tick_begins();
	client_role_due();	// the client's role, taken over when due (node_records.cpp)
	transport_.pace();	// On its way: what waits for its link up (node_states.cpp), when nothing wakes it for that
	for (auto &[r, c] : requests_)	// ... the copies a pusher sends of its shard's checkpoints (Take and keep)
		pushing_.push_copies(c);
	bulk_pulling_.tick(requests_);	// ... and what comes to it in pieces, at its pace
	for (auto &[k, c] : requests_)	// Keep: what nobody can need any more goes, on a shard or not
		if (!c.over)
			trim(c);
	if (membership_.ready() && set.prompts_at_once > 0 && lay.stage(membership_.shard()) == 0)
		give_back();
	if (membership_.shard() >= 0)
		for (auto &[k, c] : requests_)
			if (!c.over)
				tick_request(c);
	clock_.wake_for_due(net);
}

// every tick, a request's share on a node of a shard. Ready: the head's rows given; the attempt's start taken, or a
// whole state asked for; the request goes on. Ready or loading its shard: what it waits for is looked at; that pulled
// for by name, a dead end found (Pulling). Loading, what the first step from the start needs is waited for
// (first_step_missing): whether the start can go on is known while the shard loads, not once it has the
// start. Ready with no state (the start's checkpoint pulled): the head's input of a step whose partial sum of the head
// it promised is waited for (its rows are of no state: head_input_missing), else the token of that step waits for
// this node's rows until it holds a state
void Node::tick_request(NodeRequest &c)
{
	if (membership_.ready()) {
		computing_.head_next(c);
		take_start(c);
		bulk_pulling_.ask_state(c);
		if (c.state.held())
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
		pushing_.push_copies(c);
}

// it waits for nothing: the step it waited in is done, or its state goes or is replaced (ValueWait::wait_ends; the nodes
// asked are as not asked: AskedPeers::wait_changed)
void Node::wait_ends(NodeRequest &c)
{
	const uint64_t now = clock_.now();
	c.wait.wait_ends(now, set, c.values);
	c.asked.wait_changed();
}

// For the trace (DeclareFailed, HeardAgain), every tick: the nodes it heard from and takes to have failed (Contacts::
// there), and each request's client, of which it has heard nothing for gone_ms (as it takes the client's role over)
void Node::judged(uint64_t now)
{
	auto judge = [&](uint32_t req, uint64_t attempt, int of, bool failed) {
		const std::pair<uint32_t, int> k{ req, req ? -1 : of };
		if (failed == (failed_.count(k) > 0))
			return;
		if (failed)
			failed_.insert(k);
		else
			failed_.erase(k);
		log.transition(failed ? "DeclareFailed" : "HeardAgain", req, attempt, "of=%d", of);
	};
	for (int n = 0; n < lay.N; n++)
		if (n != id && contacts_.of(n).heard)
			judge(0, 0, n, !contacts_.there(n, now));
	for (const auto &[k, c] : requests_)
		if (!c.over)
			judge(k, c.attempt, c.clients.last_heard(), now - c.clients.last() > ms_ns(set.gone_ms));
}

// the state goes: what it waited for, and what it heard of how far the others are in this state's steps
void Node::waits_dropped(NodeRequest &c)
{
	c.arrivals.state_dropped();
	wait_ends(c);
}

}	// namespace protocol
