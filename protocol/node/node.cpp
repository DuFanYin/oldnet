// The node itself (node.h): its start; a message, handled as it came (ReturnPath); a tick, each thing's and rule's
// share in its order; woken; a request's life.
#include "protocol/node/node.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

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
		c.peers.attempt_begins(attempt_start(attempt));
		c.clients.last = now;
		take_start(c);
		return c;
	}
	if (attempt > it->second.attempt && !it->second.over)
		new_attempt(it->second, attempt);
	return it->second;
}

// Follow the attempt: the attempt's start: the empty state, of a node ready in an attempt from -1; else the checkpoint
// of the start's step, its own or one it pulls (Get)
void Node::take_start(NodeRequest &c)
{
	if (membership_.ready() && c.peers.top_told() < 0)
		c.state.hold_empty();
	else
		from_checkpoint(c);
}

// The state goes, and what this node had of it. The head's values of no state (ValueRoles::of_state) stay, the head's rows
// being computed given again (head_next), unless all goes: the request's attempt or this node's shard changes, or the
// request is over.
void Node::drop_state(NodeRequest &c, bool all)
{
	state_forgotten(c);
	snapshot_dropped(c);
	values_dropped(c, all);
	c.promises.state_dropped(all, membership_.roles());
	waits_dropped(c);
	if (!all)
		head_next(c);
}

// Follow the attempt: the request is computed again from the attempt's start: the empty state, or the checkpoint of the
// attempt's start step. Tokens are kept: a token does not depend on the attempt it was made in.
// A client has every token of the request (POLL_DONE): its state, values and checkpoints go, its tokens stay (other
// clients of it may pull them) until it expires (Settings::expire_s), and nothing more is done for it
void Node::over(NodeRequest &c)
{
	log.logf("request %u is over: its client has every token", c.id);
	drop_state(c, true);
	drop_checkpoints(c.id, INT32_MAX);	// Drop: a request's, once its client has every token
	c.late.clear();	// pushing to the late ends
	c.over = true;
}

void Node::new_attempt(NodeRequest &c, uint64_t attempt)
{
	const uint64_t now = clock_.now();
	drop_state(c, true);
	c.attempt = attempt;
	c.t_attempt = now;
	c.state.catch_up_ends();
	c.peers.attempt_begins(attempt_start(attempt));	// the last stage is there: the attempt starts after it
	// the common checkpoint and the level below are its start (both belong to an attempt); nothing told of the
	// holders, nor found at a dead end, in it (Tell the holders, Get); its checkpoints go out from the first (Take and
	// keep); a state given in the attempt before is of no use (On its way), and one asked for starts over
	c.common.attempt_begins(attempt_start(c.attempt));
	c.recovery.attempt_begins();
	c.checkpointing.attempt_begins();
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
	const bool heard_you = (m.h.flags & HEARD) != 0;
	m.h.flags &= (uint16_t)~HEARD;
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
		state_req_msg(c, m, from);
		break;
	case K_STATE:
		state_msg(c, m, from);
		break;
	default:
		break;
	}
}

// The request message m is of, as it lives on this node. A request lives on a node while a client's message reached
// it, itself or through other nodes, within Settings::expire_s. Nodes pass that age on; they cannot make it newer.
// nullptr: m is of a request expired, or over and m is not a pull (its tokens are answered) nor a poll
NodeRequest *Node::request_of_msg(const Msg &m)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	uint64_t seen = now;
	if (src < lay.N) {
		const uint64_t age = (uint64_t)m.h.age * 1000000000ULL;
		if (age >= s_ns(set.expire_s))
			return nullptr;
		seen = age > now ? 0 : now - age;
	}
	const bool known = requests_.count(m.h.req_id) != 0;
	NodeRequest &c = request_state(m.h.req_id, m.h.attempt);
	if (c.over && m.h.type != K_POLL && m.h.type != K_PULL)
		return nullptr;
	c.clients.last = known ? std::max(c.clients.last, seen) : seen;
	if (src >= lay.N)
		c.clients.heard[src] = now;
	return &c;
}

// A client's poll of request c: the request over, or what the client says of it (its common checkpoint, the last
// stage's step it knows, its shard's holders); answered the way it came (Membership::answer_poll)
void Node::poll_msg(NodeRequest &c, const Msg &m, const ReturnPath &from)
{
	const Poll poll = poll_of(m.h);
	if (poll.done && !c.over)
		over(c);
	PollData p;	// the nodes the client asks of (Settings::ask_neighbours); its shard's holders (Tell the holders)
	if (!unpack_poll(m.data, p))
		p = PollData{};
	if (!c.over) {
		common_heard(c, m.h.attempt, poll.common, poll.below);	// the client's common checkpoint
		if (m.h.attempt == c.attempt && poll.last != -1)	// Get's bound: the last stage's step the client knows
			c.peers.heard_top(poll.last);
		if (m.h.attempt == c.attempt && !p.holders.empty())
			c.recovery.holders_told(p.holders, lay.N);
	}
	membership_.answer_poll(from, poll.number, c.id, p.about);
}

void Node::tick(uint64_t t)
{
	clock_.event_at(t);
	const uint64_t now = clock_.now();
	if (!clock_.started())
		return;
	ran(t);
	if (membership_.tells_now()) {	// Tell, every poll period
		membership_.tell(REC_PERIODIC, directory_.neighbours(membership_.shard()));
		for (auto &[k, c] : requests_)	// a node caught up: its record has said so now
			if (c.state.caught_up())
				c.state.catch_up_ends();
		versions_due();
		// a request no client asked about for a long time goes, its checkpoints with it (Drop)
		for (auto it = requests_.begin(); it != requests_.end();) {
			if (now - it->second.clients.last > s_ns(set.expire_s)) {
				drop_state(it->second, true);
				drop_checkpoints(it->first, INT32_MAX);
				it = requests_.erase(it);
			} else
				++it;
		}
		checkpoints_.expire([&](uint32_t r) { return requests_.count(r) > 0; });	// Drop: of requests not known here
		contacts_.expire_clients(now);
	}
	membership_.load_home_again();
	clock_.tick_begins();
	transport_.pace();	// On its way: what waits for its link up (node_states.cpp), when nothing wakes it for that
	for (auto &[r, c] : requests_)	// ... the copies a pusher sends of its shard's checkpoints (Take and keep)
		pushing_.push_copies(c);
	bulk_pulling_.tick(requests_);	// ... and what comes to it in pieces, at its pace
	if (membership_.ready()) {
		if (set.prompts_at_once > 0 && lay.stage(membership_.shard()) == 0)
			give_back();
		for (auto &[k, c] : requests_)
			if (!c.over)
				tick_request(c);
	}
	clock_.wake_for_due(net);
}

// every tick, a request's share: the head's rows given; what nobody can need any more goes; the state taken from a
// checkpoint, or asked for whole; the request goes on and what it waits for is looked at; that pulled for by name, a
// dead end found (Pulling). Of no state too, and none to take: the head's input of a step whose partial sum of the
// head it promised is waited for (its rows are of no state: head_input_missing), else the token of that step waits
// for this node's rows until it holds a state (a shard lost: its new node, ready, has nothing to take)
void Node::tick_request(NodeRequest &c)
{
	head_next(c);
	trim_due(c);
	// Get: its own checkpoint, when it has no state, one that cannot go on, or one behind its own checkpoint within the
	// bound (best_source)
	from_checkpoint(c);
	bulk_pulling_.ask_state(c);
	if (c.state.held())
		advance(c);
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
	c.wait.wait_ends(now, set, c.incoming);
	c.asked.wait_changed();
}

// the state goes: what it waited for, and what it heard of how far the others are in this state's steps
void Node::waits_dropped(NodeRequest &c)
{
	c.peers.state_dropped();
	wait_ends(c);
}

}	// namespace protocol
