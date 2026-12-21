// The node itself (node.h): its start; a message, handled as it came (ReturnPath); a tick, each thing's and rule's
// share in its order, and each request's scheduling with its policies; woken; a request's life (a later attempt
// followed, its end, its expiry).
#include "protocol/node/node.h"

#include <algorithm>
#include <cstring>

#include "protocol/node/pushing/pushing_nodes.h"
#include "protocol/succession.h"


namespace protocol {

// Stay on one shard: with its memory empty, a node loads its home shard; nobody assigns it
void Node::start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<StoredCheckpoint> &checkpointed)
{
	const Event e(*this, t);
	clock_.start();
	checkpoints_.from_storage(checkpointed);	// those its storage holds when the process starts
	stored_shards_.from_storage(stored);
	directory_.restart(incarnation);
	assignment_.start_home(incarnation);
}

// The KV cache went (RequestActions::drop_kv_cache), and with it what this node would have made of it: the promises of
// it, the KV cache it was to give the nodes of its shard that asked, what came of how far the others are in its steps,
// what the wait learned of how its values are pulled. The values it holds stay: a value is the
// request's, of no KV cache or shard, and goes by retention (Retain), at a new attempt (follow), with the request, or with
// the node's memory. The head's rows being computed went with the KV cache: the scheduling gives them again, if some are
// still due (Computing::head_next: the caller's, or the next tick's; a reaction schedules nothing).
void Node::kv_cache_dropped(RequestDelivery &d)
{
	d.transfer.giving_ends();
	d.promised.kv_cache_dropped(false, assignment_.roles());
	d.arrivals.kv_cache_dropped();
	wait_changed(d);
}

// A coordinator has every token of the request (poll_done): its KV cache, values and checkpoints go, its tokens stay
// (other coordinators of it may pull them) until it expires (Settings::expire_s), and nothing more is done for it
// (EndRequest); what comes of its values, the promises of them, and its checkpoints go (Drop: a request's, once its
// coordinator has every token); pushing to the late ends
void Node::over(RequestDelivery &d, int told_by)
{
	NodeRequest &c = d.request;
	if (told_by >= 0)
		log.logf("request {} is over: its coordinator has every token (node {} says so)", c.id(), told_by);
	else
		log.logf("request {} is over: its coordinator has every token", c.id());
	actions_.drop_kv_cache(c);
	kv_cache_dropped(d);
	actions_.end(c);
	rows_pulling_.forget(c.id());
	d.receiving.drop_values();
	d.promised.kv_cache_dropped(true, assignment_.roles());
	drop_checkpoints(d, CheckpointRetention{});
	pushing_.request_over(c.id());
}

// No coordinator asked about the request for Settings::expire_s (ExpireRequest): its KV cache goes, its checkpoints with
// it (Drop), and what pushing and the policies keep of it; the caller then lets the request go
void Node::expire(RequestDelivery &d)
{
	NodeRequest &c = d.request;
	actions_.expire(c);
	actions_.drop_kv_cache(c);
	kv_cache_dropped(d);
	drop_checkpoints(d, CheckpointRetention{});
	rows_pulling_.forget(c.id());
	pushing_.request_gone(c.id());
	policies_.request_gone(c.id());
}

// Drop: the checkpoints a recomputation can no longer start from (kept), of every shard, in the storage
// (StoredCheckpoints::drop), what of them is coming in pieces, and what of them waits to go on the link up or is kept
// there for pieces asked again
void Node::drop_checkpoints(RequestDelivery &d, const CheckpointRetention &kept)
{
	const NodeRequest &c = d.request;
	checkpoints_.drop(c.id(), kept);
	d.receiving.drop_checkpoints(kept);
	transport.up.unsend(c.id(), kept);
	transport.up.forget_checkpoints(c.id(), kept);
}

// Follow the attempt (RequestActions::follow), its KV cache dropped first: what came of the values that went goes; the
// start before is kept no more, unless the completed checkpoint or later; it catches up no more; its checkpoints go out
// from the first (Where); a KV cache given in the attempt before is of no use (In flight), and one asked for starts over.
// Then the attempt's start is taken, the caller's.
void Node::follow(RequestDelivery &d, uint64_t attempt)
{
	NodeRequest &c = d.request;
	actions_.drop_kv_cache(c);
	kv_cache_dropped(d);
	actions_.follow(c, attempt);
	d.receiving.drop_values();
	drop_checkpoints(d, checkpoint_retention(c));
	d.catching.ends();
	d.replication.attempt_begins();
	d.transfer.attempt_begins();
}

void Node::message(uint64_t t, Msg &&m)
{
	const Event e(*this, t);
	handle(std::move(m), -1);
}

// a message that came straight (via -1), or passed on to this node by node via
void Node::handle(Msg &&m, int via)
{
	const uint64_t now = clock_.now();
	const int src = m.h.src;
	if (!clock_.started() || src < 0 || src == id)
		return;
	clock_.ran(now, ms_ns(set.poll_ms));
	const ReturnPath from{ src, via };
	const bool heard_you = take_heard(m.h);
	contacts.heard_from(from, heard_you, now);
	if (m.h.type == MsgKind::value || m.h.type == MsgKind::checkpoint ||
	    (!m.data.empty() && (m.h.type == MsgKind::kv_cache || m.h.type == MsgKind::shard || m.h.type == MsgKind::rows)))
		down.came(now);	// a value, a checkpoint, a KV cache, a shard's range, a step's rows, or a piece of one: the missing timeout starts again (Pull)
	if (m.h.type == MsgKind::pull && !m.h.request_id) {	// of no request: a shard's ranges
		shard_pull_msg(m, from);
		return;
	}
	switch ((MsgKind)m.h.type) {
	case MsgKind::shard:
		shard_msg(m, from);
		return;
	case MsgKind::rows_ask:		// of no request's state here: the ask carries what its rows are of
		rows_giving.ask_in(m, from);
		return;
	case MsgKind::rows:
		rows_msg(m);
		return;
	case MsgKind::record:
		record_msg(m, from);
		return;
	case MsgKind::assign:
		assign_msg(m, from);
		return;
	case MsgKind::relay: {		// passed on to this node: taken as if its sender had sent it here
		Msg inner;
		if (transport.relay_msg(m, inner))
			handle(std::move(inner), src);
		return;
	}
	default:
		break;
	}
	const bool learnt = requests_.count(m.h.request_id) == 0;	// m tells this node of the request first
	RequestDelivery *r = request_of_msg(m);
	if (!r)
		return;
	RequestDelivery &d = *r;
	// The request itself, if this node lacks it, pulled of the one that sent m, the way m came (Pulling::pull_request_of):
	// its requester whenever it asks for the tokens (it has the request; it asks while no token comes, protocol/requester,
	// so a request lost in flight to every node is in the network again within a poll period or two); a node or a
	// coordinator when m tells this node of the request first (a node that restarted knows of no other yet)
	if (m.h.type != MsgKind::request)
		Pulling(pulling, d).pull_request_of(from, learnt);
	switch ((MsgKind)m.h.type) {
	case MsgKind::request:
		request_msg_in(d, std::move(m));
		break;
	case MsgKind::value:
		value_in(d, std::move(m), from);
		break;
	case MsgKind::pull:
		PullServing(pull_serving, d).pull_msg(m, from);
		break;
	case MsgKind::poll:
		poll_msg(d, m, from);
		break;
	case MsgKind::checkpoint:
		checkpoint_msg(d, m, from);
		break;
	case MsgKind::kv_cache_ask:
		if (PullServing(pull_serving, d).kv_cache_ask_msg(m, from))
			kv_cache_chain.snapshot_begins(d.request);
		break;
	case MsgKind::kv_cache:
		kv_cache_msg(d, m, from);
		break;
	default:
		break;
	}
}

// The request message m is of, as it lives on this node. A request lives on a node while a coordinator's message reached
// it, itself or through other nodes, within Settings::expire_s (from when it came, before any coordinator). Nodes pass that
// age on; they cannot make it newer. Its requester's messages make it no newer either: the request, which begins it
// here, and its pulls of the tokens, which are answered while it lives and make it known where it is not (the request
// lost in flight: handle pulls it then). nullptr: m is of a request expired, not known and of another node's or a
// coordinator's, or over and m is not a pull (its tokens are answered) nor a poll
RequestDelivery *Node::request_of_msg(const Msg &m)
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
	// The request as this node has it: new here (LearnRequest), or a greater attempt taken (Follow the attempt); then
	// the attempt's start taken, if it can be now (the empty KV cache: the request goes on from it; from a checkpoint,
	// once read). A node that first hears of a request while ready starts from the empty KV cache (from a checkpoint,
	// when the attempt starts from one); one that is loading its shard has none.
	auto it = requests_.find(m.h.request_id);
	RequestDelivery &d = known ? it->second : requests_[m.h.request_id];
	NodeRequest &c = d.request;
	bool begins = !known;
	if (!known) {
		// its coordinators, written twice in this event, as they were: heard of now, as the node learns it (what it
		// sends as it takes the start and begins a step says so), then as m tells of them, below
		c.heard.coordinators = RequestCoordinators(now, layout_place(layout, m.h.request_id, id));
		actions_.learn(c, m.h.request_id, m.h.attempt);
	} else if (m.h.attempt > c.attempt() && !c.over()) {
		follow(d, m.h.attempt);
		begins = true;
	}
	if (begins && kv_cache_chain.take_start(c))
		schedule(d);
	if (c.over() && m.h.type != MsgKind::poll && m.h.type != MsgKind::pull)
		return nullptr;
	if (!known)	// its coordinators as m tells of them: at the request's start, if the request came from its requester
		c.heard.coordinators = RequestCoordinators(seen, layout_place(layout, c.id(), id), layout.is_requester(src) && m.h.type == MsgKind::request);
	else if (!layout.is_requester(src))
		c.heard.coordinators.heard_of(seen);
	if (layout.is_coordinator(src))
		c.heard.coordinators.heard_from(src, now);
	return &d;
}

// A coordinator's poll of request c: the request over, or what the coordinator says of it (its completed checkpoint, the last
// stage's step it knows and the lowest progress in the poll's attempt, the locations of its shard's start,
// this node's place in the order of succession, the tokens it lacks);
// answered the way it came (RecordExchange::answer_poll). A coordinator before this node's own in the order polls: this node's
// coordinator steps down for it (protocol/succession.h). Tokens it brought: the request goes on at once, as with any token.
// Passed on by a node of its shard (poll_forwarded: Node::forward_poll), the coordinator's word all the same, but for what
// was that node's own (its place, the nodes asked of): not answered, nor stepped down for; asked to pass it on
// (poll_forward: this node its shard's representative), it does
void Node::poll_msg(RequestDelivery &d, const Msg &m, const ReturnPath &from)
{
	NodeRequest &c = d.request;
	PollMsg poll;
	if (!decode(m, poll))
		poll.data = PollData{};
	const PollData &p = poll.data;	// the nodes the coordinator asks of (Settings::ask_neighbours); its shard's locations
	if (poll.done && !c.over())
		over(d);
	if (!c.over()) {
		if (c.heard.completed_checkpoint.rise(poll.completed_checkpoint))	// the coordinator's completed checkpoint, risen
			drop_checkpoints(d, checkpoint_retention(c));
		if (m.h.attempt == c.attempt()) {	// the last stage's step and the lowest progress the coordinator knows
			if (poll.last_stage_progress != -1)
				c.heard.peers.raise_last_stage_watermark(poll.last_stage_progress);
			c.heard.peers.raise_low_watermark(poll.lowest_progress);
			if (!p.locations.empty()) {	// of its shard's start: passed on, those of every node of it, this one too
				std::vector<int> l = p.locations;
				std::erase(l, id);
				c.heard.start.locations_told(l, layout.N);
			}
		}
		if (!poll.forwarded)
			c.heard.coordinators.set_place(p.place);
		if (c.shape().M() >= 1)
			for (size_t i = 0; i < p.tokens.size(); i++)
				set_token(d, c.shape().M() - 1 + p.tokens_from + (int32_t)i, p.tokens[i], 0, false, from.src);
	}
	if (!poll.forwarded) {
		if (coordinator_role.steps_down_to(c, from.src))
			step_down(c, from.src);
		if (poll.forward)
			forward_poll(c, poll, m.h.attempt);
		record_exchange.answer_poll(from, poll.number, c.id(), p.about);
	}
	if (!c.over() && c.shape().M() >= 1 && !p.tokens.empty())
		schedule(d);
}

// This node its shard's representative, the coordinator's poll passed on to the other nodes its directory has on its shard
// that are alive: what the coordinator says of the request (its attempt, the completed checkpoint, the progress, the
// tokens this node was sent, whether it is over, where the shard's start is), not this node's own (its place, the nodes
// asked of), as passed on (poll_forwarded): each takes it as the coordinator's word, and hears of the coordinator by it,
// without answering it. A poll a shard, not a poll a node of it: one more datagram for each of them a poll period
void Node::forward_poll(const NodeRequest &c, const PollMsg &poll, uint64_t attempt)
{
	if (assignment_.shard() < 0)
		return;
	PollMsg f = poll;
	f.forward = false;
	f.forwarded = true;
	f.data.place = -1;
	f.data.about.clear();
	Msg m = transport.msg(MsgKind::poll, RequestTag{ c.id(), attempt, c.heard.coordinators.age(clock_.now()) });
	encode(m, f);
	for (int x : directory_.nodes_on(assignment_.shard()))
		if (x != id && contacts.alive(x))
			transport.to(x, Msg(m));
}

void Node::tick(uint64_t t)
{
	const Event e(*this, t);
	const uint64_t now = clock_.now();
	if (!clock_.started())
		return;
	clock_.ran(t, ms_ns(set.poll_ms));
	if (log.tracing())
		judged(now);
	const bool period_now = now - period_at >= ms_ns(set.poll_ms);
	if (period_now) {
		period_at = now;
		period();
	}
	record_exchange.answers_due();	// to the nodes that became ready, at its turn
	assignment_.load_home_again();
	shard_pulling_.tick();	// the shard it loads, pulled into its storage
	rows_pulling_.tick();	// ... and the rows of the tables it reads, those of the nodes that hold them
	if (shard_pulling_.failed() || rows_pulling_.failed())
		load_failed();
	clock_.tick_begins();
	coordinator_role_due();	// the coordinator's role, taken over when due (node_records.cpp)
	push_copies();	// as its link up has room, when nothing wakes it for that
	bulk_pacing.tick(requests_);	// ... and what comes to it in pieces, at its pace
	for (auto &[k, d] : requests_) {
		NodeRequest &c = d.request;
		// Retain: what nobody can need any more goes, on a shard or not
		if (!c.over())
			drop_values(d);
	}
	give_back();	// prompts_at_once: one given back to make room, if the policy has one
	if (assignment_.shard() >= 0)
		for (auto &[k, d] : requests_) {
			NodeRequest &c = d.request;
			if (!c.over())
				tick_request(d);
		}
	// what changed of it in the tick and in the events before it, told; else, at a poll period, what was told before told
	// once more (the record told now is the whole record: it tells that too)
	if (!record_exchange.tell_news() && period_now)
		record_exchange.retell();
	clock_.wake_for_due(net);
}

// Once every poll period: the records of the nodes it depends on and has not heard from asked for (Contacts::probes_due: those it sends to, those of its shard), the directory's digest,
// the request itself pulled where this node lacks it (Pulling::pull_request), the requests no coordinator asked about
// for expire_s gone (expire), and what delivery, the storage and the contacts keep of what is gone. Drop: of requests
// not known here; those given are no longer in flight once they have left the link up, their bytes kept ask_after_ms
// more, for the pieces pulled again
void Node::period()
{
	const uint64_t now = clock_.now();
	std::vector<int> mates;
	if (assignment_.shard() >= 0)
		for (int x : directory_.nodes_on(assignment_.shard()))
			if (x != id)
				mates.push_back(x);
	for (int x : contacts.probes_due(mates, now))
		record_exchange.ask(x);
	record_exchange.versions_due();
	for (auto &[k, d] : requests_)
		Pulling(pulling, d).pull_request();
	for (auto it = requests_.begin(); it != requests_.end();) {
		if (it->second.request.heard.coordinators.expired(now, s_ns(set.expire_s))) {
			expire(it->second);
			it = requests_.erase(it);
		} else
			++it;
	}
	transport.up.expire(now, ms_ns(set.ask_after_ms));
	checkpoints_.expire([&](uint32_t r) { return requests_.count(r) > 0; });
	contacts.expire_others(now);
}

// every tick, a request's share on a node of a shard. Ready: the head's rows given; the attempt's start taken, or a
// KV cache asked for; the request goes on. Ready or loading its shard: what it waits for is looked at; that pulled
// for by name, a lost value found (Pulling). Loading, what the first step from the start needs is waited for
// (first_step_missing): whether the start can progress is known while the shard loads, not once it has the
// start. Ready with no KV cache (the start's checkpoint pulled): the head's input of a step whose partial sum of the head
// it promised is waited for (its rows are of no KV cache: head_input_missing), else the token of that step waits for
// this node's rows until it holds a KV cache
void Node::tick_request(RequestDelivery &d)
{
	NodeRequest &c = d.request;
	if (assignment_.ready()) {
		computing.head_next(c);
		if (kv_cache_chain.take_start(c))	// the attempt's start taken, if it can be now
			schedule(d);
		// the scheduler's policy: a KV cache it can progress from, and no node of its shard so far on it should catch up
		// (Policies::catch_up_due), asks for none; else one is asked for
		if (can_progress_from(c, true) && !policies_.catch_up_due(c))
			d.transfer.asking_ends();
		else
			BulkPulling(bulk_pulling, d).ask_kv_cache();
		if (c.kv_cache().held())
			schedule(d);
	}
	look_at_wait(d);
	// a round of pulling: the nodes asked widened when those asked first give no hope; once the answers settled
	// (Policies::lost_check_due) a lost value looked for (lost_value, request/locations.h) and declared (DeclareLost);
	// what is missing pulled; the rest asked about
	Pulling p(pulling, d);
	p.widen();
	if (policies_.lost_check_due(d))
		if (const std::optional<ValueName> lost = lost_value(c, p.locations(), assignment_.context(), d.receiving.all_incoming()))
			actions_.declare_lost(c, *lost);
	p.pull_pieces();
	p.ask();
}

// Woken (NodeNetwork::wake_at): at a decision's time (reached), the node ticks, which sends what waits for its link up too;
// else its link up is free, as it reckons, and what waits for it goes
void Node::woken(uint64_t t)
{
	const Event e(*this, t);
	if (!clock_.started())
		return;
	if (clock_.woken_for_due(t)) {
		tick(t);
		return;
	}
	push_copies();
}

// The copies it sends of its shard's checkpoints, begun as its link up has room (Where); what waits for it goes at the
// event's ends (Event)
void Node::push_copies()
{
	for (auto &[r, d] : requests_)
		CheckpointCopies(checkpoint_copies, d).send();
}

// What it waits for changed (ValueWait; its answers went with it: RequestActions::wait_for, wait_ends): what delivery
// learned of it goes too: how each value was pulled, but when each last came, kept missing_timeout_ms, and the
// pulls of what still comes (Receiving::wait_changed); the nodes asked are as not asked (AskedPeers::wait_changed)
void Node::wait_changed(RequestDelivery &d)
{
	d.receiving.wait_changed(clock_.now(), set);
	d.asked.wait_changed();
}

// For the trace (DeclareFailed, HeardAgain), every tick: each request's coordinator, of which it has heard nothing for
// failure_timeout_ms (as it takes the coordinator's role over). The nodes' are traced as Contacts changes
void Node::judged(uint64_t now)
{
	auto declare = [&](uint32_t req, uint64_t attempt, int of, bool fails) {
		const std::pair<uint32_t, int> k{ req, req ? -1 : of };
		if (fails == (failed.count(k) > 0))
			return;
		if (fails)
			failed.insert(k);
		else
			failed.erase(k);
		log.transition(fails ? "DeclareFailed" : "HeardAgain", req, attempt, "of={}", of);
	};
	for (const auto &[k, d] : requests_) {
		const NodeRequest &c = d.request;
		if (!c.over())
			declare(k, c.attempt(), c.heard.coordinators.last_heard(), now - c.heard.coordinators.last() > ms_ns(set.failure_timeout_ms));
	}
}

uint64_t node_tables_most(const Layout &layout)
{
	constexpr uint64_t map_node = 32 + 16;	// a std::map's or std::set's node besides its element: its links and colour, and malloc's
	uint64_t stores = 0;
	for (const std::set<int> &s : layout.stores)
		stores += s.size();
	const uint64_t contacts = sizeof(Contact) + 1 + 2 * sizeof(uint64_t) + 1 + sizeof(int) + map_node + sizeof(std::pair<uint64_t, int>);
	const uint64_t directory = sizeof(DirectoryEntry) + 3 * sizeof(int) + 2 * sizeof(uint64_t);
	const uint64_t peers = map_node + sizeof(int) + sizeof(PeerStatus) + (uint64_t)layout.G * sizeof(int32_t);
	const uint64_t delivery = 3 * (map_node + sizeof(int) + 2 * sizeof(uint64_t));
	return (uint64_t)layout.N * (contacts + directory + peers + delivery) + stores * sizeof(int);
}

}	// namespace protocol
