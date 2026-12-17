#include "protocol/client/client.h"

#include <algorithm>
#include <cstdio>
#include <string>

#include "protocol/request_steps.h"
#include "protocol/succession.h"

using namespace base;

namespace protocol {

// ---- Client

// From what its node has of the request (ClientStart): the request and its tokens, the attempt, and the common checkpoint
// and the level below that the polls of the attempt told, which it tells from the start (the floor of a start: The start)
Client::Client(const Layout &l, const Settings &s, NodeNetwork &io, int id, ClientStart &&start)
	: lay(l), set(s), id(id), node(l.device_of(id)), req_id(start.req_id),
	  M(RequestSteps((int)start.request.prompt.size(), start.request.chunk_len).M()), io(io),
	  tokens_(start.request.n_gen, std::move(start.request.tokens)), places_(l.N, -1), nodes_(l, s, req_id), dead_ends_(req_id),
	  polls_(l, s), assignments_(l, s)
{
	req = std::move(start.request);
	if (start.attempt)
		attempt_ = start.attempt;
	last_step_ = tok_top_ = attempt_start(attempt_);
	common_.attempt_begins(attempt_start(attempt_));
	common_.heard(start.common, start.below);
	polls_.telling(common_);
}

Msg Client::msg(MsgKind k) const
{
	Msg m = make_msg((uint16_t)k, req_id, 0, 0, 0);
	m.h.attempt = attempt_;
	m.h.src = id;
	m.h.from = -1;
	return m;
}

// a question to node n: directly, and through a few nodes heard lately when Contact::relay_due says so (the
// relay feature, relay.cpp; as for the nodes)
void Client::ask_to(int n, Msg &&m)
{
	if (nodes_.relay_due(n, now_))
		through_others(n, m, false);
	send(n, std::move(m), false);
}

// m to node n through a few nodes heard lately, chosen as a node chooses them (relays_to): those known to hear n
// first, the nodes that said they heard from it within gone_ms among them (ask_neighbours)
void Client::through_others(int n, const Msg &m, bool reliable)
{
	for (int r : relays_to(
		     lay, set, id, n, now_, set.relays, [this](int x) -> const Contact & { return nodes_.contact(x); },
		     [this](int x) { return nodes_.shard_of(x); }, [&](int x) { return nodes_.said_heard(x, n, now_); }))
		send(r, relay_wrap(msg(K_RELAY), n, m), reliable);
}

// An answer to a node's question, as a node's goes (answer_way, relay.h)
void Client::answer(const ReturnPath &asker, Msg &&m, bool reliable)
{
	const AnswerWay w = answer_way(asker, set, [this](int n) { return nodes_.relay_due(n, now_); });
	if (w.others)
		through_others(asker.src, m, reliable);
	send(w.to, w.wrapped ? relay_wrap(msg(K_RELAY), asker.src, m) : std::move(m), reliable);
}

// any message to node n, directly (until n says it heard this client, ask_to counts from the first). It
// says whether this client hears n, as a node's does (Transport::to): n asks this client through others too
// when it does not.
void Client::send(int n, Msg &&m, bool reliable)
{
	nodes_.sent_to(n, now_);
	set_heard(m.h, nodes_.hears(n, now_));
	if (reliable)
		io.send(n, std::move(m));
	else
		io.datagram(n, std::move(m));
}

void Client::start(uint64_t t)
{
	if (!fits()) {
		io.log("client " + std::to_string(id) + ": request " + std::to_string(req_id) + " does not fit in the nodes' " +
		       std::to_string(set.n_ctx) + " positions: not started");
		return;
	}
	now_ = t;
	nodes_.start(t);
	tokens_.start(t);
	on_ = true;
	polls_.start(now_);	// the first poll at once
}

// The tokens it has in order, from out()[from] to out()[to - 1], handed on to the requester: as they come, and those it
// pulls (lost on the way)
void Client::hand_on(size_t from, size_t to)
{
	if (!lay.is_requester(req.requester))
		return;
	for (size_t i = from; i < std::min(to, tokens_.out().size()); i++) {
		Msg m = msg(K_VALUE);
		set_name(m.h, ValueName{ V_TOKEN, 0, 0, M - 1 + (int32_t)i });
		m.data = pack_token(tokens_.out()[i]);
		io.datagram(req.requester, std::move(m));
	}
}

void Client::tick(uint64_t t)
{
	now_ = t;
	if (on_ && polls_.period_due(now_))
		period();
}

// the tokens it lacks, by name: from the nodes of stage 0, and the next two from the last stage's
void Client::want()
{
	std::vector<ValueName> names;
	for (int t : tokens_.missing())
		names.push_back(ValueName{ V_TOKEN, 0, 0, M - 1 + t });
	if (names.empty())
		return;
	tokens_.pulled(now_);
	const std::vector<ValueName> two(names.begin(), names.begin() + std::min<size_t>(2, names.size()));
	for (int n = 0; n < lay.N; n++) {
		const int q = nodes_.shard_of(n);
		if (q < 0 || !(lay.first_stage(q) || lay.last_stage(q)))
			continue;
		Msg m = msg(K_PULL);
		m.data = pack_names(lay.first_stage(q) ? names : two);
		ask_to(n, std::move(m));
	}
}

void Client::message(uint64_t t, Msg &&m)
{
	now_ = t;
	handle(std::move(m), -1);
}

// a message that came straight (via -1), or passed on to this client by node via
void Client::handle(Msg &&m, int via)
{
	const int src = m.h.src;
	if (on_ && src == req.requester && m.h.type == K_PULL && m.h.req_id == req_id) {	// the requester lacks tokens
		std::vector<ValueName> names;
		if (unpack_names(m.data, names))
			for (const ValueName &n : names)
				if (n.kind == V_TOKEN && n.step >= M - 1)
					hand_on(n.step - (M - 1), n.step - (M - 1) + 1);
		return;
	}
	if (!on_ || !lay.is_node(src))
		return;
	const ReturnPath from{ src, via };
	const bool heard_you = take_heard(m.h);
	nodes_.heard_from(src, now_, from, heard_you);
	if (m.h.type == K_RELAY) {	// an answer passed on
		Msg inner;
		if (relay_to(m.h) != id || !relay_unwrap(m, inner))
			return;
		handle(std::move(inner), src);
		return;
	}
	if (m.h.req_id != req_id)	// what goes to a client names its request (a record too)
		return;
	switch ((MsgKind)m.h.type) {
	case K_RECORD:
		record_msg(m, src);
		return;
	case K_VALUE:
		token_msg(m, src);
		return;
	case K_PULL:
		pull_msg(m, from);
		return;
	default:
		return;
	}
}

// A node's record, the newest: one told later in the node's life, or in a later life (an older one is a telling that
// came late). A node whose storage was wiped tells older ones until its neighbours tell it its last incarnation
// (docs/protocol.md, Records): meanwhile its last record before stands. A node that refuses an assignment (Assign)
// answers with its record as it is then, as it answers a poll: it is taken alike, and the shard is decided again with
// it (it shows why: the node has moved on, or its record changed)
void Client::record_msg(const Msg &m, int src)
{
	NodeRecord rec;
	std::vector<ValueName> names;
	if (!unpack_record(m.data, rec, names))
		return;
	const uint16_t why = why_of(m.h);
	if (why != REC_POLL && why != REC_REFUSE)
		return;
	// the requests over at the node (Drop, told on): its own is not while it polls, and of the others it says nothing
	std::erase_if(rec.requests, [](const RequestStatus &s) { return s.over; });
	// when the question it answers went: the poll it echoes, or the assignment it refuses (0: not known)
	uint64_t asked = 0;
	if (why == REC_REFUSE) {
		asked = assignments_.refused(src, refused_of(m.h));
	} else {
		nodes_.answered(src, echo_of(m.h));
		asked = polls_.sent_at(echo_of(m.h));
	}
	nodes_.record_in(src, std::move(rec), asked, now_);
}

// A token, from node src: collected, those it adds logged; with every token the client says so at once, and a later
// token that came before an earlier one has the earlier pulled
void Client::token_msg(const Msg &m, int src)
{
	const ValueName n = value_name(m.h);
	const int k = n.step - (M - 1);
	const int32_t tok = token_in(m.data);
	if (n.kind != V_TOKEN || k < 0 || k >= req.n_gen || tok == NO_TOKEN)
		return;
	// made in this attempt: the last stage did the step (Get's bound)
	if (made_in_attempt(m.h) && m.h.attempt == attempt_)
		tok_top_ = std::max(tok_top_, n.step);
	const CollectedTokens::Came c = tokens_.came(k, tok, now_);
	if (!c.fresh) {
		if (c.had != tok) {
			char buf[160];
			snprintf(buf, sizeof(buf), "client %d: WRONG: request %u token %d: %d from node %d, had %d", id, req_id, k, tok,
				 src, c.had);
			io.log(buf);
		}
		return;
	}
	for (size_t i = c.from; i < tokens_.out().size(); i++) {
		char buf[120];
		snprintf(buf, sizeof(buf), "client %d: request %u token %zu (from node %d)", id, req_id, i, src);
		io.log(buf);
	}
	hand_on(c.from, tokens_.out().size());
	// with every token it says so at once (POLL_DONE), not at the next period (unless held: the simulation's)
	if (done() && !done_poll_ && !simulation.hold_done)
		poll();
	// a later token came before an earlier one: that one's push was lost
	if (!done() && now_ - tokens_.pulled_at() > ms_ns(set.trip_ms) && tokens_.lacks_earlier())
		want();
}

// A node of stage 0 pulls: the request, a token the client has
void Client::pull_msg(const Msg &m, const ReturnPath &from)
{
	std::vector<ValueName> names;
	if (!unpack_names(m.data, names))
		return;
	const std::vector<int32_t> &out = tokens_.out();
	for (const ValueName &n : names) {
		const int k = n.step - (M - 1);
		if (n.kind == V_REQ) {
			Request r = req;
			r.tokens = out;
			Msg a = msg(K_REQUEST);
			a.data = pack_request(r);
			answer(from, std::move(a), true);
		} else if (n.kind == V_TOKEN && k >= 0 && k < (int)out.size()) {
			Msg a = msg(K_VALUE);
			set_name(a.h, n);
			a.data = pack_token(out[k]);
			answer(from, std::move(a), false);
		}
	}
}

// once every poll period: what the view says, the two decisions, the next poll
void Client::period()
{
	View v = nodes_.view(now_);
	// another client has started a new attempt: follow it; the records the nodes tell once the next poll has
	// told them of it will count
	const uint64_t top = nodes_.greatest_attempt(v);
	if (top > attempt_) {
		follow(top);
		v.clear();
	}
	// Polling: it decides only in a period in which some node answered its latest poll. One that hears no node is the
	// one cut off: the records it has stand for gone_ms after each node's last answer, and it would take the
	// shards' nodes to be gone one shard after another while still counting the others there
	bool answered = false;
	for (int n = 0; n < lay.N && !answered; n++)
		answered = nodes_.of(n).poll == polls_.poll_no();
	if (answered && !v.empty()) {
		assignments_.refresh(v);
		for (const RememberedDeadEnds::Found &f : dead_ends_.dead_ends_seen(v, attempt_)) {
			char buf[200];
			snprintf(buf, sizeof(buf), "client %d: request %u: shard %d's checkpoint at step %d is at a dead end for node %d (%zu holders told)",
				 id, req_id, f.shard, f.step, f.node, f.holders);
			io.log(buf);
		}
		ShardSummary pic(lay, set, req_id, attempt_, v);
		// each node's place in the order of succession, among those that can be spared as the view has them
		std::vector<char> spare(lay.N, 0);
		for (const Assignments::Move &mv : assignments_.possible_moves(pic, false))
			spare[mv.node] = 1;
		places_ = succession_places(req_id, spare);
		// the gone nodes a pending decision rests on (Assign's, Recompute's, below) are polled in every poll while it
		// is pending, not by the backoff, and stay asked for through the periods that decide nothing: whenever the rest
		// lets the decision go, it is on one poll
		polls_.probes_cleared();
		// The common checkpoint, by the checkpoints the holders that are there hold (not quiet: told, it has the nodes
		// drop the older ones); told to the nodes, with the level below. The start: a recomputation starts from it
		// (made again after dead_start has had its say), or from the empty state
		common_.moves_to(polls_.common_to_tell(pic.common_checkpoint(true, dead_ends_), common_));
		polls_.telling(common_);
		assign(pic);
		recompute_if_due(pic);
	}
	poll();
	if (!done())
		want();
}

// Recompute. Every judgement is on the newest records of the nodes that are there, not on the latest poll's answers
// alone: answers are lost now and then, and the chance that every shard answers within the same period falls
// exponentially with their number. Recompute's decision rests on the gone nodes of a shard without a usable state from
// the moment it lacks one, while a node of it may still take a state (reachable): once none can, it is on one poll
void Client::recompute_if_due(const ShardSummary &pic)
{
	const View &v = pic.view();
	std::vector<int> lacking;
	// Get's bound, and the kept line (kept_from: the values the nodes still keep), by the last stage's step
	const int32_t top = last_step(v);
	const int32_t hi = std::max(top, common_.common()), line = kept_from(top, M, set.chunks_kept, set.steps_kept);
	const std::vector<int> shards = pic.broken(dead_ends_, M + req.n_gen - 2, hi, line, simulation.blind, &lacking);
	bool on_poll = true;
	for (int n = 0; n < lay.N; n++)
		if (v.gone(n)) {
			if (std::find(lacking.begin(), lacking.end(), nodes_.shard_of(n)) != lacking.end())
				polls_.probe(n);
			if (std::find(shards.begin(), shards.end(), nodes_.shard_of(n)) != shards.end())
				on_poll = on_poll && polls_.absent(n, v);
		}
	if (!pic.loading_decides() && !pic.all_ready())
		return;
	// the start would be another if a quiet holder were not there: the recomputation waits for it; so it does while a
	// node last known on one of the shards that is gone was not polled in the latest poll (it may be back with the
	// shard's state)
	const bool waits = !on_poll || recompute_from(pic.common_checkpoint(true, dead_ends_)) !=
					       recompute_from(pic.common_checkpoint(false, dead_ends_));
	if (shards.empty() || waits || simulation.no_recompute || done() ||
	    (!simulation.blind && now_ - tokens_.last_came() < ms_ns(set.poll_ms)) ||
	    (simulation.on_recompute && !simulation.on_recompute(shards)))
		return;
	for (const auto &[q, counted] : dead_ends_.dead_start(shards, v, attempt_, common_.common())) {
		char buf[160];
		snprintf(buf, sizeof(buf), "client %d: request %u: the start, step %d, is at a dead end on shard %d (%zu holders said it)",
			 id, req_id, attempt_start(attempt_), q, counted);
		io.log(buf);
	}
	recompute(shards, recompute_from(pic.common_checkpoint(true, dead_ends_)));
}

void Client::follow(uint64_t top)
{
	char buf[120];
	snprintf(buf, sizeof(buf), "client %d: request %u: follows attempt %llu", id, req_id, (unsigned long long)attempt_count(top));
	io.log(buf);
	attempt_ = top;
	// The common checkpoint belongs to an attempt: the one told in this attempt's polls is its start (one above it
	// would have the nodes drop the checkpoint the attempt starts from), and so is the level below; the greatest ever
	// told rise with them. So does Get's bound.
	common_.attempt_begins(attempt_start(top));
	tok_top_ = last_step_ = attempt_start(top);
	polls_.telling(common_);
}

int32_t Client::last_step(const View &v)
{
	last_step_ = std::max(last_step_, nodes_.last_step(v, attempt_, tok_top_));
	return last_step_;
}

// Assign: a node to each shard without one
void Client::assign(ShardSummary &pic)
{
	const View &v = pic.view();
	for (int q = 0; q < lay.S; q++) {
		bool all_gone;
		const bool none = assignments_.without_node(q, pic, polls_, all_gone);
		if (all_gone)	// a decision rests on whether they are there: polled in every poll
			for (int n = 0; n < lay.N; n++)
				if (nodes_.shard_of(n) == q)
					polls_.probe(n);
		if (!none)
			continue;
		std::vector<Assignments::Move> moves = assignments_.movable(q, pic, simulation.blind);
		if (moves.empty())
			continue;
		const int x = moves[0].node;
		const NodeRecord &rec = v.at(x).rec;
		int from = -1;
		if (!Assignments::stores(rec, q)) {
			from = assignments_.fetch_from(x, q, v);
			if (from < 0)
				continue;
		}
		pic.without(x);
		assignments_.assigned(x, q, rec.version, from, now_, polls_.poll_no());
		counts_.assigns++;
		const Contact &cx = nodes_.contact(x);
		char buf[160];
		snprintf(buf, sizeof(buf), "client %d: request %u: shard %d has no node: assigns node %d (on shard %d, heard %.1f s ago, by its neighbours %.1f)", id, req_id, q, x, rec.shard,
			 cx.heard ? (now_ - cx.heard) / 1e9 : -1.0, nodes_.heard_by_neighbours(x) ? (now_ - nodes_.heard_by_neighbours(x)) / 1e9 : -1.0);
		std::string line = buf;
		if (from >= 0)
			line += ", fetched from node " + std::to_string(from);
		for (int n = 0; n < lay.N; n++)		// the shard's nodes it last knew: last heard, directly, by its neighbours
			if (nodes_.shard_of(n) == q) {
				const Contact &l = nodes_.contact(n);
				snprintf(buf, sizeof(buf), "; node %d heard %.1f s ago, directly %.1f, by its neighbours %.1f", n,
					 l.heard ? (now_ - l.heard) / 1e9 : -1.0, l.direct ? (now_ - l.direct) / 1e9 : -1.0,
					 nodes_.heard_by_neighbours(n) ? (now_ - nodes_.heard_by_neighbours(n)) / 1e9 : -1.0);
				line += buf;
			}
		io.log(line);
		if (io.tracing())
			io.trace("assign req=" + std::to_string(req_id) + " shard=" + std::to_string(q) + " node=" + std::to_string(x) +
				 " from=" + std::to_string(from));
		Msg m = msg(K_ASSIGN);
		set_assign(m.h, Assignment{ q, rec.version, from });
		m.data = pack_keep(moves[0].keep);
		ask_to(x, std::move(m));
	}
}

// the request's attempt goes up by one, from `start` (The start: the attempt carries it)
void Client::recompute(const std::vector<int> &shards, int32_t start)
{
	attempt_ = make_attempt(attempt_count(attempt_) + 1, start);
	common_.attempt_begins(start);	// the common checkpoint and the level below belong to an attempt (start is never
	tok_top_ = last_step_ = start;	// below the greatest level below told), and so does Get's bound
	counts_.recomputations.push_back(Recomputation{ now_, shards, attempt_ });
	std::string list;
	for (size_t i = 0; i < shards.size() && i < 8; i++)
		list += " " + std::to_string(shards[i]);
	char buf[220];
	snprintf(buf, sizeof(buf), "client %d: request %u is recomputed, attempt %llu from step %d: no usable state on shard%s%s",
		 id, req_id, (unsigned long long)attempt_count(attempt_), start, list.c_str(), shards.size() > 8 ? " ..." : "");
	io.log(buf);
	if (io.tracing())
		io.trace("recompute req=" + std::to_string(req_id) + " attempt=" + std::to_string(attempt_) + " start=" +
			 std::to_string(start) + " shards=" + std::to_string(shards.size()));
}

// The start: the step a recomputation starts from, the answers making the common checkpoint `made`: that one, or the
// empty state (-1) when it is older than the greatest level below ever told (the nodes drop what is older: Drop)
int32_t Client::recompute_from(int32_t made) const
{
	return made >= polls_.floor_told() ? made : -1;
}

// Polling: the next poll, with the common checkpoint and the level below, and Get's bound (the last stage's step in
// this attempt it knows); to a node whose record in the view has no usable state of the request in this attempt,
// the holders of its shard's checkpoints (Tell the holders: any_holder). Once it has every token, it says so
// (POLL_DONE): the nodes keep nothing of the request but its tokens (the evidence that the state is no longer needed
// comes from the one who needed it, as for the checkpoints: Drop). ask_neighbours: each node is asked of the nodes the
// client has not heard of for two poll periods that are its neighbours (on shards next to its own, as the client
// last knew them), those not gone first, then those heard of last the longest ago (to_ask_of); at most ABOUT_MOST in a
// poll
void Client::poll()
{
	const uint32_t latest = polls_.poll_no();
	polls_.next(now_);
	const bool say_done = done() && !simulation.hold_done;
	if (say_done && !done_poll_)
		done_poll_ = polls_.poll_no();
	const std::vector<char> due = polls_.due(nodes_, now_);
	const std::vector<int> asked = set.ask_neighbours && !say_done ? to_ask_of(due) : std::vector<int>{};
	View v(nodes_, now_);
	int32_t last = -1;
	if (!say_done) {
		v = nodes_.view(now_);
		last = last_step(v);
	}
	const int32_t s = attempt_start(attempt_), line = kept_from(last, M, set.chunks_kept, set.steps_kept);
	for (int n = 0; n < lay.N; n++) {
		if (!due[n])
			continue;
		Msg m = msg(K_POLL);
		set_poll(m.h, Poll{ polls_.poll_no(), common_.common(), set.keep_level_below ? common_.below() : common_.common(), last, say_done });
		PollData p;
		p.place = places_[n];
		const ViewEntry *f = v.of(n);
		if (!say_done) {	// the tokens from the first its record says it lacks, as many as a poll carries
			const RequestStatus *sd = f ? said(f->rec, req_id) : nullptr;
			p.tokens_from = std::min<int32_t>(sd ? std::max(sd->tokens, 0) : 0, (int32_t)tokens_.out().size());
			for (size_t i = p.tokens_from; i < tokens_.out().size() && p.tokens.size() < POLL_TOKENS_MOST; i++)
				p.tokens.push_back(tokens_.out()[i]);
		}
		for (int x : asked)
			if (x != n && p.about.size() < ABOUT_MOST && lay.neighbours(nodes_.shard_of(n), nodes_.shard_of(x)))
				p.about.push_back(x);
		if (set.any_holder && f && f->rec.shard >= 0 && f->rec.shard < lay.S) {
			const int q = f->rec.shard;
			const RequestStatus *sd = said(f->rec, req_id);
			const bool in = sd && sd->attempt == attempt_;
			if (!in || !sd->usable) {
				const int32_t lo = std::max(in && sd->done != NO_STATE ? std::max(s, sd->done + 1) : s, line - 1);
				p.holders = polls_.holders_for(q, lo, std::max(last, common_.common()), n, v, latest, dead_ends_);
				if (!p.holders.empty())
					dead_ends_.told(n, polls_.poll_no(), attempt_, q, p.holders);
			}
		}
		m.data = pack_poll(p);
		ask_to(n, std::move(m));
	}
}

// The nodes polled now (due) the client has not heard of for two poll periods, to ask their neighbours of: those not
// gone first, then those heard of last the longest ago, directly or through their neighbours
std::vector<int> Client::to_ask_of(const std::vector<char> &due) const
{
	const uint64_t P2 = 2 * ms_ns(set.poll_ms);
	auto last = [&](int n) { return std::max(nodes_.contact(n).heard, nodes_.heard_by_neighbours(n)); };
	std::vector<int> asked;
	for (int n = 0; n < lay.N; n++)
		if (due[n] && now_ - std::max(nodes_.contact(n).heard, nodes_.since()) > P2)
			asked.push_back(n);
	std::stable_sort(asked.begin(), asked.end(), [&](int a, int b) {
		return std::make_pair(nodes_.gone(a, now_), last(a)) < std::make_pair(nodes_.gone(b, now_), last(b));
	});
	return asked;
}

bool Client::told_done() const
{
	if (!done_poll_)
		return false;
	for (int n = 0; n < lay.N; n++)
		if (!nodes_.gone(n, now_) && nodes_.of(n).poll < done_poll_)
			return false;
	return true;
}

}	// namespace protocol
