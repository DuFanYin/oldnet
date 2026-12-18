#include "protocol/coordinator/client.h"

#include <algorithm>
#include <cstdio>
#include <string>

#include "protocol/request_steps.h"
#include "protocol/succession.h"
#include "protocol/trace.h"

using namespace base;

namespace protocol {

// ---- Client

// From what its node has of the request (ClientStart): the request and its tokens, the attempt, and the common checkpoint
// the polls told it, which it tells from the start
Client::Client(const Layout &l, const Settings &s, NodeNetwork &io, int id, ClientStart &&start)
	: lay(l), set(s), id(id), node(l.device_of(id)), req_id(start.req_id),
	  M(RequestSteps((int)start.request.prompt.size(), start.request.chunk_len).M()), io(io),
	  tokens_(start.request.n_gen, std::move(start.request.tokens)), places_(l.N, -1), nodes_(l, s, req_id),
	  polls_(l, s, req_id), assignments_(l, s), common_(start.common)
{
	req = std::move(start.request);
	if (start.attempt)
		attempt_ = start.attempt;
	tok_top_ = attempt_start(attempt_);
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
		encode(m.h, token_header(M - 1 + (int32_t)i));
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
	PullMsg all, two;
	for (int t : tokens_.missing())
		all.items.push_back(question(ValueName{ V_TOKEN, 0, 0, M - 1 + t }));
	if (all.items.empty())
		return;
	tokens_.pulled(now_);
	two.items.assign(all.items.begin(), all.items.begin() + std::min<size_t>(2, all.items.size()));
	for (int n = 0; n < lay.N; n++) {
		const int q = nodes_.shard_of(n);
		if (q < 0 || !(lay.first_stage(q) || lay.last_stage(q)))
			continue;
		Msg m = msg(K_PULL);
		encode(m, lay.first_stage(q) ? all : two);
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
		PullMsg p;
		if (decode(m, p))
			for (const PullItem &w : p.items)
				if (const ValueName &n = w.name; n.kind == V_TOKEN && n.step >= M - 1)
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
		if (relay_header(m.h).to != id || !relay_unwrap(m, inner))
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
	RecordMsg r;
	if (!decode(m, r))
		return;
	NodeRecord &rec = r.record;
	const uint16_t why = r.why;
	if (why != REC_POLL && why != REC_REFUSE)
		return;
	// the requests over at the node (Drop, told on): its own is not while it polls, and of the others it says nothing
	std::erase_if(rec.requests, [](const RequestStatus &s) { return s.over; });
	// when the question it answers went: the poll it echoes, or the assignment it refuses (0: not known)
	uint64_t asked = 0;
	if (why == REC_REFUSE) {
		asked = assignments_.refused(src, r.refused);
	} else {
		nodes_.answered(src, r.echo);
		asked = polls_.sent_at(r.echo);
	}
	nodes_.record_in(src, std::move(rec), asked, now_);
}

// A token, from node src: collected, those it adds logged; with every token the client says so at once, and a later
// token that came before an earlier one has the earlier pulled
void Client::token_msg(const Msg &m, int src)
{
	const ValueHeader v = value_header(m.h);
	const ValueName &n = v.name;
	const int k = n.step - (M - 1);
	const int32_t tok = token_in(m.data);
	if (n.kind != V_TOKEN || k < 0 || k >= req.n_gen || tok == NO_TOKEN)
		return;
	// made in this attempt: the last stage did the step
	if (v.made_in_attempt && m.h.attempt == attempt_)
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
		trace_transition(io, id, "CollectToken", req_id, attempt_, "collected=%zu", i + 1);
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
	PullMsg p;
	if (!decode(m, p))
		return;
	const std::vector<int32_t> &out = tokens_.out();
	for (const PullItem &w : p.items) {
		const ValueName &n = w.name;
		const int k = n.step - (M - 1);
		if (n.kind == V_REQ) {
			Request r = req;
			r.tokens = out;
			Msg a = msg(K_REQUEST);
			a.data = pack_request(r);
			answer(from, std::move(a), true);
		} else if (n.kind == V_TOKEN && k >= 0 && k < (int)out.size()) {
			Msg a = msg(K_VALUE);
			encode(a.h, token_header(n.step));
			a.data = pack_token(out[k]);
			answer(from, std::move(a), false);
		}
	}
}

// once every poll period: what the view says, the two decisions, the next poll
void Client::period()
{
	if (io.tracing()) {	// DeclareFailed, HeardAgain: the nodes it takes to have failed (NodeView::gone), as each period
		failed_.resize((size_t)lay.N);
		for (int n = 0; n < lay.N; n++) {
			const bool gone = nodes_.gone(n, now_);
			if (gone != (bool)failed_[n]) {
				failed_[n] = gone;
				trace_transition(io, id, gone ? "DeclareFailed" : "HeardAgain", req_id, attempt_, "of=%d", n);
			}
		}
	}
	View v = nodes_.view(now_);
	// another client has started a new attempt: follow it; the records the nodes tell once the next poll has
	// told them of it will count
	const uint64_t top = greatest_attempt(v, req_id);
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
		ShardSummary pic(lay, req_id, attempt_, v);
		// each node's place in the order of succession, among those that can be spared as the view has them
		std::vector<char> spare(lay.N, 0);
		for (const Assignments::Move &mv : assignments_.possible_moves(pic, false))
			spare[mv.node] = 1;
		places_ = succession_places(req_id, spare);
		// the gone nodes a pending decision rests on (Assign's, Recompute's, below) are polled in every poll while it
		// is pending, not by the backoff, and stay asked for through the periods that decide nothing: whenever the rest
		// lets the decision go, it is on one poll
		polls_.probes_cleared();
		// The common checkpoint, by the checkpoints the holders that are there have written (not quiet: told, it has the
		// nodes drop the older ones), of a step whose token the client has: an attempt from it makes the later tokens,
		// and its own is the input of the next step (M - 2 + the tokens it has: the step of the latest)
		const int32_t completed = pic.common_checkpoint(M - 2 + (int32_t)tokens_.out().size(), true);
		if (completed > common_)
			trace_transition(io, id, "Advance", req_id, attempt_, "completed=%d", completed);
		common_ = std::max(common_, completed);
		assign(pic);
		recompute_if_due(pic);
	}
	poll();
	if (!done())
		want();
}

// Recompute. Every judgement is on the newest records of the nodes that are there, not on the latest poll's answers
// alone: answers are lost now and then, and the chance that every shard answers within the same period falls
// exponentially with their number. It rests on the gone nodes last known on a stuck shard, one of which may be back with
// the shard's state: they are polled in every poll while it is stuck, and it waits until each was in the latest poll
// (absent). It rests on the holders of the common checkpoint too: the start would be another if a quiet one were not
// there, and it waits for that one. And on the tokens: one that came within a poll period is newer than the records
// it would go by
void Client::recompute_if_due(const ShardSummary &pic)
{
	const View &v = pic.view();
	std::vector<int> shards;
	for (int q = 0; q < lay.S; q++)
		if (pic.stuck(q, M + req.n_gen - 2, simulation.blind))
			shards.push_back(q);
	bool on_poll = true;
	for (int n = 0; n < lay.N; n++)
		if (v.gone(n) && std::find(shards.begin(), shards.end(), nodes_.shard_of(n)) != shards.end()) {
			polls_.probe(n);
			on_poll = on_poll && polls_.absent(n, v);
		}
	const bool stored = pic.stored(common_, true);
	const uint64_t next = make_attempt(attempt_count(attempt_) + 1, stored ? common_ : -1);
	if (shards.empty() || !on_poll || stored != pic.stored(common_, false) || simulation.no_recompute || done() ||
	    (!simulation.blind && now_ - tokens_.last_came() < ms_ns(set.poll_ms)) ||
	    (simulation.on_recompute && !simulation.on_recompute(shards, next)))
		return;
	recompute(shards, next);
}

void Client::follow(uint64_t top)
{
	char buf[120];
	snprintf(buf, sizeof(buf), "client %d: request %u: follows attempt %llu", id, req_id, (unsigned long long)attempt_count(top));
	io.log(buf);
	attempt_ = top;
	tok_top_ = attempt_start(top);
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
		trace_transition(io, id, "SendAssignment", req_id, attempt_, "shard=%d to=%d from=%d", q, x, from);
		Msg m = msg(K_ASSIGN);
		encode(m, AssignMsg{ q, rec.version, from, moves[0].keep });
		ask_to(x, std::move(m));
	}
}

// the request's attempt goes up by one: `attempt`, which carries its start (The start)
void Client::recompute(const std::vector<int> &shards, uint64_t attempt)
{
	attempt_ = attempt;
	const int32_t start = attempt_start(attempt);
	tok_top_ = start;
	counts_.recomputations.push_back(Recomputation{ now_, shards, attempt_ });
	std::string list;
	for (size_t i = 0; i < shards.size() && i < 8; i++)
		list += " " + std::to_string(shards[i]);
	char buf[220];
	snprintf(buf, sizeof(buf), "client %d: request %u is recomputed, attempt %llu from step %d: no node can go on on shard%s%s",
		 id, req_id, (unsigned long long)attempt_count(attempt_), start, list.c_str(), shards.size() > 8 ? " ..." : "");
	io.log(buf);
	trace_transition(io, id, "Recompute", req_id, attempt_, "start=%d", start);	// attempt=: the new one
}

// Polling: the next poll, with the common checkpoint, the least of the shards' fronts and the last stage's step in this
// attempt it knows (the window: Keep); to a node whose record in the view has no state of the request in this attempt,
// the holders of its shard's checkpoint at the attempt's start (Tell the holders). Once it has every token, it says so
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
	int32_t least = -1, last = -1;
	if (!say_done) {
		v = nodes_.view(now_);
		least = least_front(v, lay, req_id, attempt_);
		last = last_step(v, lay, req_id, attempt_, tok_top_);
	}
	const int32_t s = attempt_start(attempt_);
	for (int n = 0; n < lay.N; n++) {
		if (!due[n])
			continue;
		Msg m = msg(K_POLL);
		PollMsg poll{ polls_.poll_no(), common_, least, last, say_done, PollData{} };
		PollData &p = poll.data;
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
		if (s >= 0 && f && f->rec.shard >= 0 && f->rec.shard < lay.S) {
			const RequestStatus *sd = said(f->rec, req_id);
			if (!sd || sd->attempt != attempt_ || sd->done == NO_STATE)
				p.holders = polls_.holders_for(f->rec.shard, s, n, v, latest);
		}
		encode(m, poll);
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
