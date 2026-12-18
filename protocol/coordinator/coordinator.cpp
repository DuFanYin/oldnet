#include "protocol/coordinator/coordinator.h"

#include <algorithm>
#include <format>
#include <iterator>
#include <string>

#include "protocol/request_steps.h"
#include "protocol/succession.h"
#include "protocol/trace.h"


namespace protocol {

// ---- Coordinator

// From what its node has of the request (CoordinatorStart): the request and its tokens, the attempt, and the completed checkpoint
// the polls told it, which it tells from the start
Coordinator::Coordinator(const Layout &l, const Settings &s, NodeNetwork &io, int id, CoordinatorStart &&start)
	: layout(l), set(s), id(id), node(l.device_of(id)), request_id(start.request_id),
	  M(RequestSteps((int)start.request.prompt.size(), start.request.chunk_len).M()), io(io),
	  tokens_(start.request.n_gen, std::move(start.request.tokens)), places_(l.N, -1), nodes_(l, s, request_id),
	  polls_(l, s, request_id), assignments_(l, s), completed_checkpoint_(start.completed_checkpoint)
{
	request_ = std::move(start.request);
	if (start.attempt)
		attempt_ = start.attempt;
	last_token_step_ = attempt_start(attempt_);
}

Msg Coordinator::msg(MsgKind k) const
{
	Msg m = make_msg(k, request_id, 0, 0, 0);
	m.h.attempt = attempt_;
	m.h.src = id;
	m.h.from = -1;
	return m;
}

// a question to node n: directly, and through a few nodes heard lately when Contact::relay_due says so (the
// relay feature, relay.cpp; as for the nodes)
void Coordinator::ask_to(int n, Msg &&m)
{
	if (nodes_.relay_due(n, now_))
		through_others(n, m, false);
	send(n, std::move(m), false);
}

// m to node n through a few nodes heard lately, chosen as a node chooses them (relays_to): those known to hear n
// first, the nodes that said they heard from it within failure_timeout_ms among them (ask_neighbours)
void Coordinator::through_others(int n, const Msg &m, bool reliable)
{
	for (int r : relays_to(
		     layout, set, id, n, now_, set.relays, [this](int x) -> const Contact & { return nodes_.contact(x); },
		     [this](int x) { return nodes_.shard_of(x); }, [&](int x) { return nodes_.said_heard(x, n, now_); }))
		send(r, relay_wrap(msg(MsgKind::relay), n, m), reliable);
}

// An answer to a node's question, as a node's goes (answer_route, relay.h)
void Coordinator::answer(const ReturnPath &asker, Msg &&m, bool reliable)
{
	const AnswerRoute w = answer_route(asker, set, [this](int n) { return nodes_.relay_due(n, now_); });
	if (w.others)
		through_others(asker.src, m, reliable);
	send(w.to, w.wrapped ? relay_wrap(msg(MsgKind::relay), asker.src, m) : std::move(m), reliable);
}

// any message to node n, directly (until n says it heard this coordinator, ask_to counts from the first). It
// says whether this coordinator hears n, as a node's does (Transport::to): n asks this coordinator through others too
// when it does not.
void Coordinator::send(int n, Msg &&m, bool reliable)
{
	nodes_.sent_to(n, now_);
	set_heard(m.h, nodes_.hears(n, now_));
	if (reliable)
		io.send(n, std::move(m));
	else
		io.datagram(n, std::move(m));
}

void Coordinator::start(uint64_t t)
{
	if (!fits()) {
		io.log(std::format("coordinator {}: request {} does not fit in the nodes' {} positions: not started", id, request_id,
				   set.n_ctx));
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
void Coordinator::hand_on(size_t from, size_t to)
{
	if (!layout.is_requester(request_.requester))
		return;
	for (size_t i = from; i < std::min(to, tokens_.out().size()); i++) {
		Msg m = msg(MsgKind::value);
		encode(m.h, token_header(M - 1 + (int32_t)i));
		m.data = pack_token(tokens_.out()[i]);
		io.datagram(request_.requester, std::move(m));
	}
}

void Coordinator::tick(uint64_t t)
{
	now_ = t;
	if (on_ && polls_.period_due(now_))
		period();
}

// the tokens it lacks, by name: from the nodes of stage 0, and the next two from the last stage's
void Coordinator::want()
{
	PullMsg all, two;
	for (int t : tokens_.missing())
		all.items.push_back(question(ValueName{ v_token, 0, 0, M - 1 + t }));
	if (all.items.empty())
		return;
	tokens_.pulled(now_);
	two.items.assign(all.items.begin(), all.items.begin() + std::min<size_t>(2, all.items.size()));
	for (int n = 0; n < layout.N; n++) {
		const int q = nodes_.shard_of(n);
		if (q < 0 || !(layout.first_stage(q) || layout.last_stage(q)))
			continue;
		Msg m = msg(MsgKind::pull);
		encode(m, layout.first_stage(q) ? all : two);
		ask_to(n, std::move(m));
	}
}

void Coordinator::message(uint64_t t, Msg &&m)
{
	now_ = t;
	handle(std::move(m), -1);
}

// a message that came straight (via -1), or passed on to this coordinator by node via
void Coordinator::handle(Msg &&m, int via)
{
	const int src = m.h.src;
	if (on_ && src == request_.requester && m.h.type == MsgKind::pull && m.h.request_id == request_id) {	// the requester lacks tokens
		PullMsg p;
		if (decode(m, p))
			for (const PullItem &w : p.items)
				if (const ValueName &n = w.name; n.kind == v_token && n.step >= M - 1)
					hand_on(n.step - (M - 1), n.step - (M - 1) + 1);
		return;
	}
	if (!on_ || !layout.is_node(src))
		return;
	const ReturnPath from{ src, via };
	const bool heard_you = take_heard(m.h);
	nodes_.heard_from(src, now_, from, heard_you);
	if (m.h.type == MsgKind::relay) {	// an answer passed on
		Msg inner;
		if (relay_header(m.h).to != id || !relay_unwrap(m, inner))
			return;
		handle(std::move(inner), src);
		return;
	}
	if (m.h.request_id != request_id)	// what goes to a coordinator names its request (a record too)
		return;
	switch ((MsgKind)m.h.type) {
	case MsgKind::record:
		record_msg(m, src);
		return;
	case MsgKind::value:
		token_msg(m, src);
		return;
	case MsgKind::pull:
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
void Coordinator::record_msg(const Msg &m, int src)
{
	RecordMsg r;
	if (!decode(m, r))
		return;
	NodeRecord &rec = r.record;
	const uint16_t why = r.why;
	if (why != rec_poll && why != rec_refuse)
		return;
	// the requests over at the node (Drop, told on): its own is not while it polls, and of the others it says nothing
	std::erase_if(rec.requests, [](const RequestStatus &s) { return s.over; });
	// when the question it answers went: the poll it echoes, or the assignment it refuses (0: not known)
	uint64_t asked = 0;
	if (why == rec_refuse) {
		asked = assignments_.refused(src, r.refused);
	} else {
		nodes_.answered(src, r.echo);
		asked = polls_.sent_at(r.echo);
	}
	nodes_.record_in(src, std::move(rec), asked, now_);
}

// A token, from node src: collected, those it adds logged; with every token the coordinator says so at once, and a later
// token that came before an earlier one has the earlier pulled
void Coordinator::token_msg(const Msg &m, int src)
{
	const ValueHeader v = value_header(m.h);
	const ValueName &n = v.name;
	const int k = n.step - (M - 1);
	const int32_t tok = token_in(m.data);
	if (n.kind != v_token || k < 0 || k >= request_.n_gen || tok == no_token)
		return;
	// made in this attempt: the last stage did the step
	if (v.made_in_attempt && m.h.attempt == attempt_)
		last_token_step_ = std::max(last_token_step_, n.step);
	const CollectedTokens::Came c = tokens_.came(k, tok, now_);
	if (!c.fresh) {
		if (c.had != tok) {
			io.log(std::format("coordinator {}: WRONG: request {} token {}: {} from node {}, had {}", id, request_id, k, tok, src,
					   c.had));
		}
		return;
	}
	for (size_t i = c.from; i < tokens_.out().size(); i++) {
		io.log(std::format("coordinator {}: request {} token {} (from node {})", id, request_id, i, src));
		trace_transition(io, id, "CollectToken", request_id, attempt_, "collected={}", i + 1);
	}
	hand_on(c.from, tokens_.out().size());
	// with every token it says so at once (poll_done), not at the next period (unless held: the simulation's)
	if (done() && !done_poll_ && !(simulation && simulation->hold_done))
		poll();
	// a later token came before an earlier one: that one's push was lost
	if (!done() && now_ - tokens_.pulled_at() > ms_ns(set.trip_ms) && tokens_.lacks_earlier())
		want();
}

// A node of stage 0 pulls: the request, a token the coordinator has
void Coordinator::pull_msg(const Msg &m, const ReturnPath &from)
{
	PullMsg p;
	if (!decode(m, p))
		return;
	const std::vector<int32_t> &out = tokens_.out();
	for (const PullItem &w : p.items) {
		const ValueName &n = w.name;
		const int k = n.step - (M - 1);
		if (n.kind == v_request) {
			Request r = request_;
			r.tokens = out;
			Msg a = msg(MsgKind::request);
			a.data = pack_request(r);
			answer(from, std::move(a), true);
		} else if (n.kind == v_token && k >= 0 && k < (int)out.size()) {
			Msg a = msg(MsgKind::value);
			encode(a.h, token_header(n.step));
			a.data = pack_token(out[k]);
			answer(from, std::move(a), false);
		}
	}
}

// once every poll period: what the view says, the two decisions, the next poll
void Coordinator::period()
{
	if (io.tracing()) {	// DeclareFailed, HeardAgain: the nodes it takes to have failed (NodeView::failed), as each period
		failed_.resize((size_t)layout.N);
		for (int n = 0; n < layout.N; n++) {
			const bool failed = nodes_.failed(n, now_);
			if (failed != (bool)failed_[n]) {
				failed_[n] = failed;
				trace_transition(io, id, failed ? "DeclareFailed" : "HeardAgain", request_id, attempt_, "of={}", n);
			}
		}
	}
	View v = nodes_.view(now_);
	// another coordinator has started a new attempt: follow it; the records the nodes tell once the next poll has
	// told them of it will count
	const uint64_t top = greatest_attempt(v, request_id);
	if (top > attempt_) {
		follow(top);
		v.clear();
	}
	// Polling: it decides only in a period in which some node answered its latest poll. One that hears no node is the
	// one cut off: the records it has stand for failure_timeout_ms after each node's last answer, and it would take the
	// shards' nodes to have failed one shard after another while still counting the others there
	bool answered = false;
	for (int n = 0; n < layout.N && !answered; n++)
		answered = nodes_.of(n).poll == polls_.poll_no();
	if (answered && !v.empty()) {
		assignments_.refresh(v);
		ShardSummary pic(layout, request_id, attempt_, v);
		// each node's place in the order of succession, among those that can be spared as the view has them
		std::vector<char> spare(layout.N, 0);
		for (const Assignments::Move &mv : assignments_.possible_moves(pic))
			spare[mv.node] = 1;
		places_ = succession_places(request_id, spare);
		// the failed nodes a pending decision rests on (Assign's, Recompute's, below) are polled in every poll while it
		// is pending, not by the backoff, and stay asked for through the periods that decide nothing: whenever the rest
		// lets the decision go, it is on one poll
		polls_.probes_cleared();
		// The completed checkpoint, by the checkpoints the locations that are alive have written (not suspect: told, it has the
		// nodes drop the older ones), of a step whose token the coordinator has: an attempt from it makes the later tokens,
		// and its own is the input of the next step (M - 2 + the tokens it has: the step of the latest)
		const int32_t completed = pic.completed_checkpoint(M - 2 + (int32_t)tokens_.out().size(), true);
		if (completed > completed_checkpoint_)
			trace_transition(io, id, "Advance", request_id, attempt_, "completed={}", completed);
		completed_checkpoint_ = std::max(completed_checkpoint_, completed);
		assign(pic);
		recompute_if_due(pic);
	}
	poll();
	if (!done())
		want();
}

// Recompute. Every judgement is on the newest records of the nodes that are alive, not on the latest poll's answers
// alone: answers are lost now and then, and the chance that every shard answers within the same period falls
// exponentially with their number. It rests on the failed nodes last known on a stalled shard, one of which may be back with
// the shard's KV cache: they are polled in every poll while it is stalled, and it waits until each was in the latest poll
// (absent). It rests on the locations of the completed checkpoint too: the start would be another if a suspect one were not
// there, and it waits for that one. And on the tokens: one that came within a poll period is newer than the records
// it would go by
void Coordinator::recompute_if_due(const ShardSummary &pic)
{
	const View &v = pic.view();
	std::vector<int> shards;
	for (int q = 0; q < layout.S; q++)
		if (pic.stalled(q, M + request_.n_gen - 2))
			shards.push_back(q);
	bool on_poll = true;
	for (int n = 0; n < layout.N; n++)
		if (v.failed(n) && std::find(shards.begin(), shards.end(), nodes_.shard_of(n)) != shards.end()) {
			polls_.probe(n);
			on_poll = on_poll && polls_.absent(n, v);
		}
	const bool stored = pic.stored(completed_checkpoint_, true);
	const uint64_t next = make_attempt(attempt_count(attempt_) + 1, stored ? completed_checkpoint_ : -1);
	if (shards.empty() || !on_poll || stored != pic.stored(completed_checkpoint_, false) || done() ||
	    now_ - tokens_.last_came() < ms_ns(set.poll_ms) || (simulation && simulation->recomputations == 0))
		return;
	if (simulation && simulation->recomputations > 0)
		simulation->recomputations--;
	recompute(shards, next);
}

void Coordinator::follow(uint64_t top)
{
	io.log(std::format("coordinator {}: request {}: follows attempt {}", id, request_id, attempt_count(top)));
	attempt_ = top;
	last_token_step_ = attempt_start(top);
}

// Assign: a node to each shard without one
void Coordinator::assign(ShardSummary &pic)
{
	const View &v = pic.view();
	for (int q = 0; q < layout.S; q++) {
		bool all_failed;
		const bool none = assignments_.without_node(q, pic, polls_, all_failed);
		if (all_failed)	// a decision rests on whether they are alive: polled in every poll
			for (int n = 0; n < layout.N; n++)
				if (nodes_.shard_of(n) == q)
					polls_.probe(n);
		if (!none)
			continue;
		std::vector<Assignments::Move> moves = assignments_.movable(q, pic);
		if (moves.empty())
			continue;
		const int x = moves[0].node;
		const NodeRecord &rec = v.at(x).record;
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
		std::string line = std::format("coordinator {}: request {}: shard {} has no node: assigns node {} (on shard {}, heard {:.1f} s "
					       "ago, by its neighbours {:.1f})", id, request_id, q, x, rec.shard,
					       cx.heard ? (now_ - cx.heard) / 1e9 : -1.0,
					       nodes_.heard_by_neighbours(x) ? (now_ - nodes_.heard_by_neighbours(x)) / 1e9 : -1.0);
		if (from >= 0)
			std::format_to(std::back_inserter(line), ", fetched from node {}", from);
		for (int n = 0; n < layout.N; n++)		// the shard's nodes it last knew: last heard, directly, by its neighbours
			if (nodes_.shard_of(n) == q) {
				const Contact &l = nodes_.contact(n);
				std::format_to(std::back_inserter(line), "; node {} heard {:.1f} s ago, directly {:.1f}, by its neighbours {:.1f}", n,
					       l.heard ? (now_ - l.heard) / 1e9 : -1.0, l.direct ? (now_ - l.direct) / 1e9 : -1.0,
					       nodes_.heard_by_neighbours(n) ? (now_ - nodes_.heard_by_neighbours(n)) / 1e9 : -1.0);
			}
		io.log(line);
		trace_transition(io, id, "SendAssignment", request_id, attempt_, "shard={} to={} from={}", q, x, from);
		Msg m = msg(MsgKind::assign);
		encode(m, AssignMsg{ q, rec.version, from, moves[0].farthest });
		ask_to(x, std::move(m));
	}
}

// the request's attempt goes up by one: `attempt`, which carries its start (The start)
void Coordinator::recompute(const std::vector<int> &shards, uint64_t attempt)
{
	counts_.recomputations.push_back(Counts::Recomputation{ attempt_, attempt, shards });
	attempt_ = attempt;
	const int32_t start = attempt_start(attempt);
	last_token_step_ = start;
	std::string line = std::format("coordinator {}: request {} is recomputed, attempt {} from step {}: no node can progress on shard",
				       id, request_id, attempt_count(attempt_), start);
	for (size_t i = 0; i < shards.size() && i < 8; i++)
		std::format_to(std::back_inserter(line), " {}", shards[i]);
	io.log(line + (shards.size() > 8 ? " ..." : ""));
	trace_transition(io, id, "Recompute", request_id, attempt_, "start={}", start);	// attempt=: the new one
}

// Polling: the next poll, with the completed checkpoint, the lowest progress and the last stage's step in this
// attempt it knows (retention: Retain); to a node whose record in the view has no KV cache of the request in this attempt,
// the locations of its shard's checkpoint at the attempt's start (Locations). Once it has every token, it says so
// (poll_done): the nodes keep nothing of the request but its tokens (the evidence that the KV cache is no longer needed
// comes from the one who needed it, as for the checkpoints: Drop). ask_neighbours: each node is asked of the nodes the
// coordinator has not heard of for two poll periods that are its neighbours (on shards next to its own, as the coordinator
// last knew them), those not failed first, then those heard of last the longest ago (to_ask_of); at most about_most in a
// poll
void Coordinator::poll()
{
	const uint32_t latest = polls_.poll_no();
	polls_.next(now_);
	const bool say_done = done() && !(simulation && simulation->hold_done);
	if (say_done && !done_poll_)
		done_poll_ = polls_.poll_no();
	const std::vector<char> due = polls_.due(nodes_, now_);
	const std::vector<int> asked = set.ask_neighbours && !say_done ? to_ask_of(due) : std::vector<int>{};
	View v(nodes_, now_);
	int32_t least = -1, last = -1;
	if (!say_done) {
		v = nodes_.view(now_);
		least = lowest_progress(v, layout, request_id, attempt_);
		last = last_step(v, layout, request_id, attempt_, last_token_step_);
	}
	const int32_t s = attempt_start(attempt_);
	for (int n = 0; n < layout.N; n++) {
		if (!due[n])
			continue;
		Msg m = msg(MsgKind::poll);
		PollMsg poll{ polls_.poll_no(), completed_checkpoint_, least, last, say_done, PollData{} };
		PollData &p = poll.data;
		p.place = places_[n];
		const ViewEntry *f = v.of(n);
		if (!say_done) {	// the tokens from the first its record says it lacks, as many as a poll carries
			const RequestStatus *sd = f ? said(f->record, request_id) : nullptr;
			p.tokens_from = std::min<int32_t>(sd ? std::max(sd->tokens, 0) : 0, (int32_t)tokens_.out().size());
			for (size_t i = p.tokens_from; i < tokens_.out().size() && p.tokens.size() < poll_tokens_most; i++)
				p.tokens.push_back(tokens_.out()[i]);
		}
		for (int x : asked)
			if (x != n && p.about.size() < about_most && layout.neighbours(nodes_.shard_of(n), nodes_.shard_of(x)))
				p.about.push_back(x);
		if (s >= 0 && f && f->record.shard >= 0 && f->record.shard < layout.S) {
			const RequestStatus *sd = said(f->record, request_id);
			if (!sd || sd->attempt != attempt_ || sd->done == no_step)
				p.locations = polls_.checkpoint_locations(f->record.shard, s, n, v, latest);
		}
		encode(m, poll);
		ask_to(n, std::move(m));
	}
}

// The nodes polled now (due) the coordinator has not heard of for two poll periods, to ask their neighbours of: those not
// failed first, then those heard of last the longest ago, directly or through their neighbours
std::vector<int> Coordinator::to_ask_of(const std::vector<char> &due) const
{
	const uint64_t P2 = 2 * ms_ns(set.poll_ms);
	auto last = [&](int n) { return std::max(nodes_.contact(n).heard, nodes_.heard_by_neighbours(n)); };
	std::vector<int> asked;
	for (int n = 0; n < layout.N; n++)
		if (due[n] && now_ - std::max(nodes_.contact(n).heard, nodes_.since()) > P2)
			asked.push_back(n);
	std::stable_sort(asked.begin(), asked.end(), [&](int a, int b) {
		return std::make_pair(nodes_.failed(a, now_), last(a)) < std::make_pair(nodes_.failed(b, now_), last(b));
	});
	return asked;
}

bool Coordinator::told_done() const
{
	if (!done_poll_)
		return false;
	for (int n = 0; n < layout.N; n++)
		if (!nodes_.failed(n, now_) && nodes_.of(n).poll < done_poll_)
			return false;
	return true;
}

}	// namespace protocol
