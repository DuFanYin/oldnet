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
Coordinator::Coordinator(const Layout &l, const Settings &s, NodeNetwork &io, Uplink &up, int id, CoordinatorStart &&start)
	: layout(l), set(s), id(id), node(l.device_of(id)), request_id(start.request_id),
	  M(RequestSteps((int)start.request.prompt.size(), start.request.chunk_len).M()), io(io), up(up),
	  tokens_(start.request.n_gen, std::move(start.request.tokens)), places(l.N, -1), nodes_(l, s, request_id),
	  polls_(l, s, request_id), assignments(l, s), completed_checkpoint_(start.completed_checkpoint)
{
	request = std::move(start.request);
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
	if (nodes_.relay_due(n, now))
		through_others(n, m);
	send(n, std::move(m));
}

// m to node n through a few nodes heard lately, chosen as a node chooses them (relays_to): those known to hear n
// first, the nodes that said they heard from it within failure_timeout_ms among them (ask_neighbours)
void Coordinator::through_others(int n, const Msg &m)
{
	for (int r : relays_to(
		     layout, set, id, n, now, set.relays, [this](int x) -> const Contact & { return nodes_.contact(x); },
		     [this](int x) { return nodes_.shard_of(x); }, [&](int x) { return nodes_.said_heard(x, n, now); }))
		send(r, relay_wrap(msg(MsgKind::relay), n, m));
}

// An answer to a node's question, as a node's goes (answer_route, relay.h)
void Coordinator::answer(const ReturnPath &asker, Msg &&m)
{
	const AnswerRoute w = answer_route(asker, set, [this](int n) { return nodes_.relay_due(n, now); });
	if (w.others)
		through_others(asker.src, m);
	send(w.to, w.wrapped ? relay_wrap(msg(MsgKind::relay), asker.src, m) : std::move(m));
}

// any message to node n, directly (until n says it heard this coordinator, ask_to counts from the first). It
// says whether this coordinator hears n, as a node's does (Transport::to): n asks this coordinator through others too
// when it does not.
void Coordinator::send(int n, Msg &&m)
{
	nodes_.sent_to(n, now);
	set_heard(m.h, nodes_.hears(n, now));
	up.put(io, n, std::move(m));
}

void Coordinator::woken(uint64_t t)
{
	const Event e(*this, t);
}

void Coordinator::pace()
{
	if (const uint64_t w = up.pace(now))
		io.wake_at(w);
}

void Coordinator::start(uint64_t t)
{
	const Event e(*this, t);
	if (!fits(request, set.n_ctx)) {
		io.log(std::format("coordinator {}: request {} does not fit in the nodes' {} positions: not started", id, request_id,
				   set.n_ctx));
		return;
	}
	nodes_.start(t);
	tokens_.start(t);
	on = true;
	polls_.start(now);	// the first poll at once
}

// The tokens it has in order, from out()[from] to out()[to - 1], handed on to the requester: as they come, and those it
// pulls (lost on the way)
void Coordinator::hand_on(size_t from, size_t to)
{
	if (!layout.is_requester(request.requester))
		return;
	for (size_t i = from; i < std::min(to, tokens_.out().size()); i++) {
		Msg m = msg(MsgKind::value);
		encode(m.h, token_header(M - 1 + (int32_t)i));
		m.data = pack_token(tokens_.out()[i]);
		up.put(io, request.requester, std::move(m));
	}
}

void Coordinator::tick(uint64_t t)
{
	const Event e(*this, t);
	if (on && polls_.period_due(now))
		period();
}

// the tokens it lacks, by name: from the nodes of stage 0, and the next two from the last stage's
void Coordinator::pull_tokens()
{
	PullMsg all, two;
	for (int t : tokens_.missing())	// the first it lacks, as many as one datagram holds: the rest at its next pulls
		if (all.items.size() < pull_questions_most(up.datagram_max()))
			all.items.push_back(question(ValueName{ v_token, 0, 0, M - 1 + t }));
	if (all.items.empty())
		return;
	tokens_.pulled(now);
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
	const Event e(*this, t);
	handle(std::move(m), -1);
}

// a message that came straight (via -1), or passed on to this coordinator by node via
void Coordinator::handle(Msg &&m, int via)
{
	const int src = m.h.src;
	if (on && src == request.requester && m.h.type == MsgKind::pull && m.h.request_id == request_id) {
		requester_pull_msg(m);
		return;
	}
	if (!on || !layout.is_node(src))
		return;
	const ReturnPath from{ src, via };
	const bool heard_you = take_heard(m.h);
	nodes_.heard_from(src, now, from, heard_you);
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
		asked = assignments.refused(src, r.refused);
	} else {
		nodes_.answered(src, r.echo);
		asked = polls_.sent_at(r.echo);
	}
	nodes_.record_in(src, std::move(rec), asked, now);
}

// A token, from node src: collected, those it adds logged; with every token the coordinator says so at once, and a later
// token that came before an earlier one has the earlier pulled
void Coordinator::token_msg(const Msg &m, int src)
{
	const ValueHeader v = value_header(m.h);
	const ValueName &n = v.name;
	const std::optional<CarriedToken> t = token_carried(n, m.data, M, request.n_gen);
	if (!t)
		return;
	// made in this attempt: the last stage did the step
	if (v.made_in_attempt && m.h.attempt == attempt_)
		last_token_step_ = std::max(last_token_step_, n.step);
	const CollectedTokens::Came c = collect_token(t->k, t->token, src);
	if (!c.fresh)
		return;
	hand_on(c.from, tokens_.out().size());
	// with every token it says so at once (poll_done), not at the next period (unless held: the simulation's)
	if (done() && !done_poll && !(simulation && simulation->hold_done))
		poll();
	// a later token came before an earlier one: that one's push was lost
	if (!done() && now - tokens_.pulled_at() > ms_ns(set.trip_ms) && tokens_.lacks_earlier())
		pull_tokens();
}

// CollectToken: token k, tok, from node src, collected (those it adds in order logged); one it had: WRONG if another
CollectedTokens::Came Coordinator::collect_token(int k, int32_t tok, int src)
{
	const CollectedTokens::Came c = tokens_.came(k, tok, now);
	if (!c.fresh) {
		if (c.had != tok) {
			io.log(std::format("coordinator {}: WRONG: request {} token {}: {} from node {}, had {}", id, request_id, k, tok, src,
					   c.had));
		}
		return c;
	}
	for (size_t i = c.from; i < tokens_.out().size(); i++) {
		io.log(std::format("coordinator {}: request {} token {} (from node {})", id, request_id, i, src));
		trace_transition(io, id, "CollectToken", request_id, attempt_, "collected={}", i + 1);
	}
	return c;
}

// The requester lacks tokens (its pull of them by name): those this coordinator has, handed on again
void Coordinator::requester_pull_msg(const Msg &m)
{
	PullMsg p;
	if (!decode(m, p))
		return;
	for (const PullItem &w : p.items)
		if (const ValueName &n = w.name; n.kind == v_token && n.step >= M - 1)
			hand_on(n.step - (M - 1), n.step - (M - 1) + 1);
}

// A node pulls: the request itself (with the tokens it has: any node may become its coordinator), a token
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
			Request r = request;
			r.tokens = out;
			Msg a = msg(MsgKind::request);	// in pieces, each the way the pull came
			for (Msg &p : PieceRun::of(a.h, bytes_of(pack_request(r)), up.piece_max()).msgs())
				answer(from, std::move(p));
		} else if (n.kind == v_token && k >= 0 && k < (int)out.size()) {
			Msg a = msg(MsgKind::value);
			encode(a.h, token_header(n.step));
			a.data = pack_token(out[k]);
			answer(from, std::move(a));
		}
	}
}

// once every poll period: what the view says, the two decisions, the next poll
void Coordinator::period()
{
	if (io.tracing()) {	// DeclareFailed, HeardAgain: the nodes it takes to have failed (NodeView::failed), as each period
		failed_.resize((size_t)layout.N);
		for (int n = 0; n < layout.N; n++) {
			const bool failed = nodes_.failed(n, now);
			if (failed != (bool)failed_[n]) {
				failed_[n] = failed;
				trace_transition(io, id, failed ? "DeclareFailed" : "HeardAgain", request_id, attempt_, "of={}", n);
			}
		}
	}
	View v = nodes_.view(now);
	// another coordinator has started a new attempt: follow it; the records the nodes tell once the next poll has
	// told them of it will count
	const uint64_t greatest = greatest_attempt(v, request_id);
	if (greatest > attempt_) {
		follow(greatest);
		v.clear();
	}
	// Polling: it decides only in a period in which some node answered its latest poll. One that hears no node is the
	// one cut off: the records it has stand for failure_timeout_ms after each node's last answer, and it would take the
	// shards' nodes to have failed one shard after another while still counting the others there
	bool answered = false;
	for (int n = 0; n < layout.N && !answered; n++)
		answered = nodes_.of(n).poll == polls_.poll_number();
	if (answered && !v.empty()) {
		assignments.refresh(v);
		ShardSummary summary(layout, request_id, attempt_, v);
		// each node's place in the order of succession, among those that can be spared as the view has them
		std::vector<char> spare(layout.N, 0);
		for (const Assignments::Move &mv : assignments.possible_moves(summary))
			spare[mv.node] = 1;
		places = succession_places(request_id, spare);
		// the failed nodes a pending decision rests on (Assign's, Recompute's, below) are polled in every poll while it
		// is pending, not by the backoff, and stay asked for through the periods that decide nothing: whenever the rest
		// lets the decision go, it is on one poll
		polls_.probes_cleared();
		advance(summary);
		assign(summary);
		recompute_if_due(summary);
	}
	poll();
	if (!done())
		pull_tokens();
}

// Advance: the completed checkpoint, by the checkpoints the locations that are alive have written (not suspect: told, it
// has the nodes drop the older ones), of a step whose token the coordinator has: an attempt from it makes the later
// tokens, and its own is the input of the next step (M - 2 + the tokens it has: the step of the latest). It only rises
void Coordinator::advance(const ShardSummary &summary)
{
	const int32_t completed = summary.completed_checkpoint(M - 2 + (int32_t)tokens_.out().size(), true);
	if (completed > completed_checkpoint_)
		trace_transition(io, id, "Advance", request_id, attempt_, "completed={}", completed);
	completed_checkpoint_ = std::max(completed_checkpoint_, completed);
}

// Recompute. Every judgement is on the newest records of the nodes that are alive, not on the latest poll's answers
// alone: answers are lost now and then, and the chance that every shard answers within the same period falls
// exponentially with their number. It rests on the failed nodes last known on a stalled shard, one of which may be back with
// the shard's KV cache: they are polled in every poll while it is stalled, and it waits until each was in the latest poll
// (absent). It rests on the locations of the completed checkpoint too: the start would be another if a suspect one were not
// there, and it waits for that one. And on the tokens: one that came within a poll period is newer than the records
// it would go by
void Coordinator::recompute_if_due(const ShardSummary &summary)
{
	const std::vector<int> shards = stalled_shards(summary);
	const bool probed = probe_first(shards, summary.view());	// always: it has the failed nodes it rests on probed
	if (shards.empty() || !probed || !start_steady(summary) || done() || !tokens_quiet() || (simulation && simulation->recomputations == 0))
		return;
	if (simulation && simulation->recomputations > 0)
		simulation->recomputations--;
	recompute(summary, shards);
}

// the shards none of whose nodes can progress, as the view has them: stalled
std::vector<int> Coordinator::stalled_shards(const ShardSummary &summary) const
{
	std::vector<int> shards;
	for (int q = 0; q < layout.S; q++)
		if (summary.stalled(q, M + request.n_gen - 2))
			shards.push_back(q);
	return shards;
}

// The failed nodes last known on a stalled shard, one of which may be back with the shard's KV cache, polled in every
// poll while it is stalled (each is put down to be probed now: PollSchedule::probe): true once each was in the latest
// poll (absent)
bool Coordinator::probe_first(const std::vector<int> &shards, const View &v)
{
	bool on_poll = true;
	for (int n = 0; n < layout.N; n++)
		if (v.failed(n) && std::find(shards.begin(), shards.end(), nodes_.shard_of(n)) != shards.end()) {
			polls_.probe(n);
			on_poll = on_poll && polls_.absent(n, v);
		}
	return on_poll;
}

// The locations of the completed checkpoint are steady: the start would be no other with the suspect ones counted
bool Coordinator::start_steady(const ShardSummary &summary) const
{
	return summary.stored(completed_checkpoint_, true) == summary.stored(completed_checkpoint_, false);
}

// No token came within a poll period: one that did is newer than the records it would go by
bool Coordinator::tokens_quiet() const
{
	return now - tokens_.last_came() >= ms_ns(set.poll_ms);
}

void Coordinator::follow(uint64_t attempt)
{
	io.log(std::format("coordinator {}: request {}: follows attempt {}", id, request_id, attempt_count(attempt)));
	attempt_ = attempt;
	last_token_step_ = attempt_start(attempt);
}

// Assign: a node to each shard without one
void Coordinator::assign(ShardSummary &summary)
{
	const View &v = summary.view();
	for (int q = 0; q < layout.S; q++) {
		bool all_failed;
		const bool none = assignments.without_node(q, summary, polls_, all_failed);
		if (all_failed)	// a decision rests on whether they are alive: polled in every poll
			for (int n = 0; n < layout.N; n++)
				if (nodes_.shard_of(n) == q)
					polls_.probe(n);
		if (!none)
			continue;
		std::vector<Assignments::Move> moves = assignments.movable(q, summary);
		if (moves.empty())
			continue;
		const int x = moves[0].node;
		const NodeRecord &rec = v.at(x).record;
		if (!Assignments::stores(rec, q) && !assignments.held_elsewhere(x, q, v))
			continue;
		summary.without(x);
		assignments.assigned(x, q, rec.version, now, polls_.poll_number());
		counts_.assigns++;
		const Contact &cx = nodes_.contact(x);
		std::string line = std::format("coordinator {}: request {}: shard {} has no node: assigns node {} (on shard {}, heard {:.1f} s "
					       "ago, by its neighbours {:.1f})", id, request_id, q, x, rec.shard,
					       cx.heard ? (now - cx.heard) / 1e9 : -1.0,
					       nodes_.heard_by_neighbours(x) ? (now - nodes_.heard_by_neighbours(x)) / 1e9 : -1.0);
		for (int n = 0; n < layout.N; n++)		// the shard's nodes it last knew: last heard, directly, by its neighbours
			if (nodes_.shard_of(n) == q) {
				const Contact &l = nodes_.contact(n);
				std::format_to(std::back_inserter(line), "; node {} heard {:.1f} s ago, directly {:.1f}, by its neighbours {:.1f}", n,
					       l.heard ? (now - l.heard) / 1e9 : -1.0, l.direct ? (now - l.direct) / 1e9 : -1.0,
					       nodes_.heard_by_neighbours(n) ? (now - nodes_.heard_by_neighbours(n)) / 1e9 : -1.0);
			}
		io.log(line);
		trace_transition(io, id, "SendAssignment", request_id, attempt_, "shard={} to={}", q, x);
		Msg m = msg(MsgKind::assign);
		encode(m, AssignMsg{ q, rec.version, moves[0].farthest });
		ask_to(x, std::move(m));
	}
}

// the request's attempt goes up by one, and carries its start (NewStart, The start): the completed checkpoint if the
// view has it stored (the suspect locations counted), else the empty KV cache
void Coordinator::recompute(const ShardSummary &summary, const std::vector<int> &shards)
{
	const bool stored = summary.stored(completed_checkpoint_, true);
	const uint64_t attempt = make_attempt(attempt_count(attempt_) + 1, stored ? completed_checkpoint_ : -1);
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
	const uint32_t latest = polls_.poll_number();
	polls_.next(now);
	const bool say_done = done() && !(simulation && simulation->hold_done);
	if (say_done && !done_poll)
		done_poll = polls_.poll_number();
	const std::vector<char> due = polls_.due(nodes_, now);
	const std::vector<int> asked = set.ask_neighbours && !say_done ? to_ask_of(due) : std::vector<int>{};
	View v(nodes_, now);
	int32_t least = -1, last = -1;
	if (!say_done) {
		v = nodes_.view(now);
		least = lowest_progress(v, layout, request_id, attempt_);
		last = last_stage_progress(v, layout, request_id, attempt_, last_token_step_);
	}
	const int32_t s = attempt_start(attempt_);
	for (int n = 0; n < layout.N; n++) {
		if (!due[n])
			continue;
		Msg m = msg(MsgKind::poll);
		PollMsg poll{ polls_.poll_number(), completed_checkpoint_, least, last, say_done, PollData{} };
		PollData &p = poll.data;
		p.place = places[n];
		const ViewEntry *f = v.of(n);
		if (!say_done) {	// the tokens from the first its record says it lacks, as many as a poll carries
			const RequestStatus *sd = f ? status_in(f->record, request_id) : nullptr;
			p.tokens_from = std::min<int32_t>(sd ? std::max(sd->tokens, 0) : 0, (int32_t)tokens_.out().size());
			for (size_t i = p.tokens_from; i < tokens_.out().size() && p.tokens.size() < poll_tokens_most; i++)
				p.tokens.push_back(tokens_.out()[i]);
		}
		for (int x : asked)
			if (x != n && p.about.size() < about_most && layout.neighbours(nodes_.shard_of(n), nodes_.shard_of(x)))
				p.about.push_back(x);
		if (s >= 0 && f && f->record.shard >= 0 && f->record.shard < layout.S) {
			const RequestStatus *sd = status_in(f->record, request_id);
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
		if (due[n] && now - std::max(nodes_.contact(n).heard, nodes_.since()) > P2)
			asked.push_back(n);
	std::stable_sort(asked.begin(), asked.end(), [&](int a, int b) {
		return std::make_pair(nodes_.failed(a, now), last(a)) < std::make_pair(nodes_.failed(b, now), last(b));
	});
	return asked;
}

bool Coordinator::told_done() const
{
	if (!done_poll)
		return false;
	for (int n = 0; n < layout.N; n++)
		if (!nodes_.failed(n, now) && nodes_.of(n).poll < done_poll)
			return false;
	return true;
}

}	// namespace protocol
