#include "protocol/client.h"

#include <algorithm>
#include <cstdio>
#include <tuple>

#include "protocol/request_steps.h"

static const Said *said(const Record &r, uint32_t req_id)
{
	for (const Said &s : r.requests)
		if (s.req_id == req_id)
			return &s;
	return nullptr;
}

ClientProtocol::ClientProtocol(const Layout &l, const Settings &s, Net &io_, int id_, uint32_t req_id_, std::vector<int32_t> prompt,
	       int n_gen, std::vector<int32_t> have)
	: lay(l), set(s), io(io_), id(id_), req_id(req_id_)
{
	req.prompt = std::move(prompt);
	req.n_gen = n_gen;
	req.chunk_len = set.chunk_len;
	M = RequestSteps((int)req.prompt.size(), req.chunk_len).M();
	out = std::move(have);
	for (size_t t = 0; t < out.size(); t++)
		toks[(int)t] = out[t];
	seen.resize(lay.N);
	contacts.resize(lay.N);
	hearers.resize(lay.N);
	heard_by_neighbours.assign(lay.N, 0);
	poll_gap.assign(lay.N, 1);
	poll_due.assign(lay.N, 0);
	last_probe.assign(lay.N, 0);
	probe_now.assign(lay.N, 0);
	shard_of.resize(lay.N);
	for (int n = 0; n < lay.N; n++)	// at first the client knows the layout: every node's home shard
		shard_of[n] = lay.home(n);
}

Msg ClientProtocol::msg(Kind k) const
{
	Msg m = make_msg((uint16_t)k, req_id, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = id;
	m.h.from = -1;
	return m;
}

// a question to node n: directly, and through a few nodes heard lately when Contact::relay_due says so (the
// relay feature, relay.cpp; as for the nodes)
void ClientProtocol::ask_to(int n, Msg &&m)
{
	if (contacts[n].relay_due(set, now, t0, !gone(n)))
		through_others(n, m, false);
	send(n, std::move(m), false);
}

// m to node n through a few nodes heard lately, chosen as a node chooses them (relays_to): those known to hear n
// first, the nodes that said they heard from it within gone_ms among them (ask_neighbours)
void ClientProtocol::through_others(int n, const Msg &m, bool reliable)
{
	const uint64_t G = ms_ns(set.gone_ms);
	for (int r : relays_to(
		     lay, set, id, n, now, set.relays, [this](int x) -> const Contact & { return contacts[x]; },
		     [this](int x) { return shard_of[x]; },
		     [&](int x) {
			     auto h = hearers[n].find(x);
			     return h != hearers[n].end() && now - h->second <= G;
		     }))
		send(r, relay_wrap(msg(K_RELAY), n, m), reliable);
}

// the way the question came; one that came directly also through others when Contact::relay_due says so (as a
// node's)
void ClientProtocol::answer(int n, Msg &&m, bool reliable)
{
	if (via >= 0 && via != n && set.relay) {
		m = relay_wrap(msg(K_RELAY), n, m);
		n = via;
	} else if (set.relay_heard && contacts[n].relay_due(set, now, t0, !gone(n)))
		through_others(n, m, reliable);
	send(n, std::move(m), reliable);
}

// any message to node n, directly (until n says it heard this client, ask_to counts from the first). It
// says whether this client hears n, as a node's does (NodeProtocol::to): n asks this client through others too
// when it does not.
void ClientProtocol::send(int n, Msg &&m, bool reliable)
{
	contacts[n].sent_to(now);
	const bool hears = contacts[n].hears(set, now);
	m.h.flags = (uint16_t)((m.h.flags & ~HEARD) | (hears ? HEARD : 0));
	if (reliable)
		io.send(n, std::move(m));
	else
		io.datagram(n, std::move(m));
}

void ClientProtocol::start(uint64_t t)
{
	if (!fits()) {
		io.log("client " + std::to_string(id) + ": request " + std::to_string(req_id) + " does not fit in the nodes' " +
		       std::to_string(set.ctx) + " positions: not started");
		return;
	}
	rng = 0x9e3779b97f4a7c15ULL * (uint64_t)(id + 1);
	now = t0 = tok_last = t;
	if (!req.key)
		req.key = t;
	tok_t.assign(out.size(), t);
	on = true;
	hand_in();
	t_poll = now - ms_ns(set.poll_ms);	// the first poll at once
}

// R8: the request to the nodes of stage 0, with the tokens the client has. Only a hint: a node of
// stage 0 that lacks the request pulls it.
void ClientProtocol::hand_in()
{
	Request r = req;
	r.have = out;
	for (int n = 0; n < lay.N; n++)
		if (shard_of[n] >= 0 && lay.first_stage(shard_of[n])) {
			Msg m = msg(K_REQUEST);
			m.data = pack_request(r);
			send(n, std::move(m), true);
		}
}

void ClientProtocol::tick(uint64_t t)
{
	now = t;
	if (on && now - t_poll >= ms_ns(set.poll_ms)) {
		t_poll = now;
		period();
	}
}

// the tokens it lacks, by name: from the nodes of stage 0, and the next two from the last stage's
void ClientProtocol::want()
{
	std::vector<Name> names;
	for (int t = (int)out.size(); t < std::min(req.n_gen, (int)out.size() + 8); t++)
		if (!toks.count(t))
			names.push_back(Name{ V_TOKEN, 0, 0, M - 1 + t });
	if (names.empty())
		return;
	t_want = now;
	const std::vector<Name> two(names.begin(), names.begin() + std::min<size_t>(2, names.size()));
	for (int n = 0; n < lay.N; n++) {
		const int q = shard_of[n];
		if (q < 0 || !(lay.first_stage(q) || lay.last_stage(q)))
			continue;
		Msg m = msg(K_PULL);
		m.data = pack_names(lay.first_stage(q) ? names : two);
		ask_to(n, std::move(m));
	}
}

void ClientProtocol::message(uint64_t t, Msg &&m)
{
	now = t;
	const int src = m.h.src;
	if (!on || src < 0 || src >= lay.N)
		return;
	const bool heard_you = (m.h.flags & HEARD) != 0;
	m.h.flags &= (uint16_t)~HEARD;
	contacts[src].heard_from(now, via < 0, heard_you, via);
	if (m.h.type == K_RELAY) {	// an answer passed on
		Msg inner;
		if (m.h.pos != id || !relay_unwrap(m, inner))
			return;
		via = src;
		message(t, std::move(inner));
		via = -1;
		return;
	}
	if (m.h.type != K_RECORD && m.h.req_id != req_id)	// a record is of every request
		return;
	switch ((Kind)m.h.type) {
	case K_RECORD: {
		Record rec;
		std::vector<Name> names;
		if (!unpack_record(m.data, rec, names))
			return;
		// the newest record: one told later in the node's life, or in a later life (an older one is a telling
		// that came late). A node whose storage was wiped tells older ones until its neighbours tell it its last
		// incarnation (docs/protocol.md, Records): meanwhile its last record before stands. A node that refuses
		// an assignment (R9) answers with its record as it is then, as it answers a poll: it is taken alike, and
		// the shard is decided again with it (it shows why: the node has moved on, or its record changed)
		if (m.h.flags != REC_POLL && m.h.flags != REC_REFUSE)
			return;
		// when the question it answers went: the poll it echoes, or the assignment it refuses (0: not known)
		Seen &s = seen[src];
		uint64_t asked = 0;
		if (m.h.flags == REC_REFUSE) {
			auto a = sent.find(src);
			if (a != sent.end() && a->second.shard == m.h.to)
				asked = a->second.t;
			sent.erase(src);
			pend.erase(m.h.to);
		} else {
			s.poll = std::max(s.poll, m.h.step);
			if (m.h.step <= poll_no && poll_no - m.h.step < POLLS_KEPT)
				asked = polled[m.h.step % POLLS_KEPT];
		}
		for (const HeardOf &h : rec.heard)
			heard_of(src, h, asked);
		if (!s.t || rec.version > s.rec.version || (rec.version == s.rec.version && rec.counter >= s.rec.counter)) {
			shard_of[src] = rec.shard;
			rec.heard.clear();
			s.rec = std::move(rec);
			s.t = now;
		}
		return;
	}
	case K_VALUE: {
		const Name n = value_name(m.h);
		const int k = n.step - (M - 1);
		if (n.kind != V_TOKEN || k < 0 || k >= req.n_gen || m.data.size() < 4)
			return;
		int32_t tok;
		memcpy(&tok, m.data.data(), 4);
		if (m.h.aux2 && m.h.attempt == attempt)	// made in this attempt: the last stage has done the step (C6)
			tok_top = std::max(tok_top, n.step);
		auto [it, fresh] = toks.try_emplace(k, tok);
		if (!fresh) {
			if (it->second != tok) {
				char buf[160];
				snprintf(buf, sizeof(buf), "client %d: WRONG: request %u token %d: %d from node %d, had %d", id, req_id,
					 k, tok, src, it->second);
				io.log(buf);
			}
			return;
		}
		tok_last = now;
		while (toks.count((int)out.size())) {
			out.push_back(toks[(int)out.size()]);
			tok_t.push_back(now);
			char buf[120];
			snprintf(buf, sizeof(buf), "client %d: request %u token %zu (from node %d)", id, req_id, out.size() - 1, src);
			io.log(buf);
		}
		// with every token it says so at once (POLL_DONE), not at the next period (unless held: the simulation's)
		if (done() && !done_poll && !simulation.hold_done)
			poll();
		// a later token came before an earlier one: that one's push was lost
		if (!done() && now - t_want > ms_ns(set.trip_ms) && toks.rbegin()->first > (int)out.size())
			want();
		return;
	}
	case K_PULL: {		// a node of stage 0 pulls: the request, a token the client has
		std::vector<Name> names;
		if (!unpack_names(m.data, names))
			return;
		for (const Name &n : names) {
			const int k = n.step - (M - 1);
			if (n.kind == V_REQ) {
				Request r = req;
				r.have = out;
				Msg a = msg(K_REQUEST);
				a.data = pack_request(r);
				answer(src, std::move(a), true);
			} else if (n.kind == V_TOKEN && k >= 0 && k < (int)out.size()) {
				Msg a = msg(K_VALUE);
				set_name(a.h, n);
				a.data.resize(4);
				memcpy(a.data.data(), &out[k], 4);
				answer(src, std::move(a), false);
			}
		}
		return;
	}
	default:
		return;
	}
}

// once every poll period: what the view says, the two decisions, the next poll
void ClientProtocol::period()
{
	View v = view();
	// another client has started a new attempt: follow it; the records the nodes tell once the next poll has
	// told them of it will count
	const uint64_t top = greatest_attempt(v);
	if (top > attempt) {
		follow(top);
		v.clear();
	}
	// R7: it decides only in a period in which some node answered its latest poll. One that hears no node is the
	// one cut off: the records it has stand for gone_ms after each node's last answer, and it would take the
	// shards' nodes to be gone one shard after another while still counting the others there
	bool answered = false;
	for (int n = 0; n < lay.N && !answered; n++)
		answered = seen[n].poll == poll_no;
	if (answered && !v.empty()) {
		refresh(v);
		dead_ends_seen(v);
		Picture pic = picture(v);
		// the gone nodes a pending decision rests on (R9's, R10's, below) are polled in every poll while it is
		// pending, not by the backoff, and stay asked for through the periods that decide nothing: whenever the rest
		// lets the decision go, it is on one poll
		std::fill(probe_now.begin(), probe_now.end(), 0);
		// C3: the common checkpoint, by the checkpoints the holders that are there hold (not quiet: told, it has
		// the nodes drop the older ones); told to the nodes, with the level below. C5: a recomputation starts from
		// it (made again after dead_start has had its say), or from the empty state
		const int32_t next = common_to_tell(common_checkpoint(v, true));
		if (next != common) {
			below = common;
			common = next;
		}
		told = std::max(told, common);
		told_below = std::max(told_below, below);
		assign(v, pic);
		// R10: recompute. Every judgement is on the newest records of the nodes that are there, not on the
		// latest poll's answers alone: answers are lost now and then, and the chance that every shard
		// answers within the same period falls exponentially with their number
		// R10's decision rests on the gone nodes of a shard without a usable state from the moment it lacks
		// one, while a node of it may still take a state (reachable): once none can, it is on one poll
		std::vector<int> lacking;
		const std::vector<int> shards = broken(v, pic, &lacking);
		bool on_poll = true;
		for (int n = 0; n < lay.N; n++)
			if (gone(n)) {
				if (std::find(lacking.begin(), lacking.end(), shard_of[n]) != lacking.end())
					probe_now[n] = 1;
				if (std::find(shards.begin(), shards.end(), shard_of[n]) != shards.end())
					on_poll = on_poll && absent(n);
			}
		if (loading_decides() || all_ready(pic)) {
			// the start would be another if a quiet holder were not there: the recomputation waits for it; so it
			// does while a node last known on one of the shards that is gone was not polled in the latest poll (it
			// may be back with the shard's state)
			const bool waits = !on_poll || recompute_from(common_checkpoint(v, true)) != recompute_from(common_checkpoint(v, false));
			if (!shards.empty() && !waits && !simulation.no_recompute && !done() &&
			    (simulation.blind || now - tok_last >= ms_ns(set.poll_ms)) &&
			    (!simulation.on_recompute || simulation.on_recompute(shards))) {
				dead_start(shards, v);
				recompute(shards, recompute_from(common_checkpoint(v, true)));
			}
		}
	}
	poll();
	if (!done())
		want();
}

// What node r said it has of node x (ask_neighbours): when it last heard from x, and x's record as far as r has it,
// taken when newer than the one the client has. A newer version: x has moved or restarted since, and what the
// record said of its requests and checkpoints no longer counts; what r has of x's part of this request is at r's
// version of x
// How long ago r heard from x is dated from the question its answer answers: r made the record after the question
// went, so it heard from x at least that long before the question. Dated from the answer's arrival, a record that
// came late (a datagram held seconds on its way) would say that x was heard more lately than it was, and a node gone
// would stay there for the client as much longer. An answer to a question it no longer knows says nothing of when
void ClientProtocol::heard_of(int r, const HeardOf &h, uint64_t asked)
{
	const int x = h.node;
	if (!set.ask_neighbours || x < 0 || x >= lay.N || x == r)
		return;
	if (asked && h.ago_ms >= 0 && ms_ns(h.ago_ms) <= asked) {
		const uint64_t t = asked - ms_ns(h.ago_ms);
		uint64_t &w = hearers[x][r];
		w = std::max(w, t);
		heard_by_neighbours[x] = std::max(heard_by_neighbours[x], t);
	}
	Seen &s = seen[x];
	if (!h.version || (s.t && (h.version < s.rec.version || (h.version == s.rec.version && h.counter <= s.rec.counter))))
		return;
	if (h.version != s.rec.version) {
		s.rec.requests.clear();
		s.rec.checkpoints.clear();
	}
	s.rec.shard = h.shard;
	s.rec.ready = h.ready;
	s.rec.version = h.version;
	s.rec.counter = h.counter;
	if (h.has_said) {
		Said sd = h.said;
		sd.req_id = req_id;
		auto it = std::find_if(s.rec.requests.begin(), s.rec.requests.end(), [&](const Said &o) { return o.req_id == req_id; });
		if (it != s.rec.requests.end())
			*it = sd;
		else
			s.rec.requests.push_back(sd);
	}
	s.t = now;
	shard_of[x] = h.shard;
}

// R7: the view, the newest record of each node that is there
ClientProtocol::View ClientProtocol::view() const
{
	View v;
	for (int n = 0; n < lay.N; n++)
		if (seen[n].t && !gone(n))
			v[n] = &seen[n];
	return v;
}

// the greatest attempt of the request the view tells of (0: none)
uint64_t ClientProtocol::greatest_attempt(const View &v) const
{
	uint64_t top = 0;
	for (const auto &[n, s] : v)
		if (const Said *sd = said(s->rec, req_id))
			top = std::max(top, sd->attempt);
	return top;
}

void ClientProtocol::follow(uint64_t top)
{
	char buf[120];
	snprintf(buf, sizeof(buf), "client %d: request %u: follows attempt %llu", id, req_id, (unsigned long long)attempt_count(top));
	io.log(buf);
	attempt = top;
	// C3: the common checkpoint belongs to an attempt: the one told in this attempt's polls is its start
	// (one above it would have the nodes drop the checkpoint the attempt starts from), and so is the level
	// below; the greatest ever told rise with them
	common = below = tok_top = attempt_start(top);
	told = std::max(told, common);
	told_below = std::max(told_below, below);
}

// What it sent and the fetches it started, by the view. An assignment is over once the node's record
// has another version; or once the node has answered a poll sent after it with the record it was sent for:
// the period's poll goes out after its decisions, so the assignment did not reach the node before that poll
// did (lost, or the refusal answering it lost), and its shard is decided again at once (a copy that comes late
// moves the node all the same: the shard has one node more); or three periods on, when the node does not
// answer. A node assigned and not yet seen to have moved is left out of the view. A fetch is over when its
// node is ready, on another shard, or gone.
void ClientProtocol::refresh(View &v)
{
	const uint64_t P = ms_ns(set.poll_ms);
	for (auto it = sent.begin(); it != sent.end();) {
		auto f = v.find(it->first);
		const bool moved = f != v.end() && f->second->rec.version != it->second.version;
		const bool missed = !moved && seen[it->first].poll > it->second.poll;
		if (missed)
			pend.erase(it->second.shard);
		if (now - it->second.t > 3 * P || moved || missed)
			it = sent.erase(it);
		else
			++it;
	}
	for (const auto &[n, x] : sent)
		v.erase(n);
	for (auto it = fetching.begin(); it != fetching.end();) {
		auto f = v.find(it->first);
		const bool over = gone(it->first) ||
				  (f != v.end() && (f->second->rec.ready || f->second->rec.shard != it->second.first));
		it = over ? fetching.erase(it) : std::next(it);
	}
}

void ClientProtocol::Picture::without(int n)
{
	for (size_t q = 0; q < ready.size(); q++) {
		std::erase(ready[q], n);
		std::erase(loading[q], n);
		for (auto &[k, g] : goods)
			std::erase(g[q], n);
	}
}

// the shards' nodes by the view, and the requests' attempts; a request's attempt: on each shard the
// nodes whose record says their state is usable
ClientProtocol::Picture ClientProtocol::picture(const View &v) const
{
	Picture pic;
	pic.ready.resize(lay.S);
	pic.loading.resize(lay.S);
	for (const auto &[n, s] : v) {
		if (s->rec.shard < 0 || s->rec.shard >= lay.S)
			continue;
		(s->rec.ready ? pic.ready : pic.loading)[s->rec.shard].push_back(n);
		for (const Said &sd : s->rec.requests)
			pic.attempts[sd.req_id] = std::max(pic.attempts[sd.req_id], sd.attempt);
	}
	pic.attempts[req_id] = attempt;
	for (const auto &[k, rho] : pic.attempts) {
		std::vector<std::vector<int>> &g = pic.goods[k];
		g.resize(lay.S);
		for (int q = 0; q < lay.S; q++) {
			for (int n : pic.ready[q]) {
				const Said *sd = said(v.at(n)->rec, k);
				if (sd && sd->attempt == rho && sd->usable)
					g[q].push_back(n);
			}
		}
	}
	return pic;
}

// C3: the greatest step every shard has a checkpoint of on a holder that is there (-1: none), by the node's newest
// record, one its storage has written (said_written: it outlives a restart). Any holder (holders_give); without it
// only a giver of the shard (Layout::gives_checkpoint): one on the shard, or storing it by the layout, as one that
// left the shard dropped it. C5: not a dead end it remembers (dead_starts, dead_ends), unless a holder it was not
// found at says it has it. fresh_only: the holders that are not quiet only.
int32_t ClientProtocol::common_checkpoint(const View &v, bool fresh_only) const
{
	int32_t now_common = -1;
	if (set.checkpoint_every <= 0)
		return now_common;
	std::vector<std::map<int32_t, std::set<int>>> at(lay.S);	// by shard, by step: the holders that have it
	for (const auto &[n, s] : v)
		for (const CheckpointSaid &c : s->rec.checkpoints)
			if (c.req_id == req_id && c.shard >= 0 && c.shard < lay.S && (c.written || !set.said_written) &&
			    (set.holders_give || lay.gives_checkpoint(n, s->rec.shard, c.shard)) && !(fresh_only && quiet(n)))
				at[c.shard][c.step].insert(n);
	for (const auto &[st, g0] : at[0]) {
		bool all = true;
		for (int q = 0; q < lay.S && all; q++) {
			auto f = at[q].find(st);
			all = f != at[q].end() && !remembered_dead(q, st, f->second);
		}
		if (all)
			now_common = std::max(now_common, st);
	}
	return now_common;
}

// C5: X(q, step) was found at a dead end (dead_starts: as a recomputation's start, at the holders counted then;
// dead_ends: by a node told its holders, at those told), and no holder of `holders` is one it was not found at
bool ClientProtocol::remembered_dead(int q, int32_t step, const std::set<int> &holders) const
{
	auto none_new = [&](const std::set<int> &then) {
		return std::none_of(holders.begin(), holders.end(), [&](int n) { return !then.count(n); });
	};
	if (set.dead_starts) {
		auto d = dead_starts.find(step);
		if (d != dead_starts.end()) {
			auto e = d->second.find(q);
			if (e != d->second.end() && none_new(e->second))
				return true;
		}
	}
	if (set.dead_ends) {
		auto d = dead_ends.find({ q, step });
		if (d != dead_ends.end() && none_new(d->second))
			return true;
	}
	return false;
}

// C3: the common checkpoint told from now on in this attempt, the answers making `made`: it only rises, and
// none older than the greatest level below ever told is told (without two_levels: the greatest ever told)
int32_t ClientProtocol::common_to_tell(int32_t made) const
{
	return made > common && made >= floor_told() ? made : common;
}

// C5: the step a recomputation starts from, the answers making the common checkpoint `made`: that one, or the empty
// state (-1) when it is older than the greatest level below ever told (the nodes drop what is older: C4)
int32_t ClientProtocol::recompute_from(int32_t made) const
{
	return made >= floor_told() ? made : -1;
}

// D2: by step, the nodes in the view on a shard (ready or loading it) that say they hold shard q's checkpoint at
// it, written or not: any (holders_give), or a giver of q (Layout::gives_checkpoint). X(q, -1) is not held: every
// node has it
std::map<int32_t, std::set<int>> ClientProtocol::holders_of(int q, const View &v) const
{
	std::map<int32_t, std::set<int>> out;
	for (const auto &[n, s] : v)
		if (s->rec.shard >= 0 && s->rec.shard < lay.S)
			for (const CheckpointSaid &c : s->rec.checkpoints)
				if (c.req_id == req_id && c.shard == q && c.step >= 0 &&
				    (set.holders_give || lay.gives_checkpoint(n, s->rec.shard, q)))
					out[c.step].insert(n);
	return out;
}

// C6's bound as the client knows it: the last stage's step in this attempt, by the tokens made in it that it has
// and by the records of the last stage's nodes in it (at least the attempt's start)
int32_t ClientProtocol::last_step(const View &v) const
{
	int32_t t = std::max(tok_top, attempt_start(attempt));
	for (const auto &[n, s] : v) {
		const Said *sd = said(s->rec, req_id);
		if (sd && sd->attempt == attempt && sd->done != NO_STATE && s->rec.shard >= 0 && s->rec.shard < lay.S &&
		    lay.last_stage(s->rec.shard))
			t = std::max(t, sd->done);
	}
	return t;
}

// C2: what it tells node `self` of shard q, whose state (if any) is at lo - 1: of the steps from lo to C6's bound
// (the farther of the last stage's step and the common checkpoint) that are not dead ends it remembers, the
// farthest held by another node and the next lower, up to 8 holders each, those that answered its latest poll
// first; the farthest step first
std::vector<std::pair<int32_t, int>> ClientProtocol::holders_for(int q, int32_t lo, int self, const View &v, uint32_t latest) const
{
	std::vector<std::pair<int32_t, int>> out;
	const int32_t hi = std::max(last_step(v), common);
	const std::map<int32_t, std::set<int>> h = holders_of(q, v);
	int steps = 0;
	for (auto it = h.rbegin(); it != h.rend() && steps < 2; ++it) {
		const auto &[c, hs] = *it;
		if (c < lo || c > hi || remembered_dead(q, c, hs))
			continue;
		std::vector<int> xs;
		for (int x : hs)
			if (x != self)
				xs.push_back(x);
		if (xs.empty())
			continue;
		std::stable_sort(xs.begin(), xs.end(), [&](int a, int b) { return (seen[a].poll == latest) > (seen[b].poll == latest); });
		if (xs.size() > 8)
			xs.resize(8);
		for (int x : xs)
			out.emplace_back(c, x);
		steps++;
	}
	return out;
}

// R10: the view has a state of shard q that a node of it would take (C6): in an attempt from -1, the empty state
// while no node of q is stuck (empty_checkpoint); a checkpoint of q from the attempt's start to C6's bound, farther
// than every state of q a ready node of q says it is stuck at, held by a node in the view, not a dead end it
// remembers (holders_give: the same as holders_for tells it; without it no checkpoint counts, as no node is told
// where one is)
bool ClientProtocol::reachable(int q, const View &v) const
{
	const int32_t s = attempt_start(attempt);
	int32_t stuck = NO_STATE;
	for (const auto &[n, x] : v) {
		const Said *sd = said(x->rec, req_id);
		if (x->rec.shard == q && x->rec.ready && sd && sd->attempt == attempt && sd->done != NO_STATE && !sd->usable)
			stuck = std::max(stuck, sd->done);
	}
	if (set.empty_checkpoint && s < 0 && stuck == NO_STATE)
		return true;
	if (!set.holders_give)
		return false;
	const int32_t lo = stuck == NO_STATE ? s : std::max(s, stuck + 1), hi = std::max(last_step(v), common);
	for (const auto &[c, hs] : holders_of(q, v))
		if (c >= lo && c <= hi && !remembered_dead(q, c, hs))
			return true;
	return false;
}

static bool stores(const Record &r, int q)
{
	return std::find(r.stores.begin(), r.stores.end(), q) != r.stores.end();
}

// R9: shard q has no node: none ready on it or loading it by the answers, none assigned it lately (refresh), and
// every node last known on it not there by the latest poll (absent). While they are all gone they are all polled in
// every poll (probe_now), so that the decision has them on one poll (polling only those not on the latest poll
// would have the backoff take the others out of the next, one shard's nodes taking turns); while an assignment is
// pending too: the assignment found lost (refresh) has the shard decided again at once, on the latest poll
bool ClientProtocol::without_node(int q, const Picture &pic) const
{
	if (!pic.ready[q].empty() || !pic.loading[q].empty())
		return false;
	bool on_poll = true;
	for (int n = 0; n < lay.N; n++)
		if (shard_of[n] == q) {
			if (!gone(n))
				return false;
			on_poll = on_poll && absent(n);
		}
	for (int n = 0; n < lay.N; n++)
		if (shard_of[n] == q)
			probe_now[n] = 1;
	auto pd = pend.find(q);
	return on_poll && !(pd != pend.end() && now - pd->second < 3 * ms_ns(set.poll_ms));
}

// R9: who can go to shard q, those that store it first, then those in a domain where q has no node (the copies of
// a shard in as many domains as they can: Layout), then those in the domain that has most of q's stage, then by
// number: on each shard, not the node that stays for any request (with no request
// there: not the lowest-numbered node), nor a quiet one; none of a shard where a node
// that stays is quiet (quiet_waits: it would be relied on as the one that stays on a record of unknown age). The
// node that stays for a request is the good one farthest on, the lowest-numbered of those as far (farther,
// msg.h): a state farther on along the same chain is all that the others could become.
std::vector<ClientProtocol::Move> ClientProtocol::movable(int q, const View &v, const Picture &pic) const
{
	std::vector<Move> out;
	for (int qq = 0; qq < lay.S; qq++) {
		std::set<int> stay;
		std::vector<Keep> kp;
		for (const auto &[k, g] : pic.goods)
			if (!g[qq].empty()) {
				Keep far;
				for (int n : g[qq]) {
					const Keep kn{ k, n, pic.attempts.at(k), said(v.at(n)->rec, k)->done };
					if (far.node < 0 || farther(kn, far, set.keep_far))
						far = kn;
				}
				stay.insert(far.node);
				kp.push_back(far);
			}
		if (stay.empty()) {
			int lo = -1;
			for (int n : pic.ready[qq])
				lo = lo < 0 ? n : std::min(lo, n);
			if (lo < 0)
				for (int n : pic.loading[qq])
					lo = lo < 0 ? n : std::min(lo, n);
			stay.insert(lo);
		}
		// one that stays quiet may be gone, and another node of the shard as far on or farther than it says: none
		// goes. One that stays and is not quiet is as far on as any that goes, by the node's guard; a quiet node
		// that does not stay, farther on than its record says or gone, changes nothing for those that go
		if (std::any_of(stay.begin(), stay.end(), [&](int n) { return n >= 0 && quiet(n); }))
			continue;
		for (const auto *v : { &pic.ready[qq], &pic.loading[qq] })
			for (int n : *v) {
				if (quiet(n))
					continue;
				if (simulation.blind || !stay.count(n))
					out.push_back(Move{ n, kp });
			}
	}
	// The nodes of q's stage are those the picture has on its shards, ready or loading (a node assigned
	// in this period is left out of the picture), by domain. A node of the stage in another domain than the
	// node that takes q over gets each partial sum from it, and it gets theirs, as a copy of its own: a
	// multicast reaches one domain. With one domain, or none given, no node is in another.
	std::map<int, int> in;
	int on_stage = 0;
	for (int r = 0; r < lay.P; r++) {
		const int qq = lay.shard(lay.stage(q), r);
		for (const auto *v : { &pic.ready[qq], &pic.loading[qq] })
			for (int n : *v) {
				in[lay.domain_of(n)]++;
				on_stage++;
			}
	}
	auto copy_there = [&](int x) {	// q has a node in x's domain
		for (const auto *v : { &pic.ready[q], &pic.loading[q] })
			for (int n : *v)
				if (lay.same_domain(n, x))
					return true;
		return false;
	};
	auto key = [&](int x) {
		auto u = in.find(lay.domain_of(x));
		return std::make_tuple(!stores(v.at(x)->rec, q), copy_there(x), on_stage - (u == in.end() ? 0 : u->second), x);
	};
	std::sort(out.begin(), out.end(), [&](const Move &a, const Move &b) { return key(a.node) < key(b.node); });
	return out;
}

// The node shard q is fetched from by node x, one that stores it (-1: none there): a ready one before
// one that is moving itself (its record says it is loading a shard: it may be given up, and it is busy),
// of those the one this client has the fewest fetches going from (a source's link and storage are shared
// by its fetches: two from one took twice as long on 240 nodes, docs/results/runtime-240-nodes.md), then
// one in x's domain (the shard then does not cross the links between the domains), then one in the domain the
// fewest fetches go out of to another domain (its link to the rest of the network carries them all), then the
// lowest-numbered. That spreads the fetches of nodes in several domains; those of nodes in one domain share its
// link in, wherever they come from (in the simulation sixteen fetched into one domain, after a stage's domains
// were lost, were ready at the same time from one domain's nodes as from four's).
int ClientProtocol::fetch_from(int x, int q, const View &v) const
{
	std::map<int, int> going, leaving;	// by node: the fetches going from it; by domain: those out of it
	for (const auto &[n, a] : fetching) {
		going[a.second]++;
		if (!lay.same_domain(a.second, n))
			leaving[lay.domain_of(a.second)]++;
	}
	int from = -1;
	std::tuple<bool, int, bool, int> best;
	for (const auto &[n, s] : v) {
		const bool away = !lay.same_domain(n, x);
		const std::tuple<bool, int, bool, int> k = { !s->rec.ready, going[n], away, away ? leaving[lay.domain_of(n)] : 0 };
		if (n != x && stores(s->rec, q) && !quiet(n) && (from < 0 || k < best)) {
			from = n;
			best = k;
		}
	}
	return from;
}

// R9: assign, a node to each shard without one
void ClientProtocol::assign(const View &v, Picture &pic)
{
	for (int q = 0; q < lay.S; q++) {
		if (!without_node(q, pic))
			continue;
		std::vector<Move> moves = movable(q, v, pic);
		if (moves.empty())
			continue;
		const int x = moves[0].node;
		const Record &rec = v.at(x)->rec;
		int from = -1;
		if (!stores(rec, q)) {
			from = fetch_from(x, q, v);
			if (from < 0)
				continue;
			fetching[x] = { q, from };
		}
		pic.without(x);
		pend[q] = now;
		sent[x] = Sent{ rec.version, now, poll_no, q };
		counts.assigns++;
		char buf[160];
		snprintf(buf, sizeof(buf), "client %d: shard %d has no node: assigns node %d (on shard %d, heard %.1f s ago, by its neighbours %.1f)", id, q, x, rec.shard,
			 contacts[x].heard ? (now - contacts[x].heard) / 1e9 : -1.0, heard_by_neighbours[x] ? (now - heard_by_neighbours[x]) / 1e9 : -1.0);
		std::string line = buf;
		if (from >= 0)
			line += ", fetched from node " + std::to_string(from);
		for (int n = 0; n < lay.N; n++)		// the shard's nodes it last knew: last heard, directly, by its neighbours
			if (shard_of[n] == q) {
				const Contact &l = contacts[n];
				snprintf(buf, sizeof(buf), "; node %d heard %.1f s ago, directly %.1f, by its neighbours %.1f", n,
					 l.heard ? (now - l.heard) / 1e9 : -1.0, l.direct ? (now - l.direct) / 1e9 : -1.0,
					 heard_by_neighbours[n] ? (now - heard_by_neighbours[n]) / 1e9 : -1.0);
				line += buf;
			}
		io.log(line);
		Msg m = msg(K_ASSIGN);
		m.h.to = q;
		m.h.attempt = rec.version;	// an assignment is of no request
		m.h.pos = from;
		m.data = pack_keep(moves[0].keep);
		ask_to(x, std::move(m));
	}
}

// R10 decides while a shard's new node loads (recompute_loading). With the empty state a checkpoint every node holds
// (empty_checkpoint) and the holders counted (holders_give), reachable says of a shard without a ready node, as of
// any other, whether a node of it would take a state: in an attempt from -1 the empty state, in one from a
// checkpoint one a holder in the view has. Waiting for every shard's new node to load decides nothing more, and the
// stages that are there would wait with it instead of computing again
bool ClientProtocol::loading_decides() const
{
	return set.recompute_loading && set.empty_checkpoint && set.holders_give;
}

// R10, without loading_decides: every shard has a ready node, by the view (a node assigned by this client left out).
// A shard without a node then counts as one without a state, and would be recomputed in every period until its
// node is ready. A quiet node counts: that it is there through the recomputation is no more known of a node heard a
// moment ago, and one that goes is a shard to fill (R9), whose new node takes the attempt's start, as after any node
// lost then. Waiting for it to be heard of again holds R10 back in most periods once the shards are many and answers
// are lost
bool ClientProtocol::all_ready(const Picture &pic) const
{
	for (int q = 0; q < lay.S; q++)
		if (pic.ready[q].empty())
			return false;
	return true;
}

// R10: no node has a usable state of the request in this attempt on shard q, by the view or the nodes' silence.
// What the shard lacks is judged here alone; whether a node of it would take a state is reachable's, whether a
// step still to be made needs the shard needed's
bool ClientProtocol::without_state(int q, const View &v, const Picture &pic) const
{
	const std::vector<int> &good = pic.goods.at(req_id)[q];
	// a node that has this attempt and whose state is not good
	auto lack = [&](int n) {
		auto f = v.find(n);
		if (f == v.end())
			return false;
		const Said *sd = said(f->second->rec, req_id);
		return sd && sd->attempt == attempt && f->second->rec.shard == q && std::find(good.begin(), good.end(), n) == good.end();
	};
	if (simulation.blind)
		for (int n : pic.ready[q])
			if (lack(n))
				return true;
	bool is = good.empty();
	for (int n : pic.ready[q])
		is = is && lack(n);
	for (int n = 0; n < lay.N && is; n++)	// a quiet node: by its silence it is neither gone nor without a state
		if (shard_of[n] == q)
			is = !quiet(n) && (gone(n) || lack(n));
	return is;
}

// R10 (needed_only): a step still to be made needs shard q's stage g when no node of g that is there has done the
// request's last step in this attempt with a usable state, and g is the last stage or the next stage needs what
// g hands on of the last step: it is needed itself, and some shard of it has no node there with a usable state
// that holds the last step's input or is past it. A node of g that has done the last step keeps the stage's sums
// and what it hands on of every step until the last stage is steps_kept beyond them (R3); they stand for q's
// partial sums and what q would hand on (a sum is given for a partial sum pulled; what a stage hands on is pulled
// from any node of it), so the request is done without q. Of the last stage: a node that has done the last step
// has the last token. Once every shard of the next stage holds the last step's input, nothing g makes is asked
// for again. The records of the nodes there count, a quiet one's too: what it says it has holds a recomputation
// back until it is gone (quiet_waits)
bool ClientProtocol::needed(int q, const View &v) const
{
	if (!set.needed_only || simulation.blind)
		return true;
	const int32_t last = M + req.n_gen - 2;		// the step that gives the last token
	std::vector<char> done(lay.G, 0), holds(lay.S, 0);	// a stage past the last step; a shard holding its input
	for (const auto &[n, s] : v) {
		const int qq = s->rec.shard;
		if (qq < 0 || qq >= lay.S || !s->rec.ready)
			continue;
		const Said *sd = said(s->rec, req_id);
		if (!sd || sd->attempt != attempt || !sd->usable || sd->done == NO_STATE)
			continue;
		if (sd->done >= last)
			done[lay.stage(qq)] = holds[qq] = 1;
		else if (sd->done == last - 1 && sd->has_input)
			holds[qq] = 1;
	}
	bool next_needs = true;		// the stage after g needs g's output: none after the last stage
	for (int g = lay.G - 1; g >= lay.stage(q); g--) {
		const bool needs = !done[g] && next_needs;
		if (g == lay.stage(q))
			return needs;
		bool all_hold = true;
		for (int qq = g * lay.P; qq < (g + 1) * lay.P; qq++)
			all_hold = all_hold && holds[qq];
		next_needs = needs && !all_hold;
	}
	return true;
}

// R10: the shards without a usable state that a step still to be made needs (lacking), and of those the ones
// that the view has no state of that a node of them would take (broken)
std::vector<int> ClientProtocol::broken(const View &v, const Picture &pic, std::vector<int> *lacking) const
{
	std::vector<int> out;
	for (int q = 0; q < lay.S; q++)
		if (without_state(q, v, pic) && needed(q, v)) {
			if (lacking)
				lacking->push_back(q);
			if (!reachable(q, v))
				out.push_back(q);
		}
	return out;
}

// C5 (dead_starts): a recomputation is due and the attempt started from a checkpoint (the common one told since is
// its start, so that is the one its nodes take: C6). On a shard without a usable state a ready node of this attempt
// says it has no state, and not that its state is usable: it could not get the start's checkpoint from any holder
// (C6: a dead end). The step is remembered with the holders that say they have the shard's checkpoint now, those
// the common checkpoint is counted on (holders_of): no recomputation starts from it again until one not among
// them says it has it (common_checkpoint). Without it, the common checkpoint the same holders make is the same
// step, and the next attempt finds the same dead end.
void ClientProtocol::dead_start(const std::vector<int> &shards, const View &v)
{
	const int32_t s = attempt_start(attempt);
	if (!set.dead_starts || s < 0 || common != s)
		return;
	for (int q : shards) {
		bool dead = false;
		for (const auto &[n, x] : v) {
			const Said *sd = said(x->rec, req_id);
			dead = dead || (x->rec.shard == q && x->rec.ready && sd && sd->attempt == attempt && sd->done == NO_STATE && !sd->usable);
		}
		if (!dead)
			continue;
		std::set<int> &counted = dead_starts[s][q];
		const std::map<int32_t, std::set<int>> h = holders_of(q, v);
		if (auto f = h.find(s); f != h.end())
			counted.insert(f->second.begin(), f->second.end());
		char buf[160];
		snprintf(buf, sizeof(buf), "client %d: request %u: the start, step %d, is at a dead end on shard %d (%zu holders said it)",
			 id, req_id, s, q, counted.size());
		io.log(buf);
	}
}

// C5 (dead_ends): a node it told holders of its shard's checkpoints (C2) says, in a record that answers that poll
// or a later one, in this attempt and ready on that shard, that its state is not usable and that it pulls none:
// every holder it knows of each step farther than its state has said it has not (C6). Each such step is
// remembered with the holders told
void ClientProtocol::dead_ends_seen(const View &v)
{
	for (auto it = listed.begin(); it != listed.end();) {
		const int n = it->first;
		const Listed &l = it->second;
		auto f = v.find(n);
		if (l.attempt != attempt || f == v.end()) {
			it = listed.erase(it);
			continue;
		}
		const Record &r = f->second->rec;
		const Said *sd = said(r, req_id);
		if (seen[n].poll < l.poll || !sd || sd->attempt != attempt || r.shard != l.shard || !r.ready || sd->usable ||
		    sd->getting) {
			++it;
			continue;
		}
		for (const auto &[c, hs] : l.holders) {
			if (sd->done != NO_STATE && c <= sd->done)
				continue;
			std::set<int> &d = dead_ends[{ l.shard, c }];
			d.insert(hs.begin(), hs.end());
			char buf[200];
			snprintf(buf, sizeof(buf), "client %d: request %u: shard %d's checkpoint at step %d is at a dead end for node %d (%zu holders told)",
				 id, req_id, l.shard, c, n, hs.size());
			io.log(buf);
		}
		it = listed.erase(it);
	}
}

// the request's attempt goes up by one, from `start` (C5: the attempt carries it)
void ClientProtocol::recompute(const std::vector<int> &shards, int32_t start)
{
	attempt = make_attempt(attempt_count(attempt) + 1, start);
	common = below = tok_top = start;	// C3: the common checkpoint and the level below belong to an attempt
						// (start is never below the greatest level below told)
	counts.recomputations.push_back(Recomputation{ now, shards, attempt });
	std::string list;
	for (size_t i = 0; i < shards.size() && i < 8; i++)
		list += " " + std::to_string(shards[i]);
	char buf[220];
	snprintf(buf, sizeof(buf), "client %d: request %u is recomputed, attempt %llu from step %d: no usable state on shard%s%s",
		 id, req_id, (unsigned long long)attempt_count(attempt), start, list.c_str(), shards.size() > 8 ? " ..." : "");
	io.log(buf);
	hand_in();
}

// R7: the next poll, with the common checkpoint and the level below (C3), and C6's bound (the last stage's step in
// this attempt it knows); to a node whose record in the view has no usable state of the request in this attempt,
// the holders of its shard's checkpoints (C2: holders_give). Once it has every token, it says so (POLL_DONE): the
// nodes keep nothing of the request but its tokens (the evidence that the state is no longer needed comes
// from the one who needed it, as for the checkpoints: C4). ask_neighbours: each node is asked of the nodes the
// client has not heard of for two poll periods that are its neighbours (on shards next to its own, as the client
// last knew them), those not gone first, then those heard of last the longest ago; at most 64 in a poll
void ClientProtocol::poll()
{
	const uint32_t latest = poll_no;
	poll_no++;
	polled[poll_no % POLLS_KEPT] = now;
	const bool say_done = done() && !simulation.hold_done;
	if (say_done && !done_poll)
		done_poll = poll_no;
	// backoff_max: a node gone is polled, and asked of, every 2, 4, 8 ... periods up to backoff_max (0: every
	// period), the first time in the period it is taken to be gone; every period again once anyone hears of it;
	// and in every poll while a pending decision rests on whether it is there (probe_now)
	std::vector<char> due(lay.N, 1);
	for (int n = 0; n < lay.N; n++) {
		if (!gone(n) || set.backoff_max <= 0) {
			poll_gap[n] = 1;
		} else {
			if (poll_gap[n] < 2) {
				poll_gap[n] = 2;
				poll_due[n] = poll_no;
			}
			due[n] = poll_no >= poll_due[n];
			if (due[n]) {
				poll_due[n] = poll_no + poll_gap[n];
				poll_gap[n] = std::min<uint32_t>(2 * poll_gap[n], (uint32_t)std::max(set.backoff_max, 2));
			}
			due[n] = due[n] || probe_now[n];
		}
		if (due[n])
			last_probe[n] = poll_no;
	}
	std::vector<int> asked;
	if (set.ask_neighbours && !say_done) {
		const uint64_t P2 = 2 * ms_ns(set.poll_ms);
		auto last = [&](int n) { return std::max(contacts[n].heard, heard_by_neighbours[n]); };
		for (int n = 0; n < lay.N; n++)
			if (due[n] && now - std::max(contacts[n].heard, t0) > P2)
				asked.push_back(n);
		std::stable_sort(asked.begin(), asked.end(),
				 [&](int a, int b) { return std::make_pair(gone(a), last(a)) < std::make_pair(gone(b), last(b)); });
	}
	View v;
	int32_t last = -1;
	if (!say_done) {
		v = view();
		last = last_step(v);
	}
	const int32_t s = attempt_start(attempt);
	for (int n = 0; n < lay.N; n++) {
		if (!due[n])
			continue;
		Msg m = msg(K_POLL);
		m.h.step = poll_no;
		m.h.pos = common;
		m.h.aux = set.two_levels ? below : common;
		m.h.aux2 = (uint32_t)(last + 1);
		if (say_done)
			m.h.flags = POLL_DONE;
		PollData p;
		for (int x : asked)
			if (x != n && p.about.size() < 64 && lay.neighbours(shard_of[n], shard_of[x]))
				p.about.push_back(x);
		auto f = v.find(n);
		if (set.holders_give && f != v.end() && f->second->rec.shard >= 0 && f->second->rec.shard < lay.S) {
			const int q = f->second->rec.shard;
			const Said *sd = said(f->second->rec, req_id);
			const bool in = sd && sd->attempt == attempt;
			if (!in || !sd->usable) {
				const int32_t lo = in && sd->done != NO_STATE ? std::max(s, sd->done + 1) : s;
				p.holders = holders_for(q, lo, n, v, latest);
				if (!p.holders.empty()) {
					Listed &l = listed[n];
					l = Listed{ poll_no, attempt, q, {} };
					for (const auto &[c, x] : p.holders)
						l.holders[c].insert(x);
				}
			}
		}
		if (!p.about.empty() || !p.holders.empty())
			m.data = pack_poll(p);
		ask_to(n, std::move(m));
	}
}

bool ClientProtocol::told_done() const
{
	if (!done_poll)
		return false;
	for (int n = 0; n < lay.N; n++)
		if (!gone(n) && seen[n].poll < done_poll)
			return false;
	return true;
}
