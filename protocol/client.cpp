#include "protocol/client.h"

#include <algorithm>
#include <cstdio>
#include <tuple>

static const Said *said(const Record &r, uint32_t req_id)
{
	for (const Said &s : r.requests)
		if (s.req_id == req_id)
			return &s;
	return nullptr;
}

ClientProtocol::ClientProtocol(const Layout &l, Net &io_, int id_, uint32_t req_id_, std::vector<int32_t> prompt, int n_gen,
	       std::vector<int32_t> have)
	: lay(l), set(l.set), io(io_), id(id_), req_id(req_id_)
{
	req.prompt = std::move(prompt);
	req.n_gen = n_gen;
	req.chunk_len = set.chunk_len;
	M = Division((int)req.prompt.size(), req.chunk_len).M();
	out = std::move(have);
	for (size_t t = 0; t < out.size(); t++)
		toks[(int)t] = out[t];
	poll_answers.resize(lay.N);
	heard.assign(lay.N, 0);
	direct.assign(lay.N, 0);
	unheard.assign(lay.N, 0);
	relayed.assign(lay.N, 0);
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

// a question to node n: directly, and through a few nodes heard lately when relay_due says so (the
// relay feature, relay.cpp; M47 and P8 as for the nodes)
void ClientProtocol::ask_to(int n, Msg &&m)
{
	if (relay_due(lay, now, heard[n], direct[n], unheard[n], t0, !gone(n), relayed[n]))
		through_others(n, m, false);
	send(n, std::move(m), false);
}

// m to node n through a few nodes heard lately
void ClientProtocol::through_others(int n, const Msg &m, bool reliable)
{
	std::vector<int> near;
	for (int x = 0; x < lay.N; x++)
		if (x != n && heard[x] && !gone(x))
			near.push_back(x);
	for (int r : pick_relays(std::move(near), set.relays, rng))
		send(r, relay_wrap(msg(K_RELAY), n, m), reliable);
}

// the way the question came; one that came directly also through others when relay_due says so (P8, as a node's)
void ClientProtocol::answer(int n, Msg &&m, bool reliable)
{
	if (via >= 0 && via != n && set.relay) {
		m = relay_wrap(msg(K_RELAY), n, m);
		n = via;
	} else if (set.relay_heard && relay_due(lay, now, heard[n], direct[n], unheard[n], t0, !gone(n), relayed[n]))
		through_others(n, m, reliable);
	send(n, std::move(m), reliable);
}

// any message to node n, directly (P8: until n says it heard this client, ask_to counts from the first). It
// says whether this client hears n, as a node's does (NodeProtocol::to): n asks this client through others too
// when it does not.
void ClientProtocol::send(int n, Msg &&m, bool reliable)
{
	if (!unheard[n])
		unheard[n] = now;
	const bool hears = direct[n] && now - direct[n] <= 2 * lay.ns(set.poll_ms);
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
	t_poll = now - lay.ns(set.poll_ms);	// the first poll at once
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
	if (on && now - t_poll >= lay.ns(set.poll_ms)) {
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
	heard[src] = now;
	if (via < 0)
		direct[src] = now;
	if (via < 0 && heard_you)
		unheard[src] = 0;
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
		if (m.h.flags == REC_REFUSE) {
			sent.erase(src);
			pend.erase(m.h.to);
			refused[src] = now;
		} else if (m.h.flags == REC_POLL) {
			shard_of[src] = rec.shard;
			poll_answers[src] = PollAnswer{ std::move(rec), now, m.h.step };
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
		// P3: with every token it says so at once, not at the next period (unless held: the simulation's)
		if (done() && !done_poll && !simulation.hold_done)
			poll();
		// a later token came before an earlier one: that one's push was lost
		if (!done() && now - t_want > lay.ns(set.trip_ms) && toks.rbegin()->first > (int)out.size())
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

// once every poll period: what the answers to the last poll say, the two decisions, the next poll
void ClientProtocol::period()
{
	Answers fresh = latest();
	// another client has started a new attempt: follow it; the next poll's answers will count
	const uint64_t top = greatest_attempt(fresh);
	if (top > attempt) {
		follow(top);
		fresh.clear();
	}
	if (!fresh.empty()) {
		refresh(fresh);
		Picture pic = picture(fresh);
		// C3: the common checkpoint, by the checkpoints the nodes heard from hold; told to the nodes, which drop
		// the older ones. C5: a recomputation starts from it, or from the empty state
		const int32_t now_common = common_checkpoint(fresh);
		const int32_t start = recompute_from(now_common);
		common = common_to_tell(now_common);
		told = std::max(told, common);
		assign(fresh, pic);
		// R10: recompute
		// Every shard has a ready node: by each node's newest record while the node is there. Not by
		// the latest poll's answers alone: this is the one judgement over all the shards at once,
		// and with answers lost now and then the chance that every shard answers within the same
		// period falls exponentially with their number (M40). Being ready changes
		// only when a node is assigned (this client's own assignments are left out), restarts
		// or is gone, and the last two are what gone_ms judges.
		if (all_ready(pic)) {
			const std::vector<int> shards = broken(fresh, pic);
			if (!shards.empty() && !simulation.no_recompute && !done() &&
			    (simulation.blind || now - tok_last >= lay.ns(set.poll_ms)) &&
			    (!simulation.on_recompute || simulation.on_recompute(shards)))
				recompute(shards, start);
		}
	}
	poll();
	if (!done())
		want();
}

// the answers to the latest poll that count
ClientProtocol::Answers ClientProtocol::latest() const
{
	Answers fresh;
	for (int n = 0; n < lay.N; n++)
		if (poll_answers[n].t && poll_answers[n].poll == poll_no && poll_answers[n].poll >= from_poll)
			fresh[n] = &poll_answers[n];
	return fresh;
}

// the greatest attempt of the request the answers tell of (0: none)
uint64_t ClientProtocol::greatest_attempt(const Answers &fresh) const
{
	uint64_t top = 0;
	for (const auto &[n, s] : fresh)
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
	// C3, M48: the common checkpoint belongs to an attempt: the one told in this attempt's polls is its start
	// (one above it would have the nodes drop the checkpoint the attempt starts from); the greatest ever
	// told rises with it
	common = attempt_start(top);
	told = std::max(told, common);
	from_poll = poll_no + 1;
}

// What it sent and the fetches it started, by the answers. An assignment is over once the node's record
// has another version, or three periods on; a node assigned and not yet seen to have moved is left out of
// the picture. A fetch is over when its node is ready, on another shard, or gone.
void ClientProtocol::refresh(Answers &fresh)
{
	const uint64_t P = lay.ns(set.poll_ms);
	for (auto it = sent.begin(); it != sent.end();) {
		auto f = fresh.find(it->first);
		if (now - it->second.second > 3 * P || (f != fresh.end() && f->second->rec.version != it->second.first))
			it = sent.erase(it);
		else
			++it;
	}
	for (const auto &[n, x] : sent)
		fresh.erase(n);
	for (auto it = fetching.begin(); it != fetching.end();) {
		auto f = fresh.find(it->first);
		const bool over = gone(it->first) ||
				  (f != fresh.end() && (f->second->rec.ready || f->second->rec.shard != it->second.first));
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

// the shards' nodes by the answers, and the requests' attempts; a request's attempt: on each shard the
// nodes whose record says their state is usable
ClientProtocol::Picture ClientProtocol::picture(const Answers &fresh) const
{
	Picture pic;
	pic.ready.resize(lay.S);
	pic.loading.resize(lay.S);
	for (const auto &[n, s] : fresh) {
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
				const Said *sd = said(fresh.at(n)->rec, k);
				if (sd && sd->attempt == rho && sd->usable)
					g[q].push_back(n);
			}
		}
	}
	return pic;
}

// C3 (M45): the greatest step every shard has a checkpoint of on a node that answered the latest poll (-1: none).
// P1: only on a giver of the shard (D2, Layout::gives_checkpoint): one on the shard, or storing it by the layout.
// One that left the shard may still say it has one; counted, the recomputation from it would find it at a dead
// end, and so would the next.
int32_t ClientProtocol::common_checkpoint(const Answers &fresh) const
{
	int32_t now_common = -1;
	if (set.checkpoint_every <= 0)
		return now_common;
	std::vector<std::set<int32_t>> at(lay.S);
	for (const auto &[n, s] : fresh)
		for (const CheckpointSaid &v : s->rec.checkpoints)
			if (v.req_id == req_id && v.shard >= 0 && v.shard < lay.S && lay.gives_checkpoint(n, s->rec.shard, v.shard))
				at[v.shard].insert(v.step);
	for (int32_t st : at[0]) {
		bool all = true;
		for (int q = 1; q < lay.S && all; q++)
			all = at[q].count(st) != 0;
		if (all)
			now_common = std::max(now_common, st);
	}
	return now_common;
}

// C3 (M48): the common checkpoint told from now on in this attempt, the answers making `made`: it only rises, and
// none older than the greatest ever told is told
int32_t ClientProtocol::common_to_tell(int32_t made) const
{
	return made > common && made >= told ? made : common;
}

// C5: the step a recomputation starts from, the answers making the common checkpoint `made`: that one, or the empty
// state (-1) when it is older than the greatest ever told (those checkpoints may be gone)
int32_t ClientProtocol::recompute_from(int32_t made) const
{
	return made >= told ? made : -1;
}

static bool stores(const Record &r, int q)
{
	return std::find(r.stores.begin(), r.stores.end(), q) != r.stores.end();
}

// a node's access switch, by the layout (-1: none given)
static int switch_of(const Layout &lay, int n)
{
	return n >= 0 && n < (int)lay.leaf.size() ? lay.leaf[n] : -1;
}

// R9: shard q has no node: none ready on it or loading it by the answers, none assigned it lately, and
// every node last known on it not there
bool ClientProtocol::without_node(int q, const Picture &pic) const
{
	auto pd = pend.find(q);
	if (!pic.ready[q].empty() || !pic.loading[q].empty() || (pd != pend.end() && now - pd->second < 3 * lay.ns(set.poll_ms)))
		return false;
	for (int n = 0; n < lay.N; n++)
		if (shard_of[n] == q && !gone(n))
			return false;
	return true;
}

// R9: who can go to shard q, those that store it first, then those under the access switch that has most
// of q's stage, then by number: on each shard, not the node that stays for any request (with no request
// there: not the lowest-numbered node), nor one that just refused. The node that stays for a request is
// the good one farthest on, the lowest-numbered of those as far: a state farther on along the same chain
// is all that the others could become.
std::vector<ClientProtocol::Move> ClientProtocol::movable(int q, const Answers &fresh, const Picture &pic) const
{
	std::vector<Move> out;
	for (int qq = 0; qq < lay.S; qq++) {
		std::set<int> stay;
		std::vector<Keep> kp;
		for (const auto &[k, g] : pic.goods)
			if (!g[qq].empty()) {
				int lo = -1;
				int32_t far = NO_STATE;
				for (int n : g[qq]) {
					const int32_t d = said(fresh.at(n)->rec, k)->done;
					if (lo < 0 || (set.keep_far && d > far) || ((!set.keep_far || d == far) && n < lo)) {
						lo = n;
						far = d;
					}
				}
				stay.insert(lo);
				kp.push_back(Keep{ k, lo, pic.attempts.at(k), far });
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
		for (const auto *v : { &pic.ready[qq], &pic.loading[qq] })
			for (int n : *v) {
				auto rf = refused.find(n);
				if ((simulation.blind || !stay.count(n)) && (rf == refused.end() || now - rf->second > 5 * lay.ns(set.poll_ms)))
					out.push_back(Move{ n, kp });
			}
	}
	// The nodes of q's stage are those the picture has on its shards, ready or loading (a node assigned
	// in this period is left out of the picture), by switch. A node of the stage under another switch
	// than the node that takes q over gets each partial sum from it, and it gets theirs, as a copy of its
	// own: the switches do not route multicast. With one switch, or none given, no node is under another.
	std::map<int, int> under;
	int on_stage = 0;
	for (int r = 0; r < lay.P; r++) {
		const int qq = lay.shard(lay.stage(q), r);
		for (const auto *v : { &pic.ready[qq], &pic.loading[qq] })
			for (int n : *v) {
				under[switch_of(lay, n)]++;
				on_stage++;
			}
	}
	auto key = [&](int x) {
		auto u = under.find(switch_of(lay, x));
		return std::make_tuple(!stores(fresh.at(x)->rec, q), on_stage - (u == under.end() ? 0 : u->second), x);
	};
	std::sort(out.begin(), out.end(), [&](const Move &a, const Move &b) { return key(a.node) < key(b.node); });
	return out;
}

// The node shard q is fetched from by node x, one that stores it (-1: none answered): a ready one before
// one that is moving itself (its record says it is loading a shard: it may be given up, and it is busy),
// of those the one this client has the fewest fetches going from (a source's link and storage are shared
// by its fetches: two from one took twice as long, M52), then one under x's access switch (the shard then
// does not cross the links between the switches), then the lowest-numbered.
int ClientProtocol::fetch_from(int x, int q, const Answers &fresh) const
{
	std::map<int, int> going;
	for (const auto &[n, a] : fetching)
		going[a.second]++;
	int from = -1;
	std::tuple<bool, int, bool> best;
	for (const auto &[n, s] : fresh) {
		const std::tuple<bool, int, bool> k = { !s->rec.ready, going[n], switch_of(lay, n) != switch_of(lay, x) };
		if (n != x && stores(s->rec, q) && (from < 0 || k < best)) {
			from = n;
			best = k;
		}
	}
	return from;
}

// R9: assign, a node to each shard without one
void ClientProtocol::assign(const Answers &fresh, Picture &pic)
{
	for (int q = 0; q < lay.S; q++) {
		if (!without_node(q, pic))
			continue;
		std::vector<Move> moves = movable(q, fresh, pic);
		if (moves.empty())
			continue;
		const int x = moves[0].node;
		const Record &rec = fresh.at(x)->rec;
		int from = -1;
		if (!stores(rec, q)) {
			from = fetch_from(x, q, fresh);
			if (from < 0)
				continue;
			fetching[x] = { q, from };
		}
		pic.without(x);
		pend[q] = now;
		sent[x] = { rec.version, now };
		counts.assigns++;
		char buf[160];
		snprintf(buf, sizeof(buf), "client %d: shard %d has no node: assigns node %d (on shard %d)", id, q, x, rec.shard);
		std::string line = buf;
		if (from >= 0)
			line += ", fetched from node " + std::to_string(from);
		for (int n = 0; n < lay.N; n++)		// the shard's nodes it last knew: last heard, directly
			if (shard_of[n] == q) {
				snprintf(buf, sizeof(buf), "; node %d heard %.1f s ago, directly %.1f", n,
					 heard[n] ? (now - heard[n]) / 1e9 : -1.0, direct[n] ? (now - direct[n]) / 1e9 : -1.0);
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

// R10: every shard has a ready node, by each node's newest record while it is there, a node assigned by
// this client left out
bool ClientProtocol::all_ready(const Picture &pic) const
{
	for (int q = 0; q < lay.S; q++) {
		bool has = !pic.ready[q].empty();
		for (int n = 0; n < lay.N && !has; n++)
			has = shard_of[n] == q && poll_answers[n].t && poll_answers[n].rec.ready && !gone(n) && !sent.count(n);
		if (!has)
			return false;
	}
	return true;
}

// R10: the shards on which no node has a usable state of the request in this attempt, by the answers or
// the nodes' silence
std::vector<int> ClientProtocol::broken(const Answers &fresh, const Picture &pic) const
{
	const std::vector<std::vector<int>> &good = pic.goods.at(req_id);
	// a node that has this attempt and whose state is not good
	auto lack = [&](int n) {
		auto f = fresh.find(n);
		if (f == fresh.end())
			return false;
		const Said *sd = said(f->second->rec, req_id);
		const int q = f->second->rec.shard;
		return sd && sd->attempt == attempt && q >= 0 && std::find(good[q].begin(), good[q].end(), n) == good[q].end();
	};
	std::vector<int> out;
	for (int q = 0; q < lay.S; q++) {
		bool is = good[q].empty();
		for (int n : pic.ready[q])
			is = is && lack(n);
		for (int n = 0; n < lay.N && is; n++)
			if (shard_of[n] == q)
				is = gone(n) || lack(n);
		if (simulation.blind)
			for (int n : pic.ready[q])
				is = is || lack(n);
		if (is)
			out.push_back(q);
	}
	return out;
}

// the request's attempt goes up by one, from `start` (C5: the attempt carries it)
void ClientProtocol::recompute(const std::vector<int> &shards, int32_t start)
{
	attempt = make_attempt(attempt_count(attempt) + 1, start);
	common = start;		// C3, M48: the common checkpoint belongs to an attempt (start is never above told)
	from_poll = poll_no + 1;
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

// R7: the next poll, with the common checkpoint (C3). P3: once it has every token, it says so: the nodes keep
// nothing of the request but its tokens (the evidence that the state is no longer needed comes from the
// one who needed it, as for the checkpoints: C4)
void ClientProtocol::poll()
{
	poll_no++;
	const bool say_done = done() && !simulation.hold_done;
	if (say_done && !done_poll)
		done_poll = poll_no;
	for (int n = 0; n < lay.N; n++) {
		Msg m = msg(K_POLL);
		m.h.step = poll_no;
		m.h.pos = common;
		if (say_done)
			m.h.flags = POLL_DONE;
		ask_to(n, std::move(m));
	}
}

bool ClientProtocol::told_done() const
{
	if (!done_poll)
		return false;
	for (int n = 0; n < lay.N; n++)
		if (!gone(n) && !(poll_answers[n].t && poll_answers[n].poll >= done_poll))
			return false;
	return true;
}
