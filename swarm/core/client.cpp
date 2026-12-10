#include "swarm/core/client.h"

#include <algorithm>
#include <cstdio>

static const Said *said(const Record &r, uint32_t conv)
{
	for (const Said &s : r.convs)
		if (s.conv == conv)
			return &s;
	return nullptr;
}

Client::Client(const Layout &l, Net &io_, int id_, uint32_t conv_, std::vector<int32_t> prompt, int n_gen,
	       std::vector<int32_t> have)
	: lay(l), set(l.set), io(io_), id(id_), conv(conv_)
{
	req.prompt = std::move(prompt);
	req.n_gen = n_gen;
	req.seg_len = set.seg_len;
	M = Division((int)req.prompt.size(), req.seg_len).M();
	out = std::move(have);
	for (size_t t = 0; t < out.size(); t++)
		toks[(int)t] = out[t];
	stat.resize(lay.N);
	heard.assign(lay.N, 0);
	direct.assign(lay.N, 0);
	relayed.assign(lay.N, 0);
	seat_of.resize(lay.N);
	for (int n = 0; n < lay.N; n++)	// at first the client knows the layout: every node's home seat
		seat_of[n] = lay.home(n);
}

Msg Client::msg(Kind k) const
{
	Msg m = make_msg((uint16_t)k, conv, 0, 0, 0);
	m.h.round = round;
	m.h.src = id;
	m.h.from = -1;
	return m;
}

// a question to node n: directly, and through a few nodes heard lately when relay_due says so (the
// relay layer, relay.cpp; M47 as for the nodes)
void Client::ask_to(int n, Msg &&m)
{
	const uint64_t last = set.relay_direct ? direct[n] : heard[n];
	if (relay_due(lay, now, last ? last : t0, !gone(n), relayed[n])) {
		std::vector<int> near;
		for (int x = 0; x < lay.N; x++)
			if (x != n && heard[x] && !gone(x))
				near.push_back(x);
		for (int r : pick_relays(std::move(near), set.relays, rng)) {
			Msg w = msg(K_RELAY);
			w.h.pos = n;
			w.data = pack_inner(m);
			io.datagram(r, std::move(w));
		}
	}
	io.datagram(n, std::move(m));
}

void Client::answer(int n, Msg &&m, bool reliable)
{
	if (via >= 0 && via != n && set.relay) {
		Msg w = msg(K_RELAY);
		w.h.pos = n;
		w.data = pack_inner(m);
		m = std::move(w);
		n = via;
	}
	if (reliable)
		io.send(n, std::move(m));
	else
		io.datagram(n, std::move(m));
}

void Client::start(uint64_t t)
{
	if (!fits()) {
		io.log("client " + std::to_string(id) + ": conversation " + std::to_string(conv) + " does not fit in the nodes' " +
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
	t_poll = now - lay.ns(set.ask_ms);	// the first asking at once
}

// R8: the request to the nodes of group 0, with the tokens the client has. Only a hint: a node of
// group 0 that lacks the request asks for it.
void Client::hand_in()
{
	Request r = req;
	r.have = out;
	for (int n = 0; n < lay.N; n++)
		if (seat_of[n] >= 0 && lay.first_group(seat_of[n])) {
			Msg m = msg(K_REQUEST);
			m.data = pack_request(r);
			io.send(n, std::move(m));
		}
}

void Client::tick(uint64_t t)
{
	now = t;
	if (on && now - t_poll >= lay.ns(set.ask_ms)) {
		t_poll = now;
		period();
	}
}

// the tokens it lacks, by name: from the nodes of group 0, and the next two from the last group's
void Client::want()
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
		const int q = seat_of[n];
		if (q < 0 || !(lay.first_group(q) || lay.last_group(q)))
			continue;
		Msg m = msg(K_ASK);
		m.data = pack_names(lay.first_group(q) ? names : two);
		ask_to(n, std::move(m));
	}
}

void Client::message(uint64_t t, Msg &&m)
{
	now = t;
	const int src = m.h.src;
	if (!on || src < 0 || src >= lay.N)
		return;
	heard[src] = now;
	if (via < 0)
		direct[src] = now;
	if (m.h.type == K_RELAY) {	// an answer passed on
		Msg inner;
		if (m.h.pos != id || !unpack_inner(m.data, inner) || inner.h.type == K_RELAY)
			return;
		via = src;
		message(t, std::move(inner));
		via = -1;
		return;
	}
	if (m.h.type != K_RECORD && m.h.seq != conv)	// a record is of every conversation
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
			seat_of[src] = rec.seat;
			stat[src] = Stat{ std::move(rec), now, m.h.step };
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
				snprintf(buf, sizeof(buf), "client %d: WRONG: conversation %u token %d: %d from node %d, had %d", id, conv,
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
			snprintf(buf, sizeof(buf), "client %d: conversation %u token %zu (from node %d)", id, conv, out.size() - 1, src);
			io.log(buf);
		}
		// a later token came before an earlier one: that one's push was lost
		if (!done() && now - t_want > lay.ns(set.trip_ms) && toks.rbegin()->first > (int)out.size())
			want();
		return;
	}
	case K_ASK: {		// a node of group 0 asks: the request, a token the client has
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

// once every ask period: what the answers to the last asking say, the two decisions, the next asking
void Client::period()
{
	const uint64_t P = lay.ns(set.ask_ms);
	std::map<int, const Stat *> fresh;
	for (int n = 0; n < lay.N; n++)
		if (stat[n].t && stat[n].poll == poll_no && stat[n].poll >= from_poll)
			fresh[n] = &stat[n];
	// another client has started a new round: follow it; the next asking's answers will count
	uint64_t top = 0;
	for (const auto &[n, s] : fresh)
		if (const Said *sd = said(s->rec, conv))
			top = std::max(top, sd->round);
	if (top > round) {
		char buf[120];
		snprintf(buf, sizeof(buf), "client %d: conversation %u: follows round %llu", id, conv, (unsigned long long)round_count(top));
		io.log(buf);
		round = top;
		from_poll = poll_no + 1;
		fresh.clear();
	}
	if (!fresh.empty()) {
		for (auto it = sent.begin(); it != sent.end();) {
			auto f = fresh.find(it->first);
			if (now - it->second.second > 3 * P || (f != fresh.end() && f->second->rec.ver != it->second.first))
				it = sent.erase(it);
			else
				++it;
		}
		for (const auto &[n, x] : sent)	// assigned and not yet seen to have moved: left out of the picture
			fresh.erase(n);
		for (auto it = copying.begin(); it != copying.end();) {
			auto f = fresh.find(it->first);
			const bool over = gone(it->first) ||
					  (f != fresh.end() && (f->second->rec.ready || f->second->rec.seat != it->second.first));
			it = over ? copying.erase(it) : std::next(it);
		}
		std::vector<std::vector<int>> ready(lay.S), loading(lay.S);
		std::map<uint32_t, uint64_t> rounds;
		for (const auto &[n, s] : fresh) {
			if (s->rec.seat < 0 || s->rec.seat >= lay.S)
				continue;
			(s->rec.ready ? ready : loading)[s->rec.seat].push_back(n);
			for (const Said &sd : s->rec.convs)
				rounds[sd.conv] = std::max(rounds[sd.conv], sd.round);
		}
		rounds[conv] = round;
		// M45: the common save, by the saves the nodes heard from hold; told to the nodes, which drop
		// the older ones. A start-over starts from it. M48: the one told is this round's; none older
		// than the greatest ever told is started from or told (those saves may be gone).
		int32_t now_common = -1;
		if (set.save_every > 0) {
			std::vector<std::set<int32_t>> at(lay.S);
			for (const auto &[n, s] : fresh)
				for (const SaveSaid &v : s->rec.saves)
					if (v.conv == conv && v.seat >= 0 && v.seat < lay.S)
						at[v.seat].insert(v.step);
			for (int32_t st : at[0]) {
				bool all = true;
				for (int q = 1; q < lay.S && all; q++)
					all = at[q].count(st) != 0;
				if (all)
					now_common = std::max(now_common, st);
			}
		}
		const int32_t start = now_common >= told ? now_common : -1;
		if (now_common > common && now_common >= told)
			told = std::max(told, common = now_common);
		// A conversation's round: on each seat the nodes whose record says their state is usable.
		std::map<uint32_t, std::vector<std::vector<int>>> goods;
		for (const auto &[k, rho] : rounds) {
			std::vector<std::vector<int>> &g = goods[k];
			g.resize(lay.S);
			for (int q = 0; q < lay.S; q++) {
				for (int n : ready[q]) {
					const Said *sd = said(fresh[n]->rec, k);
					if (sd && sd->round == rho && sd->usable)
						g[q].push_back(n);
				}
			}
		}
		// R9: fill
		for (int q = 0; q < lay.S; q++) {
			auto pd = pend.find(q);
			if (!ready[q].empty() || !loading[q].empty() || (pd != pend.end() && now - pd->second < 3 * P))
				continue;
			bool someone = false;
			for (int n = 0; n < lay.N; n++)
				someone = someone || (seat_of[n] == q && !gone(n));
			if (someone)
				continue;
			// who can go: on each seat, not the node that stays for any conversation (with no
			// conversation there: not the lowest-numbered node), nor one that just refused. The node
			// that stays for a conversation is the good one farthest on, the lowest-numbered of those
			// as far: a state farther on along the same chain is all that the others could become.
			std::vector<int> cand;
			std::map<int, std::vector<Keep>> keep_of;
			for (int qq = 0; qq < lay.S; qq++) {
				std::set<int> stay;
				std::vector<Keep> kp;
				for (const auto &[k, g] : goods)
					if (!g[qq].empty()) {
						int lo = -1;
						int32_t far = NO_STATE;
						for (int n : g[qq]) {
							const int32_t d = said(fresh[n]->rec, k)->done;
							if (lo < 0 || (set.keep_far && d > far) || ((!set.keep_far || d == far) && n < lo)) {
								lo = n;
								far = d;
							}
						}
						stay.insert(lo);
						kp.push_back(Keep{ k, lo, rounds[k], far });
					}
				if (stay.empty()) {
					int lo = -1;
					for (int n : ready[qq])
						lo = lo < 0 ? n : std::min(lo, n);
					if (lo < 0)
						for (int n : loading[qq])
							lo = lo < 0 ? n : std::min(lo, n);
					stay.insert(lo);
				}
				for (const auto *v : { &ready[qq], &loading[qq] })
					for (int n : *v) {
						auto rf = refused.find(n);
						if ((drill.blind || !stay.count(n)) && (rf == refused.end() || now - rf->second > 5 * P)) {
							cand.push_back(n);
							keep_of[n] = kp;
						}
					}
			}
			auto stores = [&](int n) {
				const auto &s = fresh[n]->rec.stores;
				return std::find(s.begin(), s.end(), q) != s.end();
			};
			std::sort(cand.begin(), cand.end(), [&](int a, int b) {
				return std::make_pair(!stores(a), a) < std::make_pair(!stores(b), b);
			});
			if (cand.empty())
				continue;
			const int x = cand[0];
			// The share copied from a node that stores it: a ready one before one that is moving itself
			// (its record says it is reading a share: it may be given up, and it is busy), of those the
			// one this client has the fewest copies going from (a source's link and storage are shared
			// by its copies: two from one took twice as long, M52), then the lowest-numbered.
			int from = -1;
			std::pair<bool, int> best;
			if (!stores(x)) {
				std::map<int, int> going;
				for (const auto &[n, a] : copying)
					going[a.second]++;
				for (const auto &[n, s] : fresh) {
					const std::pair<bool, int> k = { !s->rec.ready, going[n] };
					if (n != x && stores(n) && (from < 0 || k < best)) {
						from = n;
						best = k;
					}
				}
				if (from < 0)
					continue;
				copying[x] = { q, from };
			}
			for (int qq = 0; qq < lay.S; qq++) {
				std::erase(ready[qq], x);
				std::erase(loading[qq], x);
				for (auto &[k, g] : goods)
					std::erase(g[qq], x);
			}
			pend[q] = now;
			sent[x] = { fresh[x]->rec.ver, now };
			assigns++;
			char buf[160];
			snprintf(buf, sizeof(buf), "client %d: seat %d has no node: assigns node %d (on seat %d)", id, q, x,
				 fresh[x]->rec.seat);
			std::string line = buf;
			if (from >= 0)
				line += ", its share from node " + std::to_string(from);
			for (int n = 0; n < lay.N; n++)		// the seat's nodes it last knew: last heard, directly
				if (seat_of[n] == q) {
					snprintf(buf, sizeof(buf), "; node %d heard %.1f s ago, directly %.1f", n,
						 heard[n] ? (now - heard[n]) / 1e9 : -1.0, direct[n] ? (now - direct[n]) / 1e9 : -1.0);
					line += buf;
				}
			io.log(line);
			Msg m = msg(K_ASSIGN);
			m.h.to = q;
			m.h.gen = fresh[x]->rec.ver;
			m.h.pos = from;
			m.data = pack_keep(keep_of[x]);
			ask_to(x, std::move(m));
		}
		// R10: start over
		// Every seat has a ready node: by each node's newest record while the node is there. Not by
		// the latest asking's answers alone: this is the one judgement over all the seats at once,
		// and with answers lost now and then the chance that every seat answers within the same
		// period falls exponentially with their number (M40). Being ready changes
		// only when a node is assigned (this client's own assignments are left out below), restarts
		// or is gone, and the last two are what gone_ms judges.
		bool all = true;
		for (int q = 0; q < lay.S && all; q++) {
			bool has = !ready[q].empty();
			for (int n = 0; n < lay.N && !has; n++)
				has = seat_of[n] == q && stat[n].t && stat[n].rec.ready && !gone(n) && !sent.count(n);
			all = has;
		}
		if (all) {
			const std::vector<std::vector<int>> &good = goods[conv];
			// a node that has this round and whose state is not good
			auto lack = [&](int n) {
				auto f = fresh.find(n);
				if (f == fresh.end())
					return false;
				const Said *sd = said(f->second->rec, conv);
				const int q = f->second->rec.seat;
				return sd && sd->round == round && q >= 0 && std::find(good[q].begin(), good[q].end(), n) == good[q].end();
			};
			std::vector<int> broken;
			for (int q = 0; q < lay.S; q++) {
				bool is = good[q].empty();
				for (int n : ready[q])
					is = is && lack(n);
				for (int n = 0; n < lay.N && is; n++)
					if (seat_of[n] == q)
						is = gone(n) || lack(n);
				if (drill.blind)
					for (int n : ready[q])
						is = is || lack(n);
				if (is)
					broken.push_back(q);
			}
			if (!broken.empty() && !drill.no_startover && !done() && (drill.blind || now - tok_last >= P) &&
			    (!drill.on_startover || drill.on_startover(broken))) {
				round = make_round(round_count(round) + 1, start);
				common = start;		// M48: the common save belongs to a round
				from_poll = poll_no + 1;
				startovers.push_back(StartOver{ now, broken, round });
				std::string seats;
				for (size_t i = 0; i < broken.size() && i < 8; i++)
					seats += " " + std::to_string(broken[i]);
				char buf[220];
				snprintf(buf, sizeof(buf), "client %d: conversation %u starts over, round %llu from step %d: no usable state on seat%s%s",
					 id, conv, (unsigned long long)round_count(round), start, seats.c_str(), broken.size() > 8 ? " ..." : "");
				io.log(buf);
				hand_in();
			}
		}
	}
	// R7: the next asking
	poll_no++;
	for (int n = 0; n < lay.N; n++) {
		Msg m = msg(K_POLL);
		m.h.step = poll_no;
		m.h.pos = common;
		ask_to(n, std::move(m));
	}
	if (!done())
		want();
}
