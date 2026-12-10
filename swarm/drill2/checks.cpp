// The drill's omniscient side: a conversation computed in one place (the reference), the checks at
// a run's end, and where a run that did not finish waits.
#include <algorithm>
#include <cstdio>

#include "swarm/drill2/world.h"

// the conversation as one machine holding every seat would compute it (model.h)
Reference World::reference(uint32_t conv, const std::vector<int32_t> &prompt, int n_gen) const
{
	Reference r;
	r.prompt = prompt;
	r.n_gen = n_gen;
	r.div = Division((int)prompt.size(), lay.set.seg_len);
	const int M = r.div.M(), last = M + n_gen - 2;
	const int regular = lay.P < 2 ? 0 : fc.syncs;
	std::vector<uint64_t> st(lay.S);
	for (int q = 0; q < lay.S; q++)
		st[q] = model::state0(q, conv);
	for (int i = 0; i <= last; i++) {
		const int pos = r.div.pos(i), T = r.div.T(i);
		std::vector<int32_t> toks;
		if (i < M)
			toks.assign(prompt.begin() + pos, prompt.begin() + pos + T);
		else
			toks = { r.tokens.back() };
		uint64_t hd = 0;
		for (int g = 0; g < lay.G; g++) {
			uint64_t acc = model::input(pos, toks, hd);
			if (lay.P < 2)
				acc = mix64(acc, st[lay.seat(g, 0)]);
			for (int j = 0; j < regular; j++) {
				uint64_t s = 0;
				for (int k = 0; k < lay.P; k++)
					s = mix64(s, model::digest_of_bytes(model::part(st[lay.seat(g, k)], acc, j), fc.part_bytes * T));
				acc = mix64(acc, s);
			}
			if (g == lay.G - 1 && r.div.final(i)) {
				model::Best best{ NO_TOKEN, -1 };
				for (int k = 0; k < lay.P; k++) {
					const model::Best b = model::head(acc, k, lay.P, fc.vocab);
					if (b.logit > best.logit)
						best = b;
				}
				r.tokens.push_back(best.token);
			}
			for (int k = 0; k < lay.P; k++)
				st[lay.seat(g, k)] = model::next_state(st[lay.seat(g, k)], acc);
			hd = model::digest_of_bytes(model::hidden(acc), fc.hidden_bytes * T);
		}
		r.state.push_back(st);
	}
	return r;
}

std::vector<std::string> World::verify(bool caught_up) const
{
	std::vector<std::string> bad;
	char buf[900];
	for (size_t i = 0; i < wrong.size() && i < 5; i++)
		bad.push_back(wrong[i]);
	if (wrong.size() > 5)
		bad.push_back("... " + std::to_string(wrong.size()) + " lines logged WRONG");
	// every conversation: a client has all its tokens, the reference's; every client's are the reference's
	std::map<uint32_t, uint64_t> round;
	for (const auto &[k, ref] : refs) {
		const Client *best = nullptr;
		for (const Cl &cl : clients)
			if (cl.c && cl.c->conv == k) {
				round[k] = std::max(round[k], cl.c->round);
				if (!best || cl.c->out.size() > best->out.size())
					best = cl.c.get();
			}
		if (!best) {
			bad.push_back("conversation " + std::to_string(k) + ": no client started");
			continue;
		}
		if (!best->done()) {
			snprintf(buf, sizeof(buf), "conversation %u: %zu of %d tokens", k, best->out.size(), ref.n_gen);
			bad.push_back(buf);
		}
		// M47: every client's tokens, not only the one that has the most
		for (size_t i = 0; i < clients.size(); i++) {
			const Client *c = clients[i].c.get();
			if (!c || c->conv != k)
				continue;
			for (size_t t = 0; t < c->out.size(); t++)
				if (t >= ref.tokens.size() || c->out[t] != ref.tokens[t]) {
					snprintf(buf, sizeof(buf), "conversation %u: client %d's token %zu is %d, the reference's is %d", k,
						 lay.N + (int)i, t, c->out[t], t < ref.tokens.size() ? ref.tokens[t] : -1);
					bad.push_back(buf);
					break;
				}
		}
	}
	// every seat has a ready node
	std::vector<int> on(lay.S, 0);
	for (int n = 0; n < lay.N; n++) {
		const Node &nd = nodes[n];
		if (nd.inc && nd.power != Power::off && nd.core->ready)
			on[nd.core->seat]++;
	}
	for (int q = 0; q < lay.S; q++)
		if (!on[q])
			bad.push_back("seat " + std::to_string(q) + ": no ready node");
	if (!caught_up)
		return bad;
	// no start-over that was not needed; no assignment that took a seat's last usable state away
	for (const Verdict &v : verdicts)
		if (v.why == "should not") {
			snprintf(buf, sizeof(buf), "at %.3f client %d started conversation %u over for seat %d, whose nodes could go on",
				 v.t / 1e9, v.client, v.conv, v.seat);
			bad.push_back(buf);
		}
	for (const std::string &d : disagree)
		bad.push_back("the judges disagree: " + d);
	for (const std::string &d : mem_over)
		bad.push_back(d);
	for (const std::string &d : stalls)
		bad.push_back(d);
	for (const Moved &m : moved)
		if (!m.just) {
			snprintf(buf, sizeof(buf), "at %.3f %d's assignment of node %d took seat %d's farthest usable state of conversation %u (%s)",
				 m.t / 1e9, m.by, m.node, m.from, m.conv,
				 m.gap < 0 ? "no usable one is left" : (std::to_string(m.gap) + " steps ahead of the best left").c_str());
			bad.push_back(buf);
		}
	// Every node ready for a while has every conversation's state where its seat's best is, in the
	// conversation's last round: at the end, bit for bit the reference's. (A conversation that ended
	// with a seat without a usable state is not computed again: there each node is with its seat's
	// best.) With the judge, the seat's best and whether the chain is broken are the judge's.
	size_t behind = 0;
	for (const auto &[k, ref] : refs) {
		const int32_t last = ref.div.M() + ref.n_gen - 2;
		std::map<int, int32_t> best;
		for (int n = 0; n < lay.N; n++) {
			const Node &nd = nodes[n];
			if (!nd.inc || nd.power == Power::off)
				continue;
			auto it = nd.core->convs.find(k);
			if (it != nd.core->convs.end() && it->second.round == round[k] && nd.core->usable(it->second)) {
				auto [b, fresh] = best.try_emplace(nd.core->seat, it->second.done);
				b->second = std::max(b->second, it->second.done);
			}
		}
		bool broken = (int)best.size() < lay.S;
		if (judge) {	// the drill's own judge in place of the cores' word (M47)
			const Reach fp = fixed_point(k, round[k]);
			best.clear();
			broken = false;
			for (int q = 0; q < lay.S; q++) {
				broken = broken || fp.to[q] != last;
				if (fp.from[q] >= -1)
					best[q] = fp.from[q];
			}
		}
		for (int n = 0; n < lay.N; n++) {
			const Node &nd = nodes[n];
			if (!nd.inc || nd.power == Power::off || !nd.core->ready || now - nd.t_ready < 3 * lay.ns(lay.set.ask_ms) ||
			    !best.count(nd.core->seat))
				continue;
			auto it = nd.core->convs.find(k);
			const Conv *c = it == nd.core->convs.end() ? nullptr : &it->second;
			if (!lay.set.snapshot && (!c || !c->has_state))	// without that layer it waits for the next round
				continue;
			const int32_t want = broken ? best[nd.core->seat] : last;
			if (!c || c->round != round[k] || !c->has_state || c->done != want) {
				if (behind++ < 8) {
					if (c) {
						// what it waits for, and who said what: a node left behind is one that
						// neither went on nor found its dead end
						std::string w;
						for (const Name &b : c->block) {
							char one[96];
							snprintf(one, sizeof(one), " %d.%d@%d/%d[", b.kind, b.sync, b.at, b.step);
							w += one;
							auto no = c->no.find(b);
							if (no != c->no.end())
								for (const auto &[x, a] : no->second)
									w += std::to_string(x) + ":" + std::to_string((int)a) + " ";
							w += "]";
						}
						snprintf(buf, sizeof(buf), "node %d (seat %d): conversation %u at round %llu step %d%s, not round %llu step %d"
							 " (%s%s%s, last group at %d, waits for%.300s)",
							 n, nd.core->seat, k, (unsigned long long)round_count(c->round), c->done, c->has_state ? "" : " (no state)",
							 (unsigned long long)round_count(round[k]), want, c->computing ? "computing" : "between steps",
							 c->wide ? ", asking everyone" : "", c->stuck ? ", at a dead end" : "", nd.core->top(*c), w.c_str());
					}
					else
						snprintf(buf, sizeof(buf), "node %d (seat %d): has not heard of conversation %u", n, nd.core->seat, k);
					bad.push_back(buf);
				}
				continue;
			}
			if (want < 0)
				continue;
			auto st = nd.fake.states.find(k);
			if (st == nd.fake.states.end() || st->second.hash != ref.state[want][nd.core->seat]) {
				snprintf(buf, sizeof(buf), "node %d (seat %d): conversation %u: its state at step %d is not the reference's", n,
					 nd.core->seat, k, want);
				bad.push_back(buf);
			}
		}
	}
	if (behind > 8)
		bad.push_back("... " + std::to_string(behind) + " nodes not where their seat's best is");
	return bad;
}

static const char *kind_name(uint8_t k)
{
	switch (k) {
	case V_TOKEN: return "Y";
	case V_HIDDEN: return "H";
	case V_PART: return "A";
	case V_SUM: return "S";
	case V_REQ: return "request";
	default: return "?";
	}
}

// by conversation and group: how far its nodes are and what they wait for
std::vector<std::string> World::waiting(size_t most) const
{
	std::vector<std::string> out;
	char buf[300];
	for (const auto &[k, ref] : refs) {
		for (int g = 0; g < lay.G && out.size() < most; g++) {
			int32_t lo = INT32_MAX, hi = INT32_MIN;
			int nodes_ = 0, nostate = 0, stuck = 0, computing = 0;
			std::map<std::string, int> blocks;
			for (int n = 0; n < lay.N; n++) {
				const Node &nd = nodes[n];
				if (!nd.inc || nd.power == Power::off || !nd.core->ready || lay.group(nd.core->seat) != g)
					continue;
				nodes_++;
				auto it = nd.core->convs.find(k);
				if (it == nd.core->convs.end() || !it->second.has_state) {
					nostate++;
					continue;
				}
				const Conv &c = it->second;
				lo = std::min(lo, c.done);
				hi = std::max(hi, c.done);
				stuck += c.stuck;
				computing += c.computing;
				if (!c.block.empty()) {
					const Name &b = c.block[0];
					snprintf(buf, sizeof(buf), "%s(%d,%d,%d)", kind_name(b.kind), b.at, (int)b.sync, b.step);
					blocks[buf]++;
				}
			}
			std::string bl;
			for (const auto &[name, cnt] : blocks)
				if (bl.size() < 120)
					bl += " " + name + "x" + std::to_string(cnt);
			snprintf(buf, sizeof(buf), "conversation %u group %d: %d nodes, steps %d..%d, %d computing, %d without state, %d cannot go on; wait for:%s",
				 k, g, nodes_, lo == INT32_MAX ? -1 : lo, hi == INT32_MIN ? -1 : hi, computing, nostate, stuck, bl.c_str());
			out.push_back(buf);
		}
	}
	return out;
}

// ---- the omniscient judging of the two decisions

bool World::on_startover(int i, const std::vector<int> &seats)
{
	const int k = startover_no++;
	if (k == stop_at) {	// the counterfactual: from here the faults stay as they are, nobody starts over
		frozen = true;
		for (Cl &cl : clients)
			if (cl.c)
				cl.c->no_startover = true;
		return false;
	}
	if (stop_at >= 0 || !rebuild)
		return true;
	const Client &c = *clients[i].c;
	const int ep = lay.N + i;
	const uint32_t conv = c.conv;
	const int32_t last = refs.at(conv).div.M() + refs.at(conv).n_gen - 2;
	auto up = [&](const World &w, int x) { return w.nodes[x].inc && w.nodes[x].power != Power::off; };
	// can the client ask it: directly, or through a third node (the relay layer)
	auto asks = [&](int x) {
		if (reachable(ep, x))
			return true;
		if (lay.set.relay)
			for (int r = 0; r < lay.N; r++)
				if (r != x && up(*this, r) && reachable(ep, r) && reachable(r, x))
					return true;
		return false;
	};
	auto state_of = [&](const World &w, int x, int q) -> const Conv * {
		if (!up(w, x) || w.nodes[x].core->seat != q || !w.nodes[x].core->ready)
			return nullptr;
		auto it = w.nodes[x].core->convs.find(conv);
		return it != w.nodes[x].core->convs.end() && it->second.round == c.round && it->second.has_state ? &it->second : nullptr;
	};
	// a fault ended within the time the picture takes to follow: the node's own (it hears the record
	// of a node it can reach again within a period, then asks again after a wait), then the client's
	const uint64_t window = 2 * lay.ns(lay.set.ask_ms) + lay.ns(lay.set.wait_in_ms) + lay.ns(100);
	bool reconnected = false;
	for (uint64_t t : heals)
		reconnected = reconnected || now - t < window;
	std::unique_ptr<World> cf;
	Reach fp;
	if (judge)
		fp = fixed_point(conv, c.round);
	for (int q : seats) {
		std::vector<int> have, near, ids;
		for (int x = 0; x < lay.N; x++) {
			if (up(*this, x) && nodes[x].core->seat == q && asks(x))
				ids.push_back(x);
			if (state_of(*this, x, q)) {
				have.push_back(x);
				if (asks(x))
					near.push_back(x);
			}
		}
		std::string why;
		if (have.empty())
			why = "no holder";
		else if (near.empty())
			why = "holders on the other side";
		else {
			int32_t d0 = -1;
			for (int x : near)
				d0 = std::max(d0, state_of(*this, x, q)->done);
			if (!cf) {	// this run again, to this moment and span_s on
				cf = rebuild();
				cf->stop_at = k;
				cf->run_until(now + (uint64_t)(span_s * 1e9));
			}
			// M46: a conversation still waiting its turn at group 0 does not move however its holders
			// stand; a holder whose state can go on goes on when its turn comes
			bool queued = false;
			for (int x = 0; x < lay.N && !queued; x++) {
				if (!up(*cf, x) || !cf->nodes[x].core->ready || !lay.first_group(cf->nodes[x].core->seat))
					continue;
				const Core &k = *cf->nodes[x].core;
				auto it = k.convs.find(conv);
				queued = it != k.convs.end() && it->second.round == c.round && k.waits(it->second) && !k.admitted(it->second);
			}
			bool went_on = false;
			for (int x : ids) {
				const Conv *s = state_of(*cf, x, q);
				went_on = went_on || (s && (s->done > d0 || s->done == last || (queued && !s->stuck)));
			}
			why = !went_on ? "holders cannot go on" : reconnected ? "just reconnected" : "should not";
		}
		verdicts.push_back(Verdict{ now, ep, conv, round_count(c.round) + 1, q, why });
		// M47: the drill's own judge, where the counterfactual judged whether the holders could go on
		// (and where no node has a state: a save or a farther state may still be had)
		if (judge && why != "holders on the other side") {
			const bool can = fp.to[q] > fp.from[q] || fp.to[q] == last;
			const bool cf_can = why == "should not" || why == "just reconnected";
			if (can != cf_can) {
				char buf[200];
				snprintf(buf, sizeof(buf), "at %.3f conversation %u seat %d: the judge says %s (from step %d to %d), the counterfactual \"%s\"",
					 now / 1e9, conv, q, can ? "it can go on" : "it cannot", fp.from[q], fp.to[q], why.c_str());
				disagree.push_back(buf);
				log(std::string("drill: ") + buf);
			}
		}
		log("drill: the start-over, seat " + std::to_string(q) + ": " + why);
	}
	return true;
}

// The conversations of which `node` alone has its seat's farthest usable state (in the conversation's
// top round), each with how many steps behind it the best usable state left on the seat is (-1: none
// is left). A state farther on is all that one less far could become; a state less far may be one
// that cannot go on and has not found it out yet.
void World::before_assign(int node, const Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const
{
	const Core &me = *nodes[node].core;
	if (m.h.to == me.seat)
		return;
	for (const auto &[k, c] : me.convs) {
		uint64_t top = 0;
		for (int x = 0; x < lay.N; x++)
			if (nodes[x].inc && nodes[x].power != Power::off) {
				auto it = nodes[x].core->convs.find(k);
				if (it != nodes[x].core->convs.end())
					top = std::max(top, it->second.round);
			}
		auto has = [&](int x) {
			if (!nodes[x].inc || nodes[x].power == Power::off)
				return false;
			auto it = nodes[x].core->convs.find(k);
			return it != nodes[x].core->convs.end() && it->second.round == top && nodes[x].core->usable(it->second);
		};
		if (!has(node))
			continue;
		bool other = false;
		int gap = -1;
		for (int x = 0; x < lay.N; x++)
			if (x != node && nodes[x].inc && nodes[x].core->seat == me.seat && has(x)) {
				const int32_t d = nodes[x].core->convs.at(k).done;
				other = other || d >= c.done;
				gap = gap < 0 ? c.done - d : std::min(gap, (int)(c.done - d));
			}
		if (!other)
			last_of.push_back({ k, gap });
	}
}

// it took the assignment. "Just": another node of the seat was powered off, lost its usable state or
// was cut from the assigner within the time the assigner's picture is old (an ask period)
void World::after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of)
{
	const uint64_t w = lay.ns(lay.set.ask_ms) + lay.ns(100);
	for (const auto &[k, gap] : last_of) {
		bool just = false;
		for (uint64_t t : heals)
			just = just || now - t <= w;
		just = just || now - last_fault <= w;
		for (int x = 0; x < lay.N && !just; x++) {
			if (x == node || !nodes[x].inc)
				continue;
			if (nodes[x].power == Power::off) {
				just = lay.home(x) == was_on && deaths_at[x] && now - deaths_at[x] <= w + lay.ns(lay.set.gone_ms);
				continue;
			}
			if (nodes[x].core->seat != was_on)
				continue;
			auto it = nodes[x].core->convs.find(k);
			just = it != nodes[x].core->convs.end() && it->second.t_unusable && now - it->second.t_unusable <= w;
		}
		moved.push_back(Moved{ now, node, was_on, nodes[node].core->seat, by, k, just, gap });
		log("drill: the assignment took seat " + std::to_string(was_on) + "'s farthest usable state of conversation " +
		    std::to_string(k) + (gap < 0 ? ", no usable one is left" : ", the best left is " + std::to_string(gap) + " steps behind") +
		    (just ? " (the others had only just gone)" : " (should not)"));
	}
}

// at the end: the seats on which no node has a usable state of a conversation in its last round
std::vector<int> World::ended_broken() const
{
	std::vector<int> out;
	for (const auto &[k, ref] : refs) {
		uint64_t top = 0;
		for (const Cl &cl : clients)
			if (cl.c && cl.c->conv == k)
				top = std::max(top, cl.c->round);
		std::vector<bool> ok(lay.S, false);
		for (int n = 0; n < lay.N; n++) {
			const Node &nd = nodes[n];
			if (!nd.inc || nd.power == Power::off)
				continue;
			auto it = nd.core->convs.find(k);
			if (it != nd.core->convs.end() && it->second.round == top && nd.core->usable(it->second))
				ok[nd.core->seat] = true;
		}
		for (int q = 0; q < lay.S; q++)
			if (!ok[q])
				out.push_back(q);
	}
	return out;
}
