// The simulation's omniscient side: a request computed in one place (the reference), the checks at
// a run's end, and where a run that did not finish waits.
#include <algorithm>
#include <cstdio>

#include "simulator/simulation.h"

// the request as one machine holding every shard would compute it (model.h)
Reference Simulation::reference(uint32_t req_id, const std::vector<int32_t> &prompt, int n_gen) const
{
	Reference r;
	r.prompt = prompt;
	r.n_gen = n_gen;
	r.steps = RequestSteps((int)prompt.size(), set.chunk_len);
	const int M = r.steps.M(), last = r.last();
	std::vector<uint64_t> st(lay.S);
	for (int q = 0; q < lay.S; q++)
		st[q] = model::state0(q, req_id);
	for (int i = 0; i <= last; i++) {
		const int pos = r.steps.pos(i), T = r.steps.T(i);
		std::vector<int32_t> toks;
		if (i < M)
			toks.assign(prompt.begin() + pos, prompt.begin() + pos + T);
		else
			toks = { r.tokens.back() };
		uint64_t hd = 0;
		for (int g = 0; g < lay.G; g++) {
			uint64_t acc = model::input(pos, toks, hd);
			if (lay.P < 2)
				acc = mix64(acc, st[lay.shard(g, 0)]);
			for (int j = 0; j < regular(); j++) {
				const size_t own = std::min(host.own_bytes, host.partial_bytes) * T, n = host.partial_bytes * T - own;
				uint64_t said = 0;
				for (int k = 0; k < lay.P && own; k++)
					said = mix64(said, model::head_of(mix64(model::partial(st[lay.shard(g, k)], acc, j), model::OWN), own));
				for (int sl = 0; sl < lay.P; sl++) {
					uint64_t s = 0;
					for (int k = 0; k < lay.P; k++)
						s = mix64(s, model::digest_of_slice(model::partial(st[lay.shard(g, k)], acc, j), n, sl, lay.P));
					said = mix64(said, model::head_of(s, slice_of(n, sl, lay.P).size));
				}
				acc = mix64(acc, said);
			}
			if (g == lay.G - 1 && r.steps.final(i)) {	// the head: every shard's rows of its input, in shard order
				const uint64_t in = model::digest_of_bytes(model::head_input(acc), host.head_in_bytes);
				model::Best best{ NO_TOKEN, -1 };
				for (int q = 0; q < lay.S; q++) {
					const model::Best b = model::head(in, q, lay.S, host.vocab);
					if (b.logit > best.logit)
						best = b;
				}
				r.tokens.push_back(best.token);
			}
			for (int k = 0; k < lay.P; k++)
				st[lay.shard(g, k)] = model::next_state(st[lay.shard(g, k)], acc);
			hd = model::digest_of_bytes(model::hidden(acc), host.hidden_bytes * T);
		}
		r.state.push_back(st);
	}
	return r;
}

const RequestState *Simulation::usable_state(int x, uint32_t req_id, uint64_t attempt) const
{
	if (!alive(x))
		return nullptr;
	auto it = nodes[x].protocol->requests.find(req_id);
	return it != nodes[x].protocol->requests.end() && it->second.attempt == attempt && nodes[x].protocol->usable(it->second) ? &it->second : nullptr;
}

uint64_t Simulation::top_attempt(uint32_t req_id) const
{
	uint64_t top = 0;
	for (const Client &cl : clients)
		if (cl.c && cl.c->req_id == req_id)
			top = std::max(top, cl.c->attempt);
	return top;
}

std::vector<std::string> Simulation::verify() const
{
	std::vector<std::string> bad;
	char buf[900];
	for (size_t i = 0; i < wrong.size() && i < 5; i++)
		bad.push_back(wrong[i]);
	if (wrong.size() > 5)
		bad.push_back("... " + std::to_string(wrong.size()) + " lines logged WRONG");
	for (const std::string &p : problems)
		bad.push_back(p);
	// every request: a client has all its tokens, the reference's; every client's are the reference's
	std::map<uint32_t, uint64_t> attempt;
	for (const auto &[k, ref] : refs) {
		const ClientProtocol *best = nullptr;
		attempt[k] = top_attempt(k);
		for (const Client &cl : clients)
			if (cl.c && cl.c->req_id == k && (!best || cl.c->out.size() > best->out.size()))
				best = cl.c.get();
		if (!best) {
			bad.push_back("request " + std::to_string(k) + ": no client started");
			continue;
		}
		if (!best->done()) {
			snprintf(buf, sizeof(buf), "request %u: %zu of %d tokens", k, best->out.size(), ref.n_gen);
			bad.push_back(buf);
		}
		// every client's tokens, not only the one that has the most
		for (size_t i = 0; i < clients.size(); i++) {
			const ClientProtocol *c = clients[i].c.get();
			if (!c || c->req_id != k)
				continue;
			for (size_t t = 0; t < c->out.size(); t++)
				if (t >= ref.tokens.size() || c->out[t] != ref.tokens[t]) {
					snprintf(buf, sizeof(buf), "request %u: client %d's token %zu is %d, the reference's is %d", k,
						 lay.N + (int)i, t, c->out[t], t < ref.tokens.size() ? ref.tokens[t] : -1);
					bad.push_back(buf);
					break;
				}
		}
	}
	// every shard has a ready node
	std::vector<int> on(lay.S, 0);
	for (int n = 0; n < lay.N; n++)
		if (takes_part(n) && nodes[n].protocol->ready)
			on[nodes[n].protocol->shard]++;
	for (int q = 0; q < lay.S; q++)
		if (!on[q])
			bad.push_back("shard " + std::to_string(q) + ": no ready node");
	// no recomputation that was not needed; no assignment that took a shard's last usable state away
	for (const Verdict &v : verdicts)
		if (v.why == "should not") {
			snprintf(buf, sizeof(buf), "at %.3f client %d started request %u over for shard %d, whose nodes could go on",
				 v.t / 1e9, v.client, v.req_id, v.shard);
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
			snprintf(buf, sizeof(buf), "at %.3f %d's assignment of node %d took shard %d's farthest usable state of request %u (%s)",
				 m.t / 1e9, m.by, m.node, m.from, m.req_id,
				 m.gap < 0 ? "no usable one is left" : (std::to_string(m.gap) + " steps ahead of the best left").c_str());
			bad.push_back(buf);
		}
	// Every node ready for a while has every request's state where its shard's best is, in the
	// request's last attempt: at the end, bit for bit the reference's. (A request that ended
	// with a shard without a usable state is not computed again: there each node is with its shard's
	// best.) With the judge, the shard's best and whether the chain is broken are the judge's. A while:
	// the judge's time for a chain that can go on (a node just ready hears of the request, gets its
	// state and computes the steps since)
	const uint64_t ready_for = times().go_on;
	size_t behind = 0;
	for (const auto &[k, ref] : refs) {
		const int32_t last = ref.last();
		std::map<int, int32_t> best;
		for (int n = 0; n < lay.N; n++)
			if (const RequestState *c = takes_part(n) ? usable_state(n, k, attempt[k]) : nullptr) {
				auto [b, fresh] = best.try_emplace(nodes[n].protocol->shard, c->state.done);
				b->second = std::max(b->second, c->state.done);
			}
		bool broken = (int)best.size() < lay.S;
		if (judge) {	// the simulation's own judge in place of the protocols' word
			const Reach fp = fixed_point(k, attempt[k]);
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
			if (!takes_part(n) || !nd.protocol->ready || now - nd.t_ready < ready_for ||
			    !best.count(nd.protocol->shard))
				continue;
			auto it = nd.protocol->requests.find(k);
			const RequestState *c = it == nd.protocol->requests.end() ? nullptr : &it->second;
			// without that feature, one without a state, or whose state cannot go on, waits for the next attempt
			if (!set.state_transfer && (!c || !c->state.held || c->wait.stuck))
				continue;
			if (c && c->over)	// let go, a client having every token (--done-at-once)
				continue;
			const int32_t want = broken ? best[nd.protocol->shard] : last;
			if (!c || c->attempt != attempt[k] || !c->state.held || c->state.done != want) {
				if (behind++ < 8) {
					if (c)	// what it waits for, and who said what: a node left behind is one that
						// neither went on nor found its dead end
						snprintf(buf, sizeof(buf), "node %d (shard %d): request %u not at attempt %llu step %d but at %s", n,
							 nd.protocol->shard, k, (unsigned long long)attempt_count(attempt[k]), want,
							 nd.protocol->describe_wait(*c).c_str());
					else
						snprintf(buf, sizeof(buf), "node %d (shard %d): has not heard of request %u", n, nd.protocol->shard, k);
					bad.push_back(buf);
				}
				continue;
			}
			if (want < 0)
				continue;
			auto st = nd.compute.states.find(k);
			if (st == nd.compute.states.end() || st->second.hash != ref.state[want][nd.protocol->shard]) {
				snprintf(buf, sizeof(buf), "node %d (shard %d): request %u: its state at step %d is not the reference's", n,
					 nd.protocol->shard, k, want);
				bad.push_back(buf);
			}
		}
	}
	if (behind > 8)
		bad.push_back("... " + std::to_string(behind) + " nodes not where their shard's best is");
	return bad;
}

// Every node that runs and that a client with every token of a request reaches (its polls say so) has let
// the request go: nothing of it kept but its tokens, on the protocol's side or the compute's
std::vector<std::string> Simulation::let_go() const
{
	std::vector<std::string> bad;
	char buf[200];
	for (int n = 0; n < lay.N; n++) {
		const Node &nd = nodes[n];
		if (!running(n) || !nd.protocol)
			continue;
		for (const auto &[k, c] : nd.protocol->requests) {
			const char *what = nullptr;
			bool told = false;
			for (size_t i = 0; i < clients.size() && !told; i++)
				told = clients[i].c && clients[i].c->req_id == k && clients[i].c->done() && net.reach(lay.N + (int)i, n);
			if (!c.over) {
				if (told)
					what = "not let go";
			} else if (c.state.held || c.computing.on)
				what = "let go, a state still held";
			else if (!c.kept.vals.empty())
				what = "let go, values still kept";
			else if (nd.protocol->checkpoints.count(k))
				what = "let go, checkpoints still kept";
			else if (nd.compute.states.count(k) || nd.compute.steps.count(k))
				what = "let go, the compute side still has it";
			if (what && bad.size() < 8) {
				snprintf(buf, sizeof(buf), "node %d: request %u %s after a client had every token", n, k, what);
				bad.push_back(buf);
			}
		}
	}
	return bad;
}

static const char *kind_name(uint8_t k)
{
	switch (k) {
	case V_TOKEN: return "Y";
	case V_HIDDEN: return "H";
	case V_PARTIAL: return "A";
	case V_SUM: return "S";
	case V_REQ: return "request";
	default: return "?";
	}
}

// by request and stage: how far its nodes are and what they wait for
std::vector<std::string> Simulation::waiting(size_t most) const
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
				if (!alive(n) || !nd.protocol->ready || lay.stage(nd.protocol->shard) != g)
					continue;
				nodes_++;
				auto it = nd.protocol->requests.find(k);
				if (it == nd.protocol->requests.end() || !it->second.state.held) {
					nostate++;
					continue;
				}
				const RequestState &c = it->second;
				lo = std::min(lo, c.state.done);
				hi = std::max(hi, c.state.done);
				stuck += c.wait.stuck;
				computing += c.computing.on;
				if (!c.wait.block.empty()) {
					const Name &b = c.wait.block[0];
					snprintf(buf, sizeof(buf), "%s(%d,%d,%d)", kind_name(b.kind), b.at, (int)b.allreduce, b.step);
					blocks[buf]++;
				}
			}
			std::string bl;
			for (const auto &[name, cnt] : blocks)
				if (bl.size() < 120)
					bl += " " + name + "x" + std::to_string(cnt);
			snprintf(buf, sizeof(buf), "request %u stage %d: %d nodes, steps %d..%d, %d computing, %d without state, %d cannot go on; wait for:%s",
				 k, g, nodes_, lo == INT32_MAX ? -1 : lo, hi == INT32_MIN ? -1 : hi, computing, nostate, stuck, bl.c_str());
			out.push_back(buf);
		}
	}
	return out;
}

// ---- the omniscient judging of the two decisions

bool Simulation::on_recompute(int i, const std::vector<int> &shards)
{
	const int k = recompute_no++;
	if (k == stop_at) {	// the counterfactual: from here the faults stay as they are, nobody recomputes
		replayed = hash == expect_hash;
		frozen = true;
		// nor says it has every token (--done-at-once): the judge looks at the holders' states
		hold_done = true;
		for (Client &cl : clients)
			if (cl.c) {
				cl.c->simulation.no_recompute = true;
				cl.c->simulation.hold_done = true;
			}
		return false;
	}
	if (stop_at >= 0 || !rebuild)
		return true;
	const ClientProtocol &c = *clients[i].c;
	const int endpoint = lay.N + i;
	const uint32_t req_id = c.req_id;
	const int32_t last = refs.at(req_id).last();
	// who holds a usable state of the request in this attempt (Simulation::held, as the judge has it); the
	// client's side: a node on the shard that it reaches, holding the state or reaching the checkpoint's holder
	const std::vector<Held> hs = held(req_id, c.attempt);
	auto reached = [&](const Held &h) { return net.reach(endpoint, h.node) && (h.from < 0 || h.from == h.node || net.reach(h.node, h.from)); };
	// Two endpoints that could not talk came to within the time the picture takes to follow (Times::heal):
	// the node's own (it hears the record of a node it can reach again within a period, then asks again
	// after a wait), then the client's. Any such heal: whether a shard's holders can go on depends on
	// every stage of the chain.
	const uint64_t window = times().heal;
	bool reconnected = false;
	for (uint64_t t : net.heals)
		reconnected = reconnected || now - t < window;
	std::unique_ptr<Simulation> cf;
	std::vector<Held> went;	// what is held there (Simulation::held)
	Reach fp;
	if (judge) {
		fp = fixed_point(req_id, c.attempt);
		// the judge's fixed point has the request finish in this attempt: what it needs is there (the information
		// the recomputation throws away), whatever the client could tell of it
		bool finish = true;
		for (int q = 0; q < lay.S; q++)
			if (lay.last_stage(q))
				finish = finish && fp.to[q] == last;
		if (finish)
			verdicts.push_back(Verdict{ now, endpoint, req_id, attempt_count(c.attempt) + 1, -1, "information there" });
	}
	for (int q : shards) {
		// the farthest usable state on the client's side (-1 at least)
		bool have = false, reach = false;
		int32_t d0 = -1;
		for (const Held &h : hs)
			if (h.shard == q) {
				have = true;
				if (reached(h)) {
					reach = true;
					d0 = std::max(d0, h.step);
				}
			}
		std::string why;
		if (!have)
			why = "no holder";
		else if (!reach)
			why = "holders on the other side";
		else {
			if (!cf) {	// this run again, to this moment and the judge's time for a chain that can go on
				cf = rebuild();
				cf->stop_at = k;
				cf->expect_hash = hash;
				cf->run_until(now + times().go_on);
				if (!cf->replayed) {
					char buf[160];
					snprintf(buf, sizeof(buf), "at %.3f the counterfactual of recomputation %d is not this run again (%s)", now / 1e9, k,
						 cf->frozen ? "other events before it" : "it never came to it");
					problems.push_back(buf);
				}
				went = cf->held(req_id, c.attempt);
			}
			// n_pre: a request still waiting its turn at stage 0 does not move however its holders
			// stand; a holder whose state can go on goes on when its turn comes
			bool queued = false;
			for (int x = 0; x < lay.N && !queued; x++) {
				if (!cf->alive(x) || !cf->nodes[x].protocol->ready || !lay.first_stage(cf->nodes[x].protocol->shard))
					continue;
				const NodeProtocol &k = *cf->nodes[x].protocol;
				auto it = k.requests.find(req_id);
				queued = it != k.requests.end() && it->second.attempt == c.attempt && k.waits(it->second) && !k.admitted(it->second);
			}
			// a node on the shard that the client reaches got beyond that state (or holds the last), or can when
			// its turn comes
			bool went_on = false;
			for (const Held &h : went) {
				if (h.shard != q || (h.kind != Held::MEMORY && h.kind != Held::EMPTY) || !net.reach(endpoint, h.node))
					continue;
				const NodeProtocol &k = *cf->nodes[h.node].protocol;
				auto it = k.requests.find(req_id);
				const bool stuck = it != k.requests.end() && it->second.attempt == c.attempt && it->second.wait.stuck;
				went_on = went_on || h.step > d0 || h.step == last || (queued && !stuck);
			}
			why = !went_on ? "holders cannot go on" : reconnected ? "just reconnected" : "should not";
		}
		verdicts.push_back(Verdict{ now, endpoint, req_id, attempt_count(c.attempt) + 1, q, why });
		// the simulation's own judge, where the counterfactual judged whether the holders could go on, and
		// where nobody holds a usable state: whether a node on the shard gets beyond the farthest state held
		if (judge && why != "holders on the other side") {
			const bool can = fp.to[q] > fp.best[q] || fp.to[q] == last;
			const bool cf_can = why == "should not" || why == "just reconnected";
			if (can != cf_can) {
				char buf[200];
				snprintf(buf, sizeof(buf), "at %.3f request %u shard %d: the judge says %s (step %d held, to %d), the counterfactual \"%s\"",
					 now / 1e9, req_id, q, can ? "it can go on" : "it cannot", fp.best[q], fp.to[q], why.c_str());
				disagree.push_back(buf);
				note(buf);
			}
		}
		note("the recomputation, shard " + std::to_string(q) + ": " + why);
	}
	return true;
}

// The requests of which `node` alone has its shard's farthest usable state (in the request's
// top attempt), each with how many steps behind it the best usable state left on the shard is (-1: none
// is left). A state farther on is all that one less far could become; a state less far may be one
// that cannot go on and has not found it out yet.
void Simulation::before_assign(int node, const Msg &m, std::vector<std::pair<uint32_t, int>> &last_of) const
{
	const NodeProtocol &me = *nodes[node].protocol;
	if (m.h.to == me.shard)
		return;
	for (const auto &[k, c] : me.requests) {
		uint64_t top = 0;
		for (int x = 0; x < lay.N; x++)
			if (alive(x)) {
				auto it = nodes[x].protocol->requests.find(k);
				if (it != nodes[x].protocol->requests.end())
					top = std::max(top, it->second.attempt);
			}
		if (!usable_state(node, k, top))
			continue;
		bool other = false;
		int gap = -1;
		for (int x = 0; x < lay.N; x++)
			if (x != node && alive(x) && nodes[x].protocol->shard == me.shard && usable_state(x, k, top)) {
				const int32_t d = nodes[x].protocol->requests.at(k).state.done;
				other = other || d >= c.state.done;
				gap = gap < 0 ? c.state.done - d : std::min(gap, (int)(c.state.done - d));
			}
		if (!other)
			last_of.push_back({ k, gap });
	}
}

// It took the assignment. "Just": the assigner's picture of another node of the shard (by the
// shard it was on, a dead one by the shard it died on) was only just out of date (Times::picture: a
// poll period and the trips): that node lost its usable state within it, or it and the assigner
// stopped talking within it and the time a node is taken for gone (it went off, was stopped or cut
// from it), or started again within it. Faults elsewhere are no excuse.
void Simulation::after_assign(int node, int was_on, int by, const std::vector<std::pair<uint32_t, int>> &last_of)
{
	const uint64_t w = times().picture, gone = w + ms_ns(set.gone_ms);
	for (const auto &[k, gap] : last_of) {
		bool just = false;
		for (int x = 0; x < lay.N && !just; x++) {
			if (x == node || !nodes[x].incarnation || (alive(x) ? nodes[x].protocol->shard : shard_at_death[x]) != was_on)
				continue;
			const uint64_t t = net.changed(by, x);
			if (t)
				just = now - t <= (net.talks(by, x) ? w : gone);
			if (alive(x)) {
				auto it = nodes[x].protocol->requests.find(k);
				just = just || (it != nodes[x].protocol->requests.end() && it->second.wait.t_unusable && now - it->second.wait.t_unusable <= w);
			}
		}
		moved.push_back(Moved{ now, node, was_on, nodes[node].protocol->shard, by, k, just, gap });
		note("the assignment took shard " + std::to_string(was_on) + "'s farthest usable state of request " + std::to_string(k) +
		     (gap < 0 ? ", no usable one is left" : ", the best left is " + std::to_string(gap) + " steps behind") +
		     (just ? " (the others had only just gone)" : " (should not)"));
	}
}

// at the end: the shards on which no node has a usable state of a request in its last attempt
std::vector<int> Simulation::ended_broken() const
{
	std::vector<int> out;
	for (const auto &[k, ref] : refs) {
		const uint64_t top = top_attempt(k);
		std::vector<bool> ok(lay.S, false);
		for (int n = 0; n < lay.N; n++)
			if (usable_state(n, k, top))
				ok[nodes[n].protocol->shard] = true;
		for (int q = 0; q < lay.S; q++)
			if (!ok[q])
				out.push_back(q);
	}
	return out;
}
