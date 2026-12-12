// The simulation's own judge of a shard's chain: does any node on the shard get beyond where the shard is,
// in the world frozen as it is now? It shares no code with the protocol and takes none of its judgments: it
// reads facts only. Which nodes are on (the simulation's power), on which shard and whether it is loaded
// (the compute side's own load), how far each one's state is (the compute side's own position), which values
// and tokens each protocol holds (what is in its memory, not what it says of it), which checkpoints each
// storage holds, who reaches whom (the simulation's network; a question can go through a third node that
// both reach, as the relay feature does).
//
// A fixed point over steps. A node can do step i of its stage when it holds the state after step
// i - 1 and can get the step's input (stage 0: the prompt, or the token of step i - 1; the others:
// what the stage before hands on), and, for every other shard of its stage, that shard's partial sums of step
// i: some node it reaches holds them, or some node on that shard that it reaches does the step too
// (the largest such set of nodes: those that lack a shard are taken out until none does). What a node
// does it then holds. A node takes the state of a node of its own shard that it reaches and that is
// farther on (state transfer), or a checkpoint of its shard, not before the attempt's start step:
// its own, or, when it had no state, one that a giver of the shard it reaches stores (a node on the
// shard, or one whose storage holds it by the layout: D2; a node whose state cannot go on does not
// fetch one: its client recomputes from it). A checkpoint carries the tokens its taker had (D1: on the
// last stage the token of its step too, on the middle stages usually none), as its bytes say; the others
// are got as any token is. A node that has not the request, or
// has it in an older attempt, starts from the empty state when the attempt starts from the beginning.
// Repeated until nothing changes.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <set>

#include "simulator/world.h"

namespace {
// what a node holds of a request: shard q's partial sums of step i, what stage g hands on after step i,
// the token of step i, the request
enum Kind { PART, HID, TOK, REQ };
using Item = std::tuple<int, int, int32_t>;

// the steps whose tokens a checkpoint carries, from its bytes as the protocol packs a snapshot
// (protocol/msg.cpp: M, last, n_past and the number of tokens, int32 each, then a step and a token for each)
std::vector<int32_t> carried_tokens(const std::vector<char> &d)
{
	std::vector<int32_t> steps;
	int32_t head[4];
	if (d.size() < sizeof(head))
		return steps;
	memcpy(head, d.data(), sizeof(head));
	if (head[3] < 0 || (d.size() - sizeof(head)) / 8 < (size_t)head[3])
		return steps;
	for (int32_t j = 0; j < head[3]; j++) {
		int32_t st[2];
		memcpy(st, d.data() + sizeof(head) + 8 * (size_t)j, sizeof(st));
		if (st[1] != NO_TOKEN)
			steps.push_back(st[0]);
	}
	return steps;
}
}

World::Reach World::fixed_point(uint32_t req_id, uint64_t attempt) const
{
	const Reference &ref = refs.at(req_id);
	const Division &div = ref.div;
	const int M = div.M();
	const int32_t last = ref.last(), start = attempt_start(attempt);
	const int N = lay.N, S = lay.S;
	// a node that runs, on a shard it has read
	auto on = [&](int x) { return running(x) && !nodes[x].fake.loading && nodes[x].fake.ok ? nodes[x].fake.shard : -1; };
	// who reaches whom, both running (as World::reach: a connection, or two through a running node),
	// as bit sets
	const int words = (N + 63) / 64;
	std::vector<std::vector<uint64_t>> direct(N, std::vector<uint64_t>(words, 0)), reach_bits(N, std::vector<uint64_t>(words, 0));
	for (int a = 0; a < N; a++)
		for (int b = a; b < N; b++)
			if (a == b || conn(a, b)) {
				direct[a][b / 64] |= 1ULL << (b % 64);
				direct[b][a / 64] |= 1ULL << (a % 64);
			}
	for (int a = 0; a < N; a++) {
		if (!running(a))
			continue;
		reach_bits[a] = direct[a];
		for (int c = 0; c < N && lay.set.relay; c++)
			if (c != a && running(c) && (direct[a][c / 64] >> (c % 64) & 1))
				for (int i = 0; i < words; i++)
					reach_bits[a][i] |= direct[c][i];
	}
	auto reach_ = [&](int a, int b) { return running(a) && running(b) && (reach_bits[a][b / 64] >> (b % 64) & 1); };
	// the clients of the request: what they have and whom they reach
	std::vector<int> endpoints;
	size_t client_tokens = 0;
	for (size_t i = 0; i < clients.size(); i++)
		if (clients[i].c && clients[i].c->req_id == req_id) {
			endpoints.push_back(lay.N + (int)i);
			client_tokens = std::max(client_tokens, clients[i].c->out.size());
		}
	auto client_near = [&](int x) {
		for (int endpoint : endpoints)
			if (reach(endpoint, x))
				return true;
		return false;
	};
	auto step_of = [&](int32_t n_past) {
		if (n_past == 0)
			return (int32_t)-1;
		for (int32_t i = 0; i <= last; i++)
			if (div.pos(i) + div.T(i) == n_past)
				return i;
		return (int32_t)-2;
	};
	auto allreduces = [&](int q, int32_t i) { return n_allreduces(q, div.final(i)); };

	std::vector<int32_t> done(N, -2);
	std::map<Item, std::vector<int>> holders;
	for (int x = 0; x < N; x++) {
		if (!running(x))
			continue;
		const NodeProtocol &k = *nodes[x].protocol;
		auto it = k.requests.find(req_id);
		if (it != k.requests.end()) {
			const RequestState &c = it->second;
			if (c.known.has_req)
				holders[{ REQ, 0, 0 }].push_back(x);
			std::map<std::pair<int, int32_t>, std::set<int>> partials;	// (shard, step) -> the all-reduces held
			for (const auto &[n, v] : c.kept.vals) {
				if (n.kind == V_HIDDEN)
					holders[{ HID, n.at, n.step }].push_back(x);
				else if (n.kind == V_PARTIAL)
					partials[{ n.at, n.step }].insert(n.allreduce);
				else if (n.kind == V_SUM)		// stands for every shard's partial sum of that all-reduce
					for (int kk = 0; kk < lay.P; kk++)
						partials[{ lay.shard(n.at, kk), n.step }].insert(n.allreduce);
			}
			for (const auto &[qi, held] : partials)
				if ((int)held.size() >= allreduces(qi.first, qi.second))
					holders[{ PART, qi.first, qi.second }].push_back(x);
			for (const auto &[i, t] : c.kept.ys)
				if (t.token != NO_TOKEN)
					holders[{ TOK, 0, i }].push_back(x);
		}
		const int q = on(x);
		if (q < 0)
			continue;
		auto st = nodes[x].fake.states.find(req_id);
		if (it != k.requests.end() && it->second.attempt == attempt) {
			if (st != nodes[x].fake.states.end())
				done[x] = step_of(st->second.n_past);
			else if (start < 0 && it->second.state.held)
				done[x] = -1;	// it holds the empty state (it heard of the attempt while ready, R6);
						// one that heard while loading its shard takes a node's state or none
		} else if (start < 0 && (it == k.requests.end() || it->second.attempt < attempt))
			done[x] = -1;	// it starts from the empty state when it hears of the attempt (R6); not
					// one in a greater attempt: it keeps to that
	}
	// a node with a state takes only its own checkpoints; one without takes one that a giver stores
	std::vector<char> stateless(N);
	for (int x = 0; x < N; x++)
		stateless[x] = done[x] == -2;
	auto has = [&](int x, const Item &it) {
		auto h = holders.find(it);
		if (h != holders.end())
			for (int y : h->second)
				if (reach_(x, y))
					return true;
		return false;
	};
	auto give = [&](int x, const Item &it) {
		std::vector<int> &h = holders[it];
		if (std::find(h.begin(), h.end(), x) == h.end())
			h.push_back(x);
	};
	Reach out;
	out.from.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.from[on(x)] = std::max(out.from[on(x)], done[x]);

	for (bool changed = true; changed;) {
		changed = false;
		// a farther state of its own shard, or a checkpoint
		for (int x = 0; x < N; x++) {
			const int q = on(x);
			if (q < 0)
				continue;
			int32_t best = done[x];
			for (int y = 0; y < N; y++) {
				if (!reach_(x, y))
					continue;
				if (lay.set.state_transfer && on(y) == q)
					best = std::max(best, done[y]);
				if (running(y) && (y == x || (stateless[x] && lay.gives_checkpoint(y, nodes[y].fake.shard, q)))) {
					auto take = [&](const CheckpointKey &key, const std::vector<char> &data) {
						if (std::get<0>(key) == req_id && std::get<1>(key) == q && std::get<2>(key) >= start &&
						    std::get<2>(key) > best) {
							best = std::get<2>(key);
							for (int32_t i : carried_tokens(data))
								give(x, { TOK, 0, i });
						}
					};
					for (const auto &[key, v] : flash[y])
						take(key, v.first);
					for (const auto &[key, v] : nodes[y].unwritten)	// not written yet, read from memory
						take(key, v.data);
				}
			}
			if (best > done[x]) {
				done[x] = best;
				changed = true;
			}
		}
		// the steps
		for (int g = 0; g < lay.G; g++)
			for (int32_t i = 0; i <= last; i++) {
				std::vector<int> can;
				for (int x = 0; x < N; x++) {
					const int q = on(x);
					if (q < 0 || lay.stage(q) != g || done[x] != i - 1)
						continue;
					bool in;
					if (g > 0)
						in = has(x, { HID, g - 1, i });
					else if (i < M)
						in = has(x, { REQ, 0, 0 }) || client_near(x);
					else
						in = has(x, { TOK, 0, i - 1 }) || (client_near(x) && client_tokens > (size_t)(i - (M - 1) - 1));
					if (in)
						can.push_back(x);
				}
				for (bool out_ = true; out_ && !can.empty();) {	// those that lack a shard's partial sums go
					out_ = false;
					for (size_t a = 0; a < can.size(); a++) {
						const int x = can[a];
						bool ok = true;
						for (int kk = 0; kk < lay.P && ok; kk++) {
							const int q2 = lay.shard(g, kk);
							if (q2 == on(x) || allreduces(q2, i) == 0 || has(x, { PART, q2, i }))
								continue;
							ok = false;
							for (int y : can)
								ok = ok || (on(y) == q2 && reach_(x, y));
						}
						if (!ok) {
							can.erase(can.begin() + (long)a);
							out_ = true;
							break;
						}
					}
				}
				for (int x : can) {
					done[x] = i;
					changed = true;
					give(x, { PART, on(x), i });
					if (!lay.last_stage(on(x)))
						give(x, { HID, g, i });
					else if (div.final(i))
						give(x, { TOK, 0, i });
				}
			}
	}
	out.to.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.to[on(x)] = std::max(out.to[on(x)], done[x]);
	return out;
}

// Every second. A request whose chain the fixed point cannot take to its last step on every shard
// is broken: its client must recompute it within the time to find a shard gone and assign it a node,
// counted from when the last fault began or ended, or a node last loaded a shard it is short
// of, unless it reaches no node.
// One whose chain is whole must go on: its progress (the farthest step of the last stage's shards)
// must move within 30 s of when it moved or the chain became whole, unless a fault began or ended in
// that time.
void World::judge_tick()
{
	at(now + 1000000000ULL, [this] { judge_tick(); });
	if (!judge || frozen || stop_at >= 0)
		return;
	// the time to find a shard gone, assign it a node (a shard fetched and read) and see that the new node holds
	// nothing: within it a client may wait; then it must recompute
	const uint64_t t_broken = lay.ns(lay.set.gone_ms + fc.fetch_ms + fc.load_ms + 3 * lay.set.poll_ms + lay.set.wait_in_ms);
	const uint64_t t_still = 30000000000ULL;
	std::set<uint32_t> seen;
	for (size_t i = 0; i < clients.size(); i++) {
		const ClientProtocol *c = clients[i].c.get();
		if (!c || c->done() || !seen.insert(c->req_id).second)
			continue;
		const int32_t last = refs.at(c->req_id).last();
		const Reach fp = fixed_point(c->req_id, c->attempt);
		bool whole = true;
		int64_t progress = -1;
		for (int q = 0; q < lay.S; q++) {
			whole = whole && fp.to[q] == last;
			if (lay.last_stage(q))
				progress = std::max<int64_t>(progress, fp.from[q]);
		}
		Watch &w = watch[c->req_id];
		if (c->attempt != w.attempt) {
			w = Watch{};
			w.attempt = c->attempt;
			w.moved_at = now;
		}
		// with n_pre a request not yet given its first token may wait while one before it (by key,
		// then id) is unfinished; the first of them all never may, so all go on in turn
		bool may_wait = false;
		for (size_t j = 0; j < clients.size() && lay.set.n_pre > 0 && c->out.empty() && !may_wait; j++) {
			const ClientProtocol *o = clients[j].c.get();
			may_wait = o && !o->done() && o->req_id != c->req_id &&
				   (o->req.key != c->req.key ? o->req.key < c->req.key : o->req_id < c->req_id);
		}
		if (progress != w.progress || may_wait) {
			w.progress = progress;
			w.moved_at = now;
		}
		bool reaches = false;
		for (int x = 0; x < lay.N && !reaches; x++)
			reaches = reachable(lay.N + (int)i, x);
		char buf[200];
		if (whole && (w.broken_since || !w.whole_since))
			w.whole_since = now;
		if (whole)
			w.broken_since = 0;
		else if (!w.broken_since)
			w.broken_since = now;
		for (int x = 0; x < lay.N && !whole; x++)	// a shard it is short of being assigned: the time runs
			if (running(x) && nodes[x].fake.loading && fp.to[nodes[x].fake.shard] != last)
				w.assigning = now;		// from when the last read ends (a failed fetch is tried again)
		const uint64_t since = std::max({ w.broken_since, last_fault, w.assigning });	// broken, and the world as it is
		if (!whole && reaches && now - since >= t_broken && !w.told) {
			std::string short_of;
			for (int q = 0; q < lay.S; q++)
				if (fp.to[q] != last)
					short_of += " " + std::to_string(q) + ":" + std::to_string(fp.from[q]) + "->" + std::to_string(fp.to[q]);
			snprintf(buf, sizeof(buf), "at %.3f request %u: its chain broken for %.0f s (the simulation's judge), no recomputation;%s",
				 now / 1e9, c->req_id, (now - since) / 1e9, short_of.c_str());
			stalls.push_back(buf);
			note(buf);
			w.told = true;
		}
		if (whole && now - std::max(w.moved_at, w.whole_since) >= t_still && now - last_fault >= t_still && !w.told) {
			snprintf(buf, sizeof(buf), "at %.3f request %u: its chain whole (the simulation's judge), no progress for %.0f s",
				 now / 1e9, c->req_id, (now - std::max(w.moved_at, w.whole_since)) / 1e9);
			stalls.push_back(buf);
			note(buf);
			w.told = true;
		}
	}
}
