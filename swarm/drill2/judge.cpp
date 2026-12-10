// The drill's own judge of a seat's chain (the design notes, M47; section 12.1): does any node
// on the seat get beyond where the seat is, in the world frozen as it is now? It shares no code with
// the core and takes none of its judgments: it reads facts only. Which nodes are on (the drill's
// power), on which seat with its share read (the compute side's own load), how far each one's state
// is (the compute side's own position), which values and tokens each core holds (what is in its
// memory, not what it says of it), which saves each storage holds, who reaches whom (the drill's
// network; a question can go through a third node that both reach, as the relay layer does).
//
// A fixed point over steps. A node can do step i of its group when it holds the state after step
// i - 1 and can get the step's input (group 0: the prompt, or the token of step i - 1; the others:
// what the group before hands on), and, for every other seat of its group, that seat's parts of step
// i: some node it reaches holds them, or some node on that seat that it reaches does the step too
// (the largest such set of nodes: those that lack a seat are taken out until none does). What a node
// does it then holds. A node takes the state of a node of its own seat that it reaches and that is
// farther on (the snapshot layer), or a save of its seat, not before the round's start step (M45):
// its own, or, when it had no state, one that a node it reaches stores (a node whose state cannot go
// on does not fetch one: its client starts over from it). A node that has not the conversation, or
// has it in an older round, starts from the empty state when the round starts from the beginning.
// Repeated until nothing changes.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <set>

#include "swarm/drill2/world.h"

namespace {
// what a node holds of a conversation: seat q's parts of step i, what group g hands on after step i,
// the token of step i
enum Kind { PART, HID, TOK };
using Item = std::tuple<int, int, int32_t>;
}

World::Reach World::fixed_point(uint32_t conv, uint64_t round) const
{
	const Reference &ref = refs.at(conv);
	const Division &div = ref.div;
	const int M = div.M();
	const int32_t last = M + ref.n_gen - 2, start = round_start(round);
	const int N = lay.N, S = lay.S;
	auto up = [&](int x) { return nodes[x].inc && nodes[x].power == Power::up; };
	auto on = [&](int x) { return up(x) && !nodes[x].fake.loading && nodes[x].fake.ok ? nodes[x].fake.seat : -1; };
	// who reaches whom: directly, or through a node both reach
	std::vector<std::vector<char>> direct(N, std::vector<char>(N, 0)), reach(N, std::vector<char>(N, 0));
	for (int a = 0; a < N; a++)
		for (int b = 0; b < N; b++)
			direct[a][b] = a == b || (up(a) && up(b) && reachable(a, b) && reachable(b, a));
	for (int a = 0; a < N; a++)
		for (int b = 0; b < N; b++) {
			bool r = direct[a][b];
			for (int c = 0; c < N && !r && lay.set.relay; c++)
				r = direct[a][c] && direct[c][b] && up(c);
			reach[a][b] = r;
		}
	// the clients of the conversation: what they have and whom they reach
	std::vector<int> eps;
	size_t client_tokens = 0;
	for (size_t i = 0; i < clients.size(); i++)
		if (clients[i].c && clients[i].c->conv == conv) {
			eps.push_back(lay.N + (int)i);
			client_tokens = std::max(client_tokens, clients[i].c->out.size());
		}
	auto client_near = [&](int x) {
		for (int ep : eps)
			if (reachable(ep, x) && reachable(x, ep))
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
	auto syncs = [&](int q, int32_t i) { return lay.P < 2 ? 0 : fc.syncs + (lay.last_group(q) && div.final(i) ? 1 : 0); };

	std::vector<int32_t> done(N, -2);
	std::map<Item, std::vector<int>> holders;
	bool has_req = false;
	for (int x = 0; x < N; x++) {
		if (!up(x))
			continue;
		const Core &k = *nodes[x].core;
		auto it = k.convs.find(conv);
		if (it != k.convs.end()) {
			const Conv &c = it->second;
			has_req = has_req || c.has_req;
			std::map<std::pair<int, int32_t>, int> parts;	// (seat, step) -> syncs held
			for (const auto &[n, v] : c.vals) {
				if (n.kind == V_HIDDEN)
					holders[{ HID, n.at, n.step }].push_back(x);
				else if (n.kind == V_PART)
					parts[{ n.at, n.step }]++;
				else if (n.kind == V_SUM)		// stands for every seat's part of that sync
					for (int kk = 0; kk < lay.P; kk++)
						parts[{ lay.seat(n.at, kk), n.step }]++;
			}
			for (const auto &[qi, cnt] : parts)
				if (cnt >= syncs(qi.first, qi.second))
					holders[{ PART, qi.first, qi.second }].push_back(x);
			for (const auto &[i, t] : c.ys)
				if (t.token != NO_TOKEN)
					holders[{ TOK, 0, i }].push_back(x);
		}
		const int q = on(x);
		if (q < 0)
			continue;
		auto st = nodes[x].fake.states.find(conv);
		if (it != k.convs.end() && it->second.round == round) {
			if (st != nodes[x].fake.states.end())
				done[x] = step_of(st->second.n_past);
			else if (start < 0 && it->second.has_state)
				done[x] = -1;	// it holds the empty state (it heard of the round while ready, R6);
						// one that heard while reading its share takes a node's state or none
		} else if (start < 0 && (it == k.convs.end() || it->second.round < round))
			done[x] = -1;	// it starts from the empty state when it hears of the round (R6); not
					// one in a greater round: it keeps to that
	}
	// M45: a node with a state takes only its own saves; one without takes one that others store
	std::vector<char> stateless(N);
	for (int x = 0; x < N; x++)
		stateless[x] = done[x] == -2;
	auto has = [&](int x, const Item &it) {
		auto h = holders.find(it);
		if (h != holders.end())
			for (int y : h->second)
				if (reach[x][y])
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
		// a farther state of its own seat, or a save
		for (int x = 0; x < N; x++) {
			const int q = on(x);
			if (q < 0)
				continue;
			int32_t best = done[x];
			for (int y = 0; y < N; y++) {
				if (!reach[x][y])
					continue;
				if (lay.set.snapshot && on(y) == q)
					best = std::max(best, done[y]);
				if (up(y) && (y == x || stateless[x]))
					for (const auto &[key, v] : flash[y])
						if (std::get<0>(key) == conv && std::get<1>(key) == q && std::get<2>(key) >= start &&
						    std::get<2>(key) > best) {
							best = std::get<2>(key);
							for (int32_t i = M - 1; i <= best; i++)	// a save carries the tokens
								give(x, { TOK, 0, i });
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
					if (q < 0 || lay.group(q) != g || done[x] != i - 1)
						continue;
					bool in;
					if (g > 0)
						in = has(x, { HID, g - 1, i });
					else if (i < M)
						in = has_req || client_near(x);
					else
						in = has(x, { TOK, 0, i - 1 }) || (client_near(x) && client_tokens > (size_t)(i - (M - 1) - 1));
					if (in)
						can.push_back(x);
				}
				for (bool out_ = true; out_ && !can.empty();) {	// those that lack a seat's parts go
					out_ = false;
					for (size_t a = 0; a < can.size(); a++) {
						const int x = can[a];
						bool ok = true;
						for (int kk = 0; kk < lay.P && ok; kk++) {
							const int q2 = lay.seat(g, kk);
							if (q2 == on(x) || syncs(q2, i) == 0 || has(x, { PART, q2, i }))
								continue;
							ok = false;
							for (int y : can)
								ok = ok || (on(y) == q2 && reach[x][y]);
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
					if (!lay.last_group(on(x)))
						give(x, { HID, g, i });
					else if (div.final(i))
						give(x, { TOK, 0, i });
				}
			}
	}
	if (getenv("JUDGE_DEBUG")) {
		fprintf(stderr, "fixed point at %.3f conv %u round %llu:\n", now / 1e9, conv, (unsigned long long)round);
		for (int x = 0; x < N; x++)
			if (up(x)) {
				fprintf(stderr, "  node %d seat %d done %d reaches:", x, on(x), done[x]);
				for (int y = 0; y < N; y++)
					if (y != x && !reach[x][y])
						fprintf(stderr, " -%d", y);
				fprintf(stderr, " | tok:");
				for (int32_t i = 0; i <= last; i++)
					if (holders.count({ TOK, 0, i }))
						for (int y : holders.at({ TOK, 0, i }))
							if (y == x)
								fprintf(stderr, " %d", i);
				fprintf(stderr, "\n");
			}
	}
	out.to.assign(S, -2);
	for (int x = 0; x < N; x++)
		if (on(x) >= 0)
			out.to[on(x)] = std::max(out.to[on(x)], done[x]);
	return out;
}

// Every second. A conversation whose chain the fixed point cannot take to its last step on every seat
// is broken: its client must start it over (G5) within the time to find a seat gone and fill it,
// counted from when the last fault began or ended, or a node last read the share of a seat it is short
// of, unless it reaches no node.
// One whose chain is whole must go on: its progress (the farthest step of the last group's seats)
// must move within 30 s of when it moved or the chain became whole, unless a fault began or ended in
// that time.
void World::judge_tick()
{
	at(now + 1000000000ULL, [this] { judge_tick(); });
	if (frozen || stop_at >= 0)
		return;
	// the time to find a seat gone, fill it (a share copied and read) and see that the new node holds
	// nothing: within it a client may wait (G5); then it must start over
	const uint64_t t_broken = lay.ns(lay.set.gone_ms + lay.netcopy_ms + lay.load_ms + 3 * lay.set.ask_ms + lay.set.wait_in_ms);
	const uint64_t t_still = 30000000000ULL;
	std::set<uint32_t> seen;
	for (size_t i = 0; i < clients.size(); i++) {
		const Client *c = clients[i].c.get();
		if (!c || c->done() || !seen.insert(c->conv).second)
			continue;
		const Reference &ref = refs.at(c->conv);
		const int32_t last = ref.div.M() + ref.n_gen - 2;
		const Reach fp = fixed_point(c->conv, c->round);
		bool whole = true;
		int64_t progress = -1;
		for (int q = 0; q < lay.S; q++) {
			whole = whole && fp.to[q] == last;
			if (lay.last_group(q))
				progress = std::max<int64_t>(progress, fp.from[q]);
		}
		Watch &w = watch[c->conv];
		if (c->round != w.round) {
			w = Watch{};
			w.round = c->round;
			w.moved_at = now;
		}
		// under M46 a conversation not yet given its first token may wait while one before it (by key,
		// then id) is unfinished; the first of them all never may, so all go on in turn
		bool may_wait = false;
		for (size_t j = 0; j < clients.size() && lay.set.n_pre > 0 && c->out.empty() && !may_wait; j++) {
			const Client *o = clients[j].c.get();
			may_wait = o && !o->done() && o->conv != c->conv &&
				   (o->req.key != c->req.key ? o->req.key < c->req.key : o->conv < c->conv);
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
		for (int x = 0; x < lay.N && !whole; x++)	// a seat it is short of being filled: the time runs
			if (nodes[x].inc && nodes[x].power == Power::up && nodes[x].fake.loading && fp.to[nodes[x].fake.seat] != last)
				w.filling = now;		// from when the last read ends (a failed copy is tried again)
		const uint64_t since = std::max({ w.broken_since, last_fault, w.filling });	// broken, and the world as it is
		if (!whole && reaches && now - since >= t_broken && !w.told) {
			std::string short_of;
			for (int q = 0; q < lay.S; q++)
				if (fp.to[q] != last)
					short_of += " " + std::to_string(q) + ":" + std::to_string(fp.from[q]) + "->" + std::to_string(fp.to[q]);
			snprintf(buf, sizeof(buf), "at %.3f conversation %u: its chain broken for %.0f s (the drill's judge), no start-over;%s",
				 now / 1e9, c->conv, (now - since) / 1e9, short_of.c_str());
			stalls.push_back(buf);
			log(std::string("drill: ") + buf);
			w.told = true;
		}
		if (whole && now - std::max(w.moved_at, w.whole_since) >= t_still && now - last_fault >= t_still && !w.told) {
			snprintf(buf, sizeof(buf), "at %.3f conversation %u: its chain whole (the drill's judge), no progress for %.0f s",
				 now / 1e9, c->conv, (now - std::max(w.moved_at, w.whole_since)) / 1e9);
			stalls.push_back(buf);
			log(std::string("drill: ") + buf);
			w.told = true;
		}
	}
}
