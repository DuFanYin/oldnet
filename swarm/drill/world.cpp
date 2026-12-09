#include "swarm/drill/world.h"

#include <cstdio>

uint64_t mix64(uint64_t a, uint64_t b)
{
	uint64_t z = a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2));
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

World::World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed) : lay(l), net(n), fc(f), rng(seed)
{
	nodes.resize(lay.N);
	stored = lay.stores;
	part.assign(lay.N + 1, 0);
	sever.assign(lay.N + 1, 0);
	for (int i = 0; i < lay.N; i++) {
		nodes[i].io = std::make_unique<NodeIo>(*this, i);
		nodes[i].core = std::make_unique<Core>(lay, i, *nodes[i].io);
	}
	for (int i = 0; i < lay.N; i++) {
		// each node starts at a time of its own within a beat, and ticks from then on
		const uint64_t t0 = rng.next() % lay.beat_ns();
		at(t0, [this, i] {
			Node &nd = nodes[i];
			nd.core->start(now);
			nd.begun = true;
			std::deque<Msg> h = std::move(nd.held);
			for (Msg &m : h) {
				delivered++;
				nd.core->message(now, std::move(m));
			}
		});
		const uint64_t step = nodes[i].core->tick_ns();
		struct Ticker {
			static void go(World *w, int i, uint64_t step)
			{
				Node &nd = w->nodes[i];
				if (nd.power == Power::off)
					return;
				if (nd.power == Power::up) {
					w->mix(0x7c ^ (uint64_t)i);
					nd.core->tick(w->now);
				}
				w->at(w->now + step, [w, i, step] { go(w, i, step); });
			}
		};
		at(t0 + 1, [this, i, step] { Ticker::go(this, i, step); });
	}
	at(1000000000ULL, [this] { sweep(); });
}

// the client starts 1 s after the nodes (all started by then), and ticks every 50 ms
void World::add_client(std::vector<std::vector<int32_t>> prompts, int n_gen, int conc, double stall_ms)
{
	client_io = std::make_unique<ClientIo>(*this);
	client = std::make_unique<ClientCore>(*client_io, lay.N, 0, std::move(prompts), n_gen, conc,
					      (uint64_t)(stall_ms * 1e6), "client", 7300, rng.next());
	at(1000000000ULL, [this] { client->start(now); });
	struct Ticker {
		static void go(World *w)
		{
			w->client->tick(w->now);
			if (!w->client->stopped)
				w->at(w->now + 50000000ULL, [w] { go(w); });
		}
	};
	at(1000000001ULL, [this] { Ticker::go(this); });
}

void World::at(uint64_t t, std::function<void()> fn)
{
	queue.push(Event{ t, no++, std::move(fn) });
}

void World::run_until(uint64_t t, const std::function<bool()> &stop)
{
	while (!queue.empty() && queue.top().t <= t) {
		Event e = queue.top();
		queue.pop();
		now = e.t;
		e.fn();
		if (stop && stop())
			return;
	}
	now = t;
}

void World::log(const std::string &line)
{
	mix(std::hash<std::string>{}(line));
	if (line.find("WRONG") != std::string::npos || line.find("BUG") != std::string::npos)
		wrong.push_back(line);
	static const char *kinds[] = { "takes over", "drops a copy", "claims:", "loaded:", "primary -> copy",
				       "-> idle", "lost", "computed again", "no new steps", "unsettled", "adds a copy",
				       "not where it was thought", "copies seat", "gives up joining", "drops seat",
				       "keeps its seat", "steps down", "has not its state" };
	for (const char *k : kinds)
		if (line.find(k) != std::string::npos)
			counts[k]++;
	if (verbose)
		printf("%10.3f %s\n", now / 1e9, line.c_str());
}

void World::mix(uint64_t x)
{
	for (int i = 0; i < 8; i++) {
		hash ^= (x >> (8 * i)) & 0xff;
		hash *= 1099511628211ULL;
	}
}
