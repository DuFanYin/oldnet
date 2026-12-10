#include "swarm/drill/world.h"

#include <cstdio>

World::World(const Layout &l, const NetConfig &n, const FakeConfig &f, uint64_t seed) : lay(l), net(n), fc(f), rng(seed)
{
	nodes.resize(lay.N);
	deaths_at.assign(lay.N, 0);
	stored = lay.stores;
	flash.resize(lay.N);
	for (int i = 0; i < lay.N; i++)
		nodes[i].io = std::make_unique<NodeIo>(*this, i);
	for (int i = 0; i < lay.N; i++)		// each node starts at a time of its own within 100 ms
		at(rng.next() % 100000000ULL, [this, i] { start_node(i); });
	at(1000000000ULL, [this] { sweep(); });
}

// a node's process starts: its memory empty, its storage as it is. It reads its home seat's share.
void World::start_node(int n)
{
	Node &nd = nodes[n];
	nd.inc++;
	const uint64_t life = ++nd.life;
	nd.power = Power::up;
	nd.fake = Fake{};
	nd.on_resume.clear();
	nd.core = std::make_unique<Core>(lay, n, *nd.io);
	std::vector<SaveHeld> saved;
	for (const auto &[k, v] : flash[n])
		saved.push_back(SaveHeld{ std::get<0>(k), std::get<1>(k), std::get<2>(k), v.second });
	nd.core->start(now, nd.inc, stored[n], saved);
	std::deque<Msg> h = std::move(nd.held);
	nd.held.clear();
	for (Msg &m : h) {
		delivered++;
		nd.core->message(now, std::move(m));
	}
	struct Ticker {
		static void go(World *w, int i, uint64_t life)
		{
			Node &nd = w->nodes[i];
			if (nd.life != life || nd.power == Power::off)
				return;
			if (nd.power == Power::up) {
				w->mix(0x7c ^ (uint64_t)i);
				nd.core->tick(w->now);
			}
			w->at(w->now + nd.core->tick_ns(), [w, i, life] { go(w, i, life); });
		}
	};
	at(now + 1 + rng.next() % nd.core->tick_ns(), [this, n, life] { Ticker::go(this, n, life); });
}

int World::add_client(uint32_t conv, std::vector<int32_t> prompt, int n_gen, double t_start_s, bool inherit)
{
	const int i = (int)clients.size();
	if (!refs.count(conv))
		refs[conv] = reference(conv, prompt, n_gen);
	clients.emplace_back();
	clients[i].io = std::make_unique<ClientIo>(*this, lay.N + i);
	clients[i].t_start = (uint64_t)(t_start_s * 1e9);
	at(clients[i].t_start, [this, i, conv, prompt = std::move(prompt), n_gen, inherit] {
		if (frozen)
			return;
		std::vector<int32_t> have;
		std::vector<uint64_t> when;
		if (inherit)		// a delegate takes over with the tokens the user has
			for (const Cl &o : clients)
				if (o.c && o.c->conv == conv && o.c->out.size() > have.size()) {
					have = o.c->out;
					when = o.c->tok_t;
				}
		clients[i].c = std::make_unique<Client>(lay, *clients[i].io, lay.N + i, conv, prompt, n_gen, have);
		log("drill: client " + std::to_string(lay.N + i) + " starts conversation " + std::to_string(conv) +
		    (inherit ? " (with " + std::to_string(have.size()) + " tokens)" : ""));
		clients[i].c->blind = fc.blind;
		clients[i].c->on_startover = [this, i](const std::vector<int> &seats) { return on_startover(i, seats); };
		clients[i].c->start(now);
		if (inherit)
			clients[i].c->tok_t = when;	// when the user got them
		struct Ticker {
			static void go(World *w, int i)
			{
				w->mix(0xc1 ^ (uint64_t)i);
				w->clients[i].c->no_startover = w->frozen || w->never_startover;
				w->clients[i].c->tick(w->now);
				w->at(w->now + w->clients[i].c->tick_ns(), [w, i] { go(w, i); });
			}
		};
		Ticker::go(this, i);
	});
	return i;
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
	if (line.find("WRONG") != std::string::npos)
		wrong.push_back(line);
	static const char *kinds[] = { "starts over", "assigns node", "assigned to seat", "a dead end", "takes node",
				       "drops its state", "ready on seat", "could not read", "follows round" };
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
