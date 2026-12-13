// The faults: on the hosts (a node's power off, its restart, a node stopped and going on), on the network
// (FakeNet's: a switch down, cuts), and those a run is given (--fault SPEC), put on the scheduler's queue.
//   kill:N@T, restart:N@T1-T2 (off at T1, its process starts again at T2), stop:N@T1-T2,
//   cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other, both
//   reach the rest; no T2: for good), oneway:SET|SET@T1-T2 (what the first set sends the second is
//   lost; a connection between them does not work, its acknowledgements lost), domain:D@T1-T2 (domain D's
//   access switch down: its nodes reach none, nor one another; no T2: for good), core@T1-T2, killrand:F@T (a fraction F of the nodes, drawn then from those not off),
//   corrupt:N@T (node N's states changed: the checks must say so), wipe:N@T1-T2 (as restart, its storage
//   wiped: its incarnation and checkpoints gone, its shards there again)
//   SET: nodes and ranges of nodes, "c" for every client, "cI" for client I: 0-15,40,c
#include <cstdio>
#include <cstdlib>

#include "simulator/simulate.h"

static bool parse_set(const Simulation &sim, const std::string &s, std::set<int> &out)
{
	size_t i = 0;
	while (i < s.size()) {
		size_t j = s.find(',', i);
		if (j == std::string::npos)
			j = s.size();
		const std::string item = s.substr(i, j - i);
		int a, b;
		if (item == "c")
			for (size_t c = 0; c < sim.clients.size(); c++)
				out.insert(sim.lay.N + (int)c);
		else if (item[0] == 'c' && sscanf(item.c_str() + 1, "%d", &a) == 1)
			out.insert(sim.lay.N + a);
		else if (sscanf(item.c_str(), "%d-%d", &a, &b) == 2)
			for (int x = a; x <= b; x++)
				out.insert(x);
		else if (sscanf(item.c_str(), "%d", &a) == 1)
			out.insert(a);
		else
			return false;
		i = j + 1;
	}
	for (int x : out)
		if (!sim.net.is_endpoint(x))
			return false;
	return !out.empty();
}

// `last`: the latest time anything of it happens. In a counterfactual (Simulation::frozen) nothing more
// happens.
bool schedule(Simulation *sim, const std::string &f, double &last)
{
	const size_t at = f.rfind('@');
	const size_t colon = f.find(':');
	if (at == std::string::npos)
		return false;
	const std::string kind = f.substr(0, std::min(colon, at));
	const std::string arg = colon < at ? f.substr(colon + 1, at - colon - 1) : "";
	double t1 = 0, t2 = -1;
	const int nt = sscanf(f.c_str() + at + 1, "%lf-%lf", &t1, &t2);
	if (nt < 1)
		return false;
	const int n = atoi(arg.c_str());
	const bool span = nt == 2 && t2 > t1;
	auto on = [sim](double t, std::function<void()> fn) {
		sim->at(s_ns(t), [sim, fn = std::move(fn)] {
			if (!sim->frozen)
				fn();
		});
	};
	const bool node = kind == "kill" || kind == "restart" || kind == "wipe" || kind == "stop" || kind == "corrupt";
	if (node && (n < 0 || n >= sim->lay.N))
		return false;
	last = std::max(last, span ? t2 : t1);
	if (kind == "kill")
		on(t1, [sim, n] { sim->power_off(n); });
	else if ((kind == "restart" || kind == "wipe") && span) {
		const bool wiped = kind == "wipe";
		on(t1, [sim, n] { sim->power_off(n); });
		on(t2, [sim, n, wiped] { sim->restart(n, wiped); });
	} else if (kind == "stop" && span) {
		on(t1, [sim, n] { sim->stop(n); });
		on(t2, [sim, n] { sim->resume(n); });
	} else if (kind == "domain" && (nt == 1 || span)) {
		on(t1, [sim, n] { sim->set_domain_down(n, true); });
		if (span)
			on(t2, [sim, n] { sim->set_domain_down(n, false); });
	} else if (kind == "core" && span) {
		on(t1, [sim] { sim->set_core(true); });
		on(t2, [sim] { sim->set_core(false); });
	} else if (kind == "cut" || kind == "oneway") {
		std::set<int> a, b;
		const size_t bar = arg.find('|');
		if (!parse_set(*sim, arg.substr(0, bar), a) || (bar != std::string::npos && !parse_set(*sim, arg.substr(bar + 1), b)))
			return false;
		const bool one = kind == "oneway";
		if (one && b.empty())
			return false;
		auto id = std::make_shared<int>(-1);
		on(t1, [sim, a, b, id, one] { *id = sim->add_cut(a, b, one); });
		if (span)
			on(t2, [sim, id] {
				if (*id >= 0)
					sim->remove_cut(*id);
			});
	} else if (kind == "corrupt")	// a broken node, to check the checks: its states are no longer what they were
		on(t1, [sim, n] {
			for (auto &[k, st] : sim->nodes[n].compute.states)
				st.hash ^= 1;
			sim->log("simulation: node " + std::to_string(n) + "'s states corrupted");
		});
	else if (kind == "killrand") {
		const double frac = atof(arg.c_str());
		on(t1, [sim, frac] {
			std::vector<int> up;
			for (int i = 0; i < sim->lay.N; i++)
				if (sim->nodes[i].power != Power::off)
					up.push_back(i);
			const int k = (int)(frac * sim->lay.N + 0.5);
			for (int i = 0; i < k && !up.empty(); i++) {
				const size_t j = sim->rng_fault.next() % up.size();
				sim->power_off(up[j]);
				up.erase(up.begin() + (long)j);
			}
		});
	} else
		return false;
	return true;
}

void Simulation::power_off(int n)
{
	Node &nd = nodes[n];
	if (nd.power == Power::off)
		return;
	nd.power = Power::off;
	deaths_at[n] = now;
	shard_at_death[n] = nd.protocol ? nd.protocol->shard : -1;
	nd.life++;
	nd.held.clear();
	nd.on_resume.clear();
	nd.compute = FakeCompute{};
	checkpoints_lost += nd.store.lose_unwritten();	// what its storage had not written is lost
	net.gone(n);	// its connections go with it, and what they held
	fault();
	log("simulation: node " + std::to_string(n) + " off (was on shard " + std::to_string(shard_at_death[n]) + ")");
	net_changed();
}

void Simulation::restart(int n, bool wiped)
{
	if (nodes[n].power != Power::off)
		return;
	fault();
	log("simulation: node " + std::to_string(n) + " restarts" + (wiped ? ", its storage wiped" : ""));
	if (wiped) {	// what the protocol keeps there: its incarnation, its checkpoints (its shards are there again)
		storages_wiped++;
		nodes[n].incarnation = 0;
		nodes[n].store.flash.clear();
	}
	start_node(n);
}

void Simulation::stop(int n)
{
	if (nodes[n].power != Power::up)
		return;
	nodes[n].power = Power::stopped;
	stopped_at[n] = now;
	fault();
	log("simulation: node " + std::to_string(n) + " stopped");
	net_changed();
}

void Simulation::resume(int n)
{
	Node &nd = nodes[n];
	if (nd.power != Power::stopped)
		return;
	nd.power = Power::up;
	fault();
	log("simulation: node " + std::to_string(n) + " runs again");
	std::deque<Msg> h = std::move(nd.held);
	nd.held.clear();
	for (Msg &m : h)
		take(n, std::move(m));
	std::vector<std::function<void()>> r = std::move(nd.on_resume);
	nd.on_resume.clear();
	for (auto &fn : r)
		fn();
	net_changed();
}

void Simulation::set_domain_down(int d, bool down)
{
	net.set_domain_down(d, down);
	fault();
	net_changed();
}

void Simulation::set_core(bool down)
{
	net.set_core(down);
	fault();
	net_changed();
}

int Simulation::add_cut(std::set<int> a, std::set<int> b, bool oneway)
{
	const int id = net.add_cut(std::move(a), std::move(b), oneway);
	fault();
	net_changed();
	return id;
}

void Simulation::remove_cut(int id)
{
	net.remove_cut(id);
	fault();
	net_changed();
}
