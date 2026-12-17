// The faults a run is given (--fault SPEC), put on the scheduler's queue as the world's (world.h: on the hosts,
// a node's power off, its restart, a node stopped and going on; on the network, FakeNetwork's: a switch down, cuts).
//   kill:NODES@T, restart:NODES@T1-T2 (off at T1, its process starts again at T2), stop:NODES@T1-T2,
//   cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other, both
//   reach the rest; no T2: for good), oneway:SET|SET@T1-T2 (what the first set sends the second is
//   lost; a connection between them does not work, its acknowledgements lost), domain:D@T1-T2 (domain D's
//   access switch down: its nodes reach none, nor one another; no T2: for good), core@T1-T2, killrand:F@T (a fraction F of the nodes, drawn then from those not off),
//   corrupt:NODES@T (the nodes' states changed: the checks must say so), wipe:NODES@T1-T2 (as restart, its storage
//   wiped: its incarnation and checkpoints gone, its shards there again)
//   SET: nodes and ranges of nodes (a node's number is its device: its client too), "c" for the node of each request's
//   first client (layout_first_client: the one the layout spares first in the request's order), "cI" for request
//   I + 1's, "r" for every requester, "rI" for requester I: 0-15,40,c. NODES: a SET of nodes only, "c" and "cI" among
//   them (each one the same at once: kill:0-3,7@60). A SPEC whose nodes or set do not parse is refused, not cut short.
#include <cstdio>
#include <cstdlib>

#include "protocol/succession.h"
#include "simulator/runs/simulate.h"

using namespace base;
using namespace protocol;

namespace simulator {

static bool parse_set(const World &sim, const std::string &s, std::set<int> &out)
{
	size_t i = 0;
	while (i < s.size()) {
		size_t j = s.find(',', i);
		if (j == std::string::npos)
			j = s.size();
		const std::string item = s.substr(i, j - i);
		// each item whole: "3x" is not node 3, and "5-3" is no range
		const int len = (int)item.size();
		int a, b, k = -1;
		if (item == "c" || item == "r")
			for (size_t c = 0; c < sim.requesters.size(); c++)
				out.insert(item == "r" ? 2 * sim.lay.N + (int)c : layout_first_client(sim.lay, (uint32_t)c + 1));
		else if ((item[0] == 'c' || item[0] == 'r') && sscanf(item.c_str() + 1, "%d%n", &a, &k) == 1 && k + 1 == len)
			out.insert(item[0] == 'r' ? 2 * sim.lay.N + a : layout_first_client(sim.lay, (uint32_t)a + 1));
		else if (k = -1, sscanf(item.c_str(), "%d-%d%n", &a, &b, &k) == 2 && k == len && a <= b)
			for (int x = a; x <= b; x++)
				out.insert(x);
		else if (k = -1, sscanf(item.c_str(), "%d%n", &a, &k) == 1 && k == len)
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

// `last`: the latest time anything of it happens. In a counterfactual (WorldEnvironment::frozen) nothing more
// happens.
bool schedule(World *sim, const std::string &f, double &last)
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
	char *end = nullptr;
	const int n = (int)strtol(arg.c_str(), &end, 10);	// domain:D: one number, the whole of it
	if (kind == "domain" && (arg.empty() || *end))
		return false;
	const bool span = nt == 2 && t2 > t1;
	auto on = [sim](double t, std::function<void()> fn) {
		sim->at(s_ns(t), [sim, fn = std::move(fn)] {
			if (!sim->frozen)
				fn();
		});
	};
	// a node fault takes a set of nodes, each the same at once (kill:0-3,7@60); one that does not parse, or names a
	// client, is refused rather than read as its first number
	const bool node = kind == "kill" || kind == "restart" || kind == "wipe" || kind == "stop" || kind == "corrupt";
	std::set<int> ns;
	if (node && (!parse_set(*sim, arg, ns) || *ns.begin() < 0 || *ns.rbegin() >= sim->lay.N))
		return false;
	last = std::max(last, span ? t2 : t1);
	if (kind == "kill")
		on(t1, [sim, ns] {
			for (int x : ns)
				sim->power_off(x);
		});
	else if ((kind == "restart" || kind == "wipe") && span) {
		const bool wiped = kind == "wipe";
		on(t1, [sim, ns] {
			for (int x : ns)
				sim->power_off(x);
		});
		on(t2, [sim, ns, wiped] {
			for (int x : ns)
				sim->restart(x, wiped);
		});
	} else if (kind == "stop" && span) {
		on(t1, [sim, ns] {
			for (int x : ns)
				sim->stop(x);
		});
		on(t2, [sim, ns] {
			for (int x : ns)
				sim->resume(x);
		});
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
		on(t1, [sim, ns] {
			for (int x : ns) {
				sim->nodes[x].compute.corrupt();
				sim->log("simulation: node " + std::to_string(x) + "'s states corrupted");
			}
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

}	// namespace simulator
