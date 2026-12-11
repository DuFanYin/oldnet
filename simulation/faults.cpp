// The faults a run is given (--fault SPEC), put on the world's queue.
//   kill:N@T, restart:N@T1-T2 (off at T1, its process starts again at T2), stop:N@T1-T2,
//   cut:SET@T1-T2 (SET from everything else), cut:SET|SET@T1-T2 (the two sets from each other, both
//   reach the rest; no T2: for good), oneway:SET|SET@T1-T2 (what the first set sends the second is
//   lost; a connection between them does not work, its acknowledgements lost), leaf:L@T1-T2,
//   core@T1-T2, killrand:F@T (a fraction F of the nodes, drawn then from those not off),
//   corrupt:N@T (node N's states changed: the checks must say so), wipe:N@T1-T2 (as restart, its storage
//   wiped: its incarnation and checkpoints gone, its shards there again; P5)
//   SET: nodes and ranges of nodes, "c" for every client, "cI" for client I: 0-15,40,c
#include <cstdio>
#include <cstdlib>

#include "simulation/simulation.h"

static bool parse_set(const World &w, const std::string &s, std::set<int> &out)
{
	size_t i = 0;
	while (i < s.size()) {
		size_t j = s.find(',', i);
		if (j == std::string::npos)
			j = s.size();
		const std::string item = s.substr(i, j - i);
		int a, b;
		if (item == "c")
			for (size_t c = 0; c < w.clients.size(); c++)
				out.insert(w.lay.N + (int)c);
		else if (item[0] == 'c' && sscanf(item.c_str() + 1, "%d", &a) == 1)
			out.insert(w.lay.N + a);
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
		if (!w.is_endpoint(x))
			return false;
	return !out.empty();
}

// `last`: the latest time anything of it happens. In a counterfactual (World::frozen) nothing more
// happens.
bool schedule(World &w, const std::string &f, double &last)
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
	World *W = &w;
	auto on = [W](double t, std::function<void()> fn) {
		W->at(ns(t), [W, fn = std::move(fn)] {
			if (!W->frozen)
				fn();
		});
	};
	const bool node = kind == "kill" || kind == "restart" || kind == "wipe" || kind == "stop" || kind == "corrupt";
	if (node && (n < 0 || n >= w.lay.N))
		return false;
	last = std::max(last, span ? t2 : t1);
	if (kind == "kill")
		on(t1, [W, n] { W->power_off(n); });
	else if ((kind == "restart" || kind == "wipe") && span) {
		const bool wiped = kind == "wipe";
		on(t1, [W, n] { W->power_off(n); });
		on(t2, [W, n, wiped] { W->restart(n, wiped); });
	} else if (kind == "stop" && span) {
		on(t1, [W, n] { W->stop(n); });
		on(t2, [W, n] { W->resume(n); });
	} else if (kind == "leaf" && span) {
		on(t1, [W, n] { W->set_leaf(n, true); });
		on(t2, [W, n] { W->set_leaf(n, false); });
	} else if (kind == "core" && span) {
		on(t1, [W] { W->set_core(true); });
		on(t2, [W] { W->set_core(false); });
	} else if (kind == "cut" || kind == "oneway") {
		std::set<int> a, b;
		const size_t bar = arg.find('|');
		if (!parse_set(w, arg.substr(0, bar), a) || (bar != std::string::npos && !parse_set(w, arg.substr(bar + 1), b)))
			return false;
		const bool one = kind == "oneway";
		if (one && b.empty())
			return false;
		auto id = std::make_shared<int>(-1);
		on(t1, [W, a, b, id, one] { *id = W->add_cut(a, b, one); });
		if (span)
			on(t2, [W, id] {
				if (*id >= 0)
					W->remove_cut(*id);
			});
	} else if (kind == "corrupt")	// a broken node, to check the checks: its states are no longer what they were
		on(t1, [W, n] {
			for (auto &[k, st] : W->nodes[n].fake.states)
				st.hash ^= 1;
			W->log("simulation: node " + std::to_string(n) + "'s states corrupted");
		});
	else if (kind == "killrand") {
		const double frac = atof(arg.c_str());
		on(t1, [W, frac] {
			std::vector<int> up;
			for (int i = 0; i < W->lay.N; i++)
				if (W->nodes[i].power != Power::off)
					up.push_back(i);
			const int k = (int)(frac * W->lay.N + 0.5);
			for (int i = 0; i < k && !up.empty(); i++) {
				const size_t j = W->rng_fault.next() % up.size();
				W->power_off(up[j]);
				up.erase(up.begin() + (long)j);
			}
		});
	} else
		return false;
	return true;
}
