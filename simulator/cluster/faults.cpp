// The faults a run is given (faults.h).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <iterator>
#include <map>
#include <utility>

#include "simulator/cluster/faults.h"

using namespace protocol;

namespace simulator {

namespace {

// the endpoints a fault is of: those named, and those that follow from the moment it is aimed at
struct Whom {
	std::set<int> named;
	std::set<int> shards;		// sQ
	int drawn = 0;			// ~K
	std::set<std::string> aimed;	// self, mate, mates, holder, holders
	bool known() const { return shards.empty() && drawn == 0 && aimed.empty(); }	// (before it falls)
	bool none() const { return named.empty() && known(); }
};

bool parse_whom(const SimulatedCluster &sim, const std::string &s, bool aimed, Whom &out)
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
		if (aimed && (item == "self" || item == "mate" || item == "mates" || item == "holder" || item == "holders"))
			out.aimed.insert(item);
		else if (item[0] == 's' && sscanf(item.c_str() + 1, "%d%n", &a, &k) == 1 && k + 1 == len && a >= 0 && a < sim.env.layout.S)
			out.shards.insert(a);
		else if (item[0] == '~' && sscanf(item.c_str() + 1, "%d%n", &a, &k) == 1 && k + 1 == len && a > 0)
			out.drawn = a;
		else if (item == "c")
			out.named.insert(at_order(0, sim.env.layout.N));
		else if (item == "r")
			for (size_t c = 0; c < sim.requesters.size(); c++)
				out.named.insert(sim.env.layout.N + (int)c);
		else if ((item[0] == 'c' || item[0] == 'r') && sscanf(item.c_str() + 1, "%d%n", &a, &k) == 1 && k + 1 == len)
			out.named.insert(item[0] == 'r' ? sim.env.layout.N + a : at_order(a, sim.env.layout.N));
		else if (k = -1, sscanf(item.c_str(), "%d-%d%n", &a, &b, &k) == 2 && k == len && a <= b)
			for (int x = a; x <= b; x++)
				out.named.insert(x);
		else if (k = -1, sscanf(item.c_str(), "%d%n", &a, &k) == 1 && k == len)
			out.named.insert(a);
		else
			return false;
		i = j + 1;
	}
	for (int x : out.named)
		if (!sim.net.is_endpoint(x))
			return false;
	return !out.none();
}

// ... as it falls: each that `may` (none: any may), with those before it
std::set<int> resolve(SimulatedCluster &sim, const Whom &w, const Moment &m, const std::function<bool(const std::set<int> &)> &may)
{
	std::set<int> out;
	const auto put = [&](int x) {
		if (out.insert(x).second && may && !may(out))
			out.erase(x);
	};
	for (int x : w.named)
		put(x);
	const auto those = [&](auto is) {
		std::vector<int> v;
		for (const SimulatedNode &nd : sim.nodes)
			if (nd.machine.power != Power::off && is(nd))
				v.push_back(nd.machine.id);
		return v;
	};
	const auto on = [](const SimulatedNode &nd, int q) { return !nd.machine.node->role() && nd.machine.node->shard() == q; };
	for (int q : w.shards)
		for (int x : those([&](const auto &nd) { return on(nd, q); }))
			put(x);
	if (!w.aimed.empty()) {
		int self = m.node;
		if (const std::vector<int> cs = sim.coordinators(); self < 0 && !cs.empty())
			self = cs.front();
		const int any = m.shard < 0 ? (int)(sim.rng_fault.next() % (uint64_t)sim.env.layout.S) : -1;
		const int of = m.shard < 0 ? any : m.shard, needs = m.needs < 0 ? any : m.needs;
		for (const std::string &a : w.aimed) {
			std::vector<int> v;
			if (a == "self" && self >= 0)
				v = { self };
			else if (a.starts_with("mate"))
				v = those([&](const auto &nd) { return nd.machine.id != self && on(nd, of); });
			else if (a.starts_with("holder"))
				v = those([&](const auto &nd) {
					return nd.machine.id != self &&
					       (nd.store.shards.count(needs) > 0 ||
						std::any_of(nd.store.flash.begin(), nd.store.flash.end(), [&](const auto &c) { return c.first.shard == needs; }));
				});
			if ((a == "mate" || a == "holder") && !v.empty())
				v = { v[sim.rng_fault.next() % v.size()] };
			for (int x : v)
				put(x);
		}
	}
	std::vector<int> others = those([&](const auto &nd) { return !out.count(nd.machine.id); });
	for (const size_t want = out.size() + (size_t)w.drawn; out.size() < want && !others.empty();) {
		const size_t j = sim.rng_fault.next() % others.size();
		put(others[j]);
		others.erase(others.begin() + (long)j);
	}
	return out;
}

// when: seconds, one time or two; from a moment, with one
struct When {
	std::optional<std::pair<Decision, bool>> moment;
	int k = 1;
	double t1 = 0, t2 = -1;
	bool span = false;
};

bool parse_when(const std::string &s, When &w)
{
	std::string times = s;
	if (s.starts_with("before-") || s.starts_with("after-")) {
		const size_t plus = s.find('+'), at = std::min(s.find('#'), plus);
		w.moment = Moment::named(s.substr(0, at));
		int end = -1;
		if (!w.moment)
			return false;
		if (const std::string no = s.substr(std::min(at, s.size()), plus - std::min(at, plus)); !no.empty() &&
		    (sscanf(no.c_str(), "#%d%n", &w.k, &end) != 1 || end != (int)no.size() || w.k < 1))
			return false;
		if (plus == std::string::npos)
			return true;
		times = s.substr(plus + 1);
	}
	const int n = sscanf(times.c_str(), "%lf-%lf", &w.t1, &w.t2);
	w.span = n == 2 && w.t2 > w.t1;
	return n >= 1;
}

// a fault as its spec has it: what it does, to whom, when
struct Fault {
	enum Kind { killrand, kill, restart, wipe, stop, freeze, corrupt, mute, forget, unread, cut, oneway };
	Kind kind = kill;
	Whom a, b;		// (a cut: its two sides, b none: a from everything else)
	When when;
	bool sparing = false;	// NODES/feasible
	// what a node of it loses (as can_lose asks): itself; or, back, its storage or what it has not written
	SimulatedCluster::Loss loss() const
	{
		using Loss = SimulatedCluster::Loss;
		return kind == wipe || kind == unread ? Loss::storage : kind == restart ? Loss::memory : Loss::node;
	}
};

// f read (false: it does not parse, or says what no such fault can be)
bool parse_fault(const SimulatedCluster &sim, const std::string &f, Fault &out)
{
	const size_t at = f.rfind('@');
	const size_t colon = f.find(':');
	When &when = out.when;
	if (at == std::string::npos || !parse_when(f.substr(at + 1), when))
		return false;
	const std::string kind = f.substr(0, std::min(colon, at));
	std::string arg = colon < at ? f.substr(colon + 1, at - colon - 1) : "";
	const bool aimed = when.moment.has_value();
	out.sparing = arg.ends_with("/feasible");
	if (out.sparing)
		arg.erase(arg.rfind('/'));
	static const std::map<std::string, Fault::Kind> kinds = { { "killrand", Fault::killrand }, { "kill", Fault::kill }, { "restart", Fault::restart },
								   { "wipe", Fault::wipe }, { "stop", Fault::stop }, { "freeze", Fault::freeze },
								   { "corrupt", Fault::corrupt }, { "mute", Fault::mute }, { "forget", Fault::forget }, { "unread", Fault::unread },
								   { "cut", Fault::cut },
								   { "oneway", Fault::oneway } };
	const auto k = kinds.find(kind);
	if (k == kinds.end())
		return false;
	out.kind = k->second;
	Whom &a = out.a, &b = out.b;
	if (out.kind == Fault::killrand)
		a.drawn = (int)(atof(arg.c_str()) * sim.env.layout.N + 0.5);
	else if (out.kind == Fault::cut || out.kind == Fault::oneway) {
		const size_t bar = arg.find('|');
		if (!parse_whom(sim, arg.substr(0, bar), aimed, a) || (bar != std::string::npos && !parse_whom(sim, arg.substr(bar + 1), aimed, b)) ||
		    (out.kind == Fault::oneway && b.none()))
			return false;
	} else {
		// a node fault takes a set of nodes, each the same at once (kill:0-3,7@60); one that does not parse, or names a
		// requester where a requester has no such fault, is refused rather than read as its first number
		if (!parse_whom(sim, arg, aimed, a) ||
		    (out.kind != Fault::kill && out.kind != Fault::stop && !a.named.empty() && *a.named.rbegin() >= sim.env.layout.N))
			return false;
		const bool ends = out.kind == Fault::restart || out.kind == Fault::wipe || out.kind == Fault::stop || out.kind == Fault::freeze;
		if (ends && !when.span)
			return false;
	}
	return true;
}

// fault put on sim's queue, or waiting for its moment
void arrange(SimulatedCluster *sim, const Fault &fault)
{
	const When when = fault.when;
	const Whom a = fault.a, b = fault.b;
	const bool sparing = fault.sparing, aimed = when.moment.has_value();
	std::function<void(const std::set<int> &, const std::set<int> &)> begins, ends;
	const auto each = [](auto fn) {
		return [fn](const std::set<int> &xs, const std::set<int> &) {
			for (int x : xs)
				fn(x);
		};
	};
	switch (fault.kind) {
	case Fault::killrand:
		begins = [sim](const std::set<int> &xs, const std::set<int> &) {
			for (int x : xs)
				sim->power_off(x);
			sim->net_changed();
		};
		break;
	case Fault::kill:
	case Fault::restart:
	case Fault::wipe: {
		const bool back = fault.kind != Fault::kill, wiped = fault.kind == Fault::wipe;
		begins = [sim, back, wiped](const std::set<int> &xs, const std::set<int> &) {
			for (int x : xs) {
				sim->power_off(x, back);
				if (wiped)
					sim->wipe(x);
			}
			sim->net_changed();
		};
		if (back)
			ends = each([sim, wiped](int x) { sim->restart(x, wiped); });
		break;
	}
	case Fault::stop:
	case Fault::freeze:
		begins = each([sim, frozen = fault.kind == Fault::freeze](int x) { sim->stop(x, frozen); });
		ends = each([sim](int x) { sim->resume(x); });
		break;
	case Fault::corrupt:	// a broken node, to check the checks: its KV caches are no longer what they were
		begins = each([sim](int x) { sim->corrupt(x); });
		break;
	case Fault::mute:	// a broken node, to check the checks: it copies its KV cache when asked and never gives the copy
		begins = each([sim](int x) { sim->mute(x); });
		break;
	case Fault::forget:	// a broken storage, to check the checks: the logs it was given are gone, its node not told
		begins = each([sim](int x) {
			sim->nodes[(size_t)x].store.forget_logs();
			sim->log("simulation: node " + std::to_string(x) + "'s storage loses the logs it was given");
		});
		break;
	case Fault::unread:	// a storage's own fault: a read of a log it holds fails (FakeStorage::unread_next)
		begins = each([sim](int x) { sim->nodes[(size_t)x].store.unread_next(); });
		break;
	case Fault::cut:
	case Fault::oneway: {
		const bool one = fault.kind == Fault::oneway;
		auto id = std::make_shared<int>(-1);
		const bool rest = b.none(), for_good = !when.span, known = a.known() && b.known();
		begins = [=](const std::set<int> &xs, const std::set<int> &of) {
			std::set<int> ys;	// (one drawn on both sides is on the first)
			std::set_difference(of.begin(), of.end(), xs.begin(), xs.end(), std::inserter(ys, ys.end()));
			if (xs.empty() || (!rest && ys.empty()))	// (aimed at nodes there are none of: nothing)
				return;
			*id = sim->add_cut(xs, known ? of : ys, one, for_good);
			if (!known) {
				std::string s;
				for (const std::set<int> *side : { &xs, &std::as_const(ys) })
					for (int x : *side)
						s += (x == *side->begin() ? side == &xs ? "" : "|" : ",") + std::to_string(x);
				sim->log(std::format("simulation: cut {} is {}:{}", *id, one ? "oneway" : "cut", s));
			}
		};
		if (when.span)
			ends = [sim, id](const std::set<int> &, const std::set<int> &) {
				if (*id >= 0)
					sim->remove_cut(*id);
			};
		break;
	}
	}
	const SimulatedCluster::Loss loss = fault.loss();
	const std::function<bool(const std::set<int> &)> may = [=](const std::set<int> &xs) { return sim->can_lose(xs, loss); };
	// it begins and ends; whom it is of settled as it begins
	const auto falls = [=](uint64_t from, const Moment &m) {
		auto of = std::make_shared<std::pair<std::set<int>, std::set<int>>>();
		const auto on = [&](double t, std::function<void()> fn) {
			sim->faults_until = std::max(sim->faults_until, from + s_ns(t));
			sim->env.queue.at(from + s_ns(t), [sim, fn = std::move(fn)] {
				if (!sim->counterfactual)
					fn();
			});
		};
		on(when.t1, [=] {
			*of = { resolve(*sim, a, m, sparing ? may : nullptr), resolve(*sim, b, m, nullptr) };
			begins(of->first, of->second);
		});
		if (ends)
			on(when.t2, [=] { ends(of->first, of->second); });
	};
	if (aimed)
		sim->moments.at(when.moment->first, when.moment->second, when.k, [=](const Moment &m) { falls(sim->env.queue.now, m); });
	else
		falls(0, Moment{});
}

}	// namespace

// In a counterfactual (SimulatedCluster::counterfactual) nothing more happens.
bool schedule(SimulatedCluster *sim, const std::string &f)
{
	Fault fault;
	if (!parse_fault(*sim, f, fault))
		return false;
	arrange(sim, fault);
	return true;
}

}	// namespace simulator
