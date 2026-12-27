// A run's report: where it waits if it did not finish, its problems, its counts and its line of results.
#include <algorithm>
#include <format>
#include <print>
#include <set>

#include "simulator/run/report.h"

using namespace protocol;

namespace simulator {

PartCounts part_counts(const SimulatedCluster &sim)
{
	PartCounts p;
	for (const SimulatedNode &nd : sim.nodes) {
		p.incarnations_learnt += nd.store.counts.incarnations_learnt;
		p.rows_failed += nd.store.counts.rows_failed;
		p.storage_waited_ns += nd.machine.storage_waited_ns;
		p.rows_remote += nd.compute.counts.rows_remote;
		p.forgotten_answers += nd.compute.counts.forgotten_answers;
	}
	return p;
}

Result result_of(const SimulatedCluster &sim, const RunResult &r, int requests, uint64_t seed)
{
	// what is left at the end: the nodes there are, the shards none of them stores, the most shards one of them stores,
	// and whether a request can be computed by them
	const Layout &l = sim.env.layout;
	const std::set<int> there = sim.there();
	size_t most = 0;
	for (int n : there)
		most = std::max(most, sim.nodes[(size_t)n].store.shards.size());
	const Node::Counts c = sim.counts();
	const PartCounts p = part_counts(sim);
	Result out = { { "ok", std::format("{:d}", r.ok) },
		       { "seed", std::to_string(seed) },
		       { "nodes", std::to_string(l.N) },
		       { "shards", std::to_string(l.S) },
		       { "requests", std::to_string(requests) },
		       { "done", std::format("{:d}", r.done) },
		       { "t_end", std::format("{:.3f}", r.t_end) },
		       { "first", std::format("{:.3f}", r.first) },
		       { "total", std::format("{:.3f}", r.total) },
		       { "pause", std::format("{:.3f}", r.pause) },
		       { "moves", std::to_string(r.moves) },
		       { "delivered", std::to_string(sim.delivered) },
		       { "dropped", std::to_string(sim.net.dropped) },
		       { "mbytes", std::format("{:.1f}", sim.bytes / 1e6) },
		       { "events", std::to_string(sim.env.queue.events()) },
		       { "hash", std::format("{:016x}", sim.env.record.hash) },
		       { "alive", std::to_string(there.size()) },
		       { "unstored", std::to_string(sim.unstored(there)) },
		       { "possible", std::format("{:d}", sim.feasible(there)) },
		       { "most_stored", std::to_string(most) },
		       { "wrong", std::to_string(r.wrong) },
		       { "mem_mb", std::format("{:.1f}", sim.mem_most) },
		       { "datagrams_out", std::to_string(c.datagrams_out) },
		       { "mbytes_out", std::format("{:.1f}", c.bytes_out / 1e6) },
		       { "pieces_in", std::to_string(c.pieces_in) },
		       { "pieces_unused", std::to_string(c.pieces_unused) },
		       { "forgotten_answers", std::to_string(p.forgotten_answers) },
		       { "optimization_words", std::to_string(c.optimization_words) } };
	// what else came up: said only when there was any
	if (r.steps_held_back) {
		out.emplace_back("steps_held_back", std::to_string(r.steps_held_back));
		out.emplace_back("steps_unwritten", std::to_string(r.steps_unwritten));
	}
	if (p.storage_waited_ns)
		out.emplace_back("storage_waited_s", std::format("{:.3f}", p.storage_waited_ns / 1e9));
	if (p.rows_remote)	// steps of a stage that reads the tables whose rows came from another node
		out.emplace_back("rows_remote", std::to_string(p.rows_remote));
	if (p.rows_failed)	// reads of a step's rows that failed
		out.emplace_back("rows_failed", std::to_string(p.rows_failed));
	if (sim.net.to_unknown)		// what nodes could not send a requester whose address they had not learnt
		out.emplace_back("to_unknown", std::to_string(sim.net.to_unknown));
	if (sim.storages_wiped) {
		out.emplace_back("wiped", std::to_string(sim.storages_wiped));
		out.emplace_back("learnt", std::to_string(p.incarnations_learnt));
	}
	return out;
}

void report(const Oracle &oracle, const RunResult &r, const Result &result)
{
	if (!r.done)
		for (const std::string &s : oracle.waiting())
			std::println("  waiting: {}", s);
	for (const std::string &s : r.problems)
		std::println("  PROBLEM: {}", s);
	std::string line = "simulation-result:";
	for (const auto &[k, v] : result)
		line += " " + k + "=" + v;
	std::println("{}", line);
}

}	// namespace simulator
