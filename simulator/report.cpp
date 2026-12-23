// A run's report: where it waits if it did not finish, its problems, its counts and its line of results.
#include <algorithm>
#include <format>
#include <print>

#include "simulator/report.h"

using namespace protocol;

namespace simulator {

void report(const SimulatedCluster &sim, const Oracle &oracle, const RunResult &r, int requests, uint64_t seed)
{
	if (!r.done)
		for (const std::string &s : oracle.waiting())
			std::println("  waiting: {}", s);
	for (const std::string &s : r.problems)
		std::println("  PROBLEM: {}", s);
	// What is left at the end, as the simulation sees it: the nodes that take part (on, and not cut off from every other
	// endpoint for good; takes_part), the shards none of them stores, the most shards one of them stores. A request can
	// be computed if and only if there is a node for every shard and one more for the coordinator's role, every shard is
	// still stored, and a node that takes part holds the tables of every stage that reads some (Layout::holds_tables)
	const Layout &l = sim.world.layout;
	int alive = 0, unstored = 0;
	std::vector<char> held_by((size_t)l.G, 0), has((size_t)l.S, 0);
	size_t most = 0;
	for (int n = 0; n < l.N; n++)
		if (sim.takes_part(n)) {
			alive++;
			for (int g : l.table_stages)
				held_by[(size_t)g] = held_by[(size_t)g] || sim.nodes[(size_t)n].store.tables.count(g);
			most = std::max(most, sim.nodes[(size_t)n].store.shards.size());
			for (int q : sim.nodes[(size_t)n].store.shards)
				has[(size_t)q] = 1;
		}
	for (int q = 0; q < l.S; q++)
		unstored += !has[(size_t)q];
	bool tables = true;
	for (int g : l.table_stages)
		tables = tables && held_by[(size_t)g];
	// anything wrong, whether or not the run completed: a line logged WRONG, a token a requester has that is not the
	// reference's
	int wrong = (int)sim.world.wrong.size();
	for (const auto &[k, out] : r.tokens) {
		const std::vector<int32_t> &ref = sim.world.refs.at(k).tokens;
		for (size_t i = 0; i < out.size(); i++)
			wrong += i >= ref.size() || out[i] != ref[i];
	}
	const Node::Counts c = sim.counts();
	std::string storage;	// the storage's checkpoints and what else came up: said only when there were any
	if (sim.checkpoints_lost || sim.world.checkpoints_refused || sim.world.read_back_ns)
		storage = std::format(" checkpoints_lost={} checkpoints_refused={} read_back_s={:.3f}", sim.checkpoints_lost,
				      sim.world.checkpoints_refused, sim.world.read_back_ns / 1e9);
	if (sim.world.storage_waited_ns)
		storage += std::format(" storage_waited_s={:.3f}", sim.world.storage_waited_ns / 1e9);
	if (sim.world.rows_remote)	// steps of a stage that reads the tables whose rows came from another node
		storage += " rows_remote=" + std::to_string(sim.world.rows_remote);
	if (sim.net.to_unknown)		// what nodes could not send a requester whose address they had not learnt
		storage += " to_unknown=" + std::to_string(sim.net.to_unknown);
	if (sim.storages_wiped)
		storage += std::format(" wiped={} learnt={}", sim.storages_wiped, sim.world.incarnations_learnt);
	std::println("simulation-result: ok={:d} seed={} nodes={} shards={} requests={} done={:d} t_end={:.3f} first={:.3f} total={:.3f} "
		     "pause={:.3f} recomputations={} needless={} admissions={} take_overs={} moves={} delivered={} dropped={} mbytes={:.1f} events={} hash={:016x} "
		     "alive={} unstored={} possible={:d} most_stored={} wrong={} mem_mb={:.1f} datagrams_out={} mbytes_out={:.1f} "
		     "pieces_in={} pieces_unused={} forgotten_answers={} checkpoints_completed={}{}",
		     r.ok, seed, l.N, l.S, requests, r.done, r.t_end, r.first, r.total, r.pause, r.recomputations, r.needless, r.admissions, r.take_overs, r.moves,
		     sim.delivered, sim.net.dropped, sim.bytes / 1e6, sim.world.queue.events(), sim.world.hash, alive, unstored,
		     alive >= l.S + 1 && unstored == 0 && tables, most, wrong, sim.mem_most, c.datagrams_out, c.bytes_out / 1e6,
		     c.pieces_in, c.pieces_unused, sim.world.forgotten_answers, r.checkpoints_completed, storage);
}

}	// namespace simulator
