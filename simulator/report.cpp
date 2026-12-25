// A run's report: where it waits if it did not finish, its problems, its recomputations not needed, its counts and its
// line of results.
#include <algorithm>
#include <format>
#include <print>
#include <set>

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
	for (const Oracle::Needless &n : oracle.needless)
		std::println("  not needed: at {:.3f} request {} computed again (attempt {}), though it could go on", n.t / 1e9, n.request, n.attempt);
	// what is left at the end: the nodes there are, the shards none of them stores, the most shards one of them stores,
	// and whether a request can be computed by them
	const Layout &l = sim.world.layout;
	const std::set<int> there = oracle.truth.there();
	size_t most = 0;
	for (int n : there)
		most = std::max(most, sim.nodes[(size_t)n].store.shards.size());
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
		     sim.delivered, sim.net.dropped, sim.bytes / 1e6, sim.world.queue.events(), sim.world.hash, there.size(), oracle.truth.unstored(there),
		     oracle.truth.feasible(there), most, r.wrong, sim.mem_most, c.datagrams_out, c.bytes_out / 1e6,
		     c.pieces_in, c.pieces_unused, sim.world.forgotten_answers, r.checkpoints_completed, storage);
}

}	// namespace simulator
