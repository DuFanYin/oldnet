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
	static const char *names[] = { "request", "value", "pull", "record", "poll", "assign", "kv_cache_ask", "kv_cache", "relay", "checkpoint" };
	std::string kinds;
	for (const auto &[k, v] : sim.by_kind)
		kinds += std::string(" ") + (k >= 100 && k < 110 ? names[k - 100] : "?") + "=" + std::to_string(v);
	std::println("messages:{}", kinds);
	static const char *whys[] = { "periodic", "poll", "no", "refuse", "of", "versions", "versions2", "digest", "ready" };
	std::string recs;
	for (const auto &[k, v] : sim.records)
		recs += std::string(" ") + (k < 9 ? whys[k] : "?") + "=" + std::to_string(v.first) + "/" +
			std::to_string(v.second) + "B";
	std::println("records:{}", recs);
	std::println("directories: stale {:.3f}% on average, {:.3f}% at most (looked at {} times)",
	       sim.stale_looks ? 100 * sim.stale_sum / (double)sim.stale_looks : 0.0, 100 * sim.stale_most,
	       sim.stale_looks);
	std::string why;
	for (const auto &[k, v] : r.why)
		why += " \"" + k + "\"=" + std::to_string(v);
	// What is left at the end, as the simulation sees it: the nodes that take part (on, and not cut off from
	// every other endpoint for good; takes_part, as the end checks), the shards
	// none of them stores, the most shards one of them stores. The requests can be completed if and only if
	// there is a node for every shard, every shard is still stored, and a node that takes part holds the
	// tables of every stage that reads some (Layout::holds_tables: the simulation's stage 0 reads their rows).
	int alive = 0, unstored = 0;
	std::vector<char> held_by(sim.layout.G, 0);
	size_t most = 0;
	std::vector<char> has(sim.layout.S, 0);
	for (int n = 0; n < sim.layout.N; n++)
		if (sim.takes_part(n)) {
			alive++;
			for (int g : sim.layout.table_stages)
				held_by[g] = held_by[g] || sim.layout.holds_tables(n, g);
			most = std::max(most, sim.nodes[n].store.shards.size());
			for (int q : sim.nodes[n].store.shards)
				has[q] = 1;
		}
	for (int q = 0; q < sim.layout.S; q++)
		unstored += !has[q];
	bool tables = true;
	for (int g : sim.layout.table_stages)
		tables = tables && held_by[g];
	// anything wrong, whether or not the run completed: a line logged WRONG, a token a requester or a coordinator
	// has that is not the reference's
	int wrong = (int)sim.wrong.size();
	auto count_wrong = [&](uint32_t k, const std::vector<int32_t> &out) {
		const auto &ref = sim.refs.at(k).tokens;
		for (size_t i = 0; i < out.size(); i++)
			wrong += i >= ref.size() || out[i] != ref[i];
	};
	for (const auto &q : sim.requesters)
		if (q.r)
			count_wrong(q.r->request_id, q.r->tokens().out());
	for (const Coordinator *c : sim.all_coordinators())
		count_wrong(c->request_id, c->tokens().out());
	// the most bytes of values a node's protocol kept at one time: of all its requests, of one
	uint64_t held = 0, held1 = 0;
	NodeCounts cs;	// what the protocols at the end sent of values and pulled (node.h)
	for (int n = 0; n < sim.layout.N; n++)
		if (const Node *k = sim.nodes[n].protocol.get()) {
			held = std::max(held, k->counts().held_most), held1 = std::max(held1, k->counts().held_most_request);
			cs.pushed += k->counts().pushed, cs.pushed_late += k->counts().pushed_late;
			cs.answered += k->counts().answered, cs.pulls += k->counts().pulls, cs.said_no += k->counts().said_no;
			cs.asked += k->counts().asked, cs.pulled_pieces += k->counts().pulled_pieces, cs.repaired += k->counts().repaired;
			cs.pieces_again += k->counts().pieces_again;
			cs.shown_late += k->counts().shown_late, cs.answered_bytes += k->counts().answered_bytes;
			cs.partials_whole_bytes += k->counts().partials_whole_bytes;
			cs.allreduce_in_bytes += k->counts().allreduce_in_bytes, cs.allreduce_sums += k->counts().allreduce_sums;
			cs.pieces_taken += k->counts().pieces_taken, cs.pieces_not_taken += k->counts().pieces_not_taken;
			cs.asked_say += k->counts().asked_say, cs.catch_ups += k->counts().catch_ups;
			cs.promises_fulfilled += k->counts().promises_fulfilled, cs.missing_by_order += k->counts().missing_by_order;
			cs.checkpoints_pushed_bytes += k->counts().checkpoints_pushed_bytes;
			cs.checkpoints_answered_bytes += k->counts().checkpoints_answered_bytes;
			cs.kv_caches_given_bytes += k->counts().kv_caches_given_bytes, cs.repaired_bytes += k->counts().repaired_bytes;
			cs.bulk_asks += k->counts().bulk_asks;
		}
	// said only when there were any: the pieces the nodes took and those that came for a value no longer taken;
	// the names asked only to say; the times a node began catching up; the nodes told of a value made that they
	// asked about before; the values pulled as missing by what came after them from their senders, the missing timeout not passed
	std::string waits;
	if (cs.pieces_not_taken)
		waits += " taken=" + std::to_string(cs.pieces_taken) + " not_taken=" + std::to_string(cs.pieces_not_taken);
	if (cs.asked_say)
		waits += " asked_say=" + std::to_string(cs.asked_say);
	if (cs.catch_ups)
		waits += " catch_ups=" + std::to_string(cs.catch_ups);
	if (cs.promises_fulfilled)
		waits += " promised=" + std::to_string(cs.promises_fulfilled);
	if (cs.missing_by_order)
		waits += " by_order=" + std::to_string(cs.missing_by_order);
	// the bulk: checkpoints sent (to their storage locations and when asked), KV caches given, pieces given again by piece
	// or asked again, and how often a taker asked a checkpoint's or a KV cache's pieces
	if (cs.checkpoints_pushed_bytes || cs.checkpoints_answered_bytes || cs.kv_caches_given_bytes || cs.repaired_bytes) {
		waits += std::format(" checkpoints_mb={:.1f} kv_caches_mb={:.1f} repaired_mb={:.1f} bulk_asks={}",
			 (cs.checkpoints_pushed_bytes + cs.checkpoints_answered_bytes) / 1e6, cs.kv_caches_given_bytes / 1e6,
			 cs.repaired_bytes / 1e6, cs.bulk_asks);
	}
	std::string storage;	// fetches cut, the storage's checkpoints, what no coordinator was sent: said only when there were any
	if (sim.net.fetches_cut || sim.checkpoints_lost || sim.checkpoints_refused || sim.read_back_ns) {
		storage = std::format(" fetches_cut={} checkpoints_lost={} checkpoints_refused={} read_back_s={:.3f}",
			 sim.net.fetches_cut, sim.checkpoints_lost,
			 sim.checkpoints_refused, sim.read_back_ns / 1e9);
	}
	if (sim.storage_waited_ns)	// the storages' pieces, waiting for others'
		storage += std::format(" storage_waited_s={:.3f}", sim.storage_waited_ns / 1e9);
	if (sim.rows_remote || sim.rows_none)	// steps of stage 0 whose rows came from another node, or from none
		storage += " rows_remote=" + std::to_string(sim.rows_remote) + " rows_none=" + std::to_string(sim.rows_none);
	if (sim.net.to_unknown)	// what nodes could not send a requester whose address they had not learnt
		storage += " to_unknown=" + std::to_string(sim.net.to_unknown);
	if (sim.storages_wiped) {
		uint64_t told = 0;
		for (int n = 0; n < sim.layout.N; n++)
			if (const Node *k = sim.nodes[n].protocol.get())
				told += k->counts().told_older;
		storage += " wiped=" + std::to_string(sim.storages_wiped) + " learnt=" + std::to_string(sim.incarnations_learnt) +
			   " told_older=" + std::to_string(told);
	}
	std::println("simulation-result: ok={:d} seed={} nodes={} shards={} requests={} done={:d} t_end={:.3f} first={:.3f} total={:.3f} pause={:.3f} "
	       "coordinators={} recomputations={} assigns={} moves={} refused={} delivered={} dropped={} mbytes={:.1f} events={} hash={:016x} "
	       "alive={} unstored={} possible={:d} most_stored={} wrong={} held_mb={:.2f} held_request_mb={:.2f} prompts_held_most={} prompts_held_most_stage0={} "
	       "forgotten_answers={} mem_mb={:.1f} pushed={} pushed_late={} answered={} pulls={} said_no={} asked={} "
	       "by_piece={} repaired={} again={} shown_late={} answered_mb={:.1f} partials_whole_mb={:.1f} allreduce_in_kb={:.2f}{}{}{}",
	       r.ok, seed, sim.layout.N, sim.layout.S, requests, r.done, r.t_end, r.first, r.total, r.pause,
	       r.coordinators, r.recomputations, r.assigns, r.moves, r.refused,
	       sim.delivered, sim.net.dropped, sim.bytes / 1e6, sim.events(),
	       sim.hash, alive, unstored, alive >= sim.layout.S && unstored == 0 && tables, most, wrong, held / 1e6, held1 / 1e6,
	       r.prompts_held_most, r.prompts_held_most_stage0, sim.forgotten_answers, sim.mem_most, cs.pushed,
	       cs.pushed_late, cs.answered, cs.pulls,
	       cs.said_no, cs.asked, cs.pulled_pieces,
	       cs.repaired, cs.pieces_again, cs.shown_late, cs.answered_bytes / 1e6,
	       cs.partials_whole_bytes / 1e6, cs.allreduce_sums ? cs.allreduce_in_bytes / 1e3 / cs.allreduce_sums : 0.0,
	       waits, storage, why);
}

}	// namespace simulator
