#include <algorithm>
#include <format>
#include <fstream>
#include <print>
#include <set>
#include <stdexcept>

#include "simulator/run/report.h"

using namespace protocol;

namespace simulator {

void print_unsuitable_setting(const UnsuitableSetting &unsuitable)
{
	std::println("numbers: {} as set: {}", unsuitable.setting, unsuitable.reason);
}

void UnsuitableSettingPrinter::print_new(const RunResult &result)
{
	for (const UnsuitableSetting &unsuitable : result.unsuitable_settings)
		if (printed_settings_.insert(unsuitable.setting).second)
			print_unsuitable_setting(unsuitable);
}

NodeTotals node_totals(const SimulatedCluster &cluster)
{
	NodeTotals totals;
	for (const SimulatedNode &simulated_node : cluster.nodes) {
		totals.written_incarnation_count += simulated_node.storage.counts.written_incarnation_count;
		totals.storage_wait_ns += simulated_node.device.storage_wait_ns;
		totals.remote_row_count += simulated_node.compute.counts.remote_row_count;
		totals.dropped_step_answer_count += simulated_node.compute.counts.dropped_step_answer_count;
	}
	return totals;
}

ResultLine result_of(const SimulatedCluster &cluster, const RunResult &result, int requests, uint64_t seed)
{
	// What is left at the end: the present nodes, the weights that none of them stores, and the most shards in one
	// storage.
	const Layout &layout = cluster.env.layout;
	const std::set<int> present_nodes = cluster.present_nodes();
	size_t max_stored_shards = 0;
	for (int node : present_nodes)
		max_stored_shards = std::max(max_stored_shards, cluster.nodes[(size_t)node].storage.shards.size());
	const Node::Counts counts = cluster.counts();
	const NodeTotals totals = node_totals(cluster);
	ResultLine line = { { "seed", std::to_string(seed) }, { "nodes", std::to_string(layout.N) },
		{ "shards", std::to_string(layout.S) }, { "requests", std::to_string(requests) },
		{ "done", std::format("{:d}", result.is_done) }, { "t_end", std::format("{:.3f}", result.end_s) },
		{ "first", std::format("{:.3f}", result.max_first_token_s) },
		{ "total", std::format("{:.3f}", result.max_last_token_s) },
		{ "pause", std::format("{:.3f}", result.max_pause_s) }, { "moves", std::to_string(result.move_count) },
		{ "delivered", std::to_string(cluster.delivered_count) },
		{ "dropped", std::to_string(cluster.network.lost_count) },
		{ "mbytes", std::format("{:.1f}", cluster.delivered_bytes / 1e6) },
		{ "events", std::to_string(cluster.env.queue.pushed_count()) },
		{ "hash", std::format("{:016x}", cluster.env.record.hash) },
		{ "alive", std::to_string(present_nodes.size()) },
		{ "unstored", std::to_string(cluster.count_unstored_shards(present_nodes)) },
		{ "possible", std::format("{:d}", cluster.is_feasible(present_nodes)) },
		{ "most_stored", std::to_string(max_stored_shards) }, { "wrong", std::to_string(result.wrong_count) },
		{ "mem_mb", std::format("{:.1f}", cluster.max_memory_mib) },
		{ "datagrams_out", std::to_string(counts.datagrams_out) },
		{ "mbytes_out", std::format("{:.1f}", counts.bytes_out / 1e6) },
		{ "pieces_in", std::to_string(counts.pieces_in) },
		{ "pieces_unused", std::to_string(counts.pieces_unused) },
		{ "forgotten_answers", std::to_string(totals.dropped_step_answer_count) },
		{ "optimization_words", std::to_string(counts.optimization_words) } };
	// Printed only when there is any.
	if (result.storage_blocked_count) {
		line.emplace_back("steps_blocked_by_storage", std::to_string(result.storage_blocked_count));
		line.emplace_back("steps_unwritten", std::to_string(result.max_unwritten_steps));
	}
	if (totals.storage_wait_ns)
		line.emplace_back("storage_waited_s", std::format("{:.3f}", totals.storage_wait_ns / 1e9));
	if (totals.remote_row_count)
		line.emplace_back("rows_remote", std::to_string(totals.remote_row_count));
	// What nodes could not send to a requester because they did not know its address yet.
	if (cluster.network.unknown_address_count)
		line.emplace_back("to_unknown", std::to_string(cluster.network.unknown_address_count));
	if (cluster.wiped_storage_count) {
		line.emplace_back("wiped", std::to_string(cluster.wiped_storage_count));
		line.emplace_back("learnt", std::to_string(totals.written_incarnation_count));
	}
	return line;
}

void report(const Oracle &oracle, const RunResult &result, const ResultLine &line)
{
	if (!result.is_done)
		for (const std::string &waiting : oracle.describe_waiting())
			std::println("  waiting: {}", waiting);
	for (const std::string &problem : result.problems)
		std::println("  PROBLEM: {}", problem);
	std::string text = "simulation-result:";
	for (const auto &[name, value] : line)
		text += " " + name + "=" + value;
	std::println("{}", text);
}

// A line for each part: its name, its ratio to the due time, the time it took and was due to take (s), when it ended,
// the node, the shard, the request, and then the run (its seed, options and faults).
//
// Then a `copies` line for all nodes together (FetchTable::DuplicateCounts). It begins with the pieces that came again
// from a provider that was switched away from, over the most there may be: the pieces such providers still had to send,
// and the datagrams that the network duplicated. Then come both numbers, when the run ended, the number of switches,
// the pieces that came again from any other node, and the datagrams duplicated.
void append_pace_lines(
	const RecoveryPace &pace, const SimulatedCluster &cluster, const SimulateOptions &options, uint64_t seed)
{
	std::string run = std::format("seed {} ({})", seed, describe(options));
	for (const std::string &fault : options.faults)
		run += " " + fault;
	std::ofstream out(options.pace, std::ios::app);
	for (const RecoveryPace::MeasuredPart &part : pace.measured_parts)
		std::println(out, "{} {:.4f} {:.3f} {:.3f} {:.3f} {} {} {} {}", name_of(part.part),
			part.ratio_to_expected(), part.took_s, part.expected_s, part.ended_at_s, part.node, part.shard,
			part.request, run);
	const Node::Counts counts = cluster.counts();
	const uint64_t max_duplicate_pieces = counts.pieces_left_in_flight + cluster.network.duplicated_count;
	const double ratio =
		(double)counts.duplicate_pieces_after_switch / (double)std::max<uint64_t>(max_duplicate_pieces, 1);
	std::println(out, "copies {:.4f} {} {} {:.3f} {} {} {} {}", ratio, counts.duplicate_pieces_after_switch,
		max_duplicate_pieces, cluster.env.queue.now / 1e9, counts.provider_switches,
		counts.duplicate_pieces_from_search, cluster.network.duplicated_count, run);
	if (!out)
		throw std::runtime_error(std::format("--pace {}: not written", options.pace));
}

}  // namespace simulator
