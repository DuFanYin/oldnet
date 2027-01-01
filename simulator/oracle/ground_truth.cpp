#include "simulator/oracle/ground_truth.h"

#include <algorithm>
#include <map>
#include <optional>
#include <set>
#include <utility>

#include "common/indexed_vector.h"
#include "common/numbers.h"

using namespace protocol;

namespace simulator {

using Nodes = std::vector<int>;

// ---- the nodes together

// The running nodes, grouped so that the nodes of a group reach the same others. One node stands for its group below.
static std::vector<Nodes> running_nodes_by_side(const SimulatedCluster &cluster)
{
	const IndexedVector<int> side_of = cluster.network.side_number_by_endpoint();
	std::map<int, Nodes> nodes_of;
	for (int node = 0; node < cluster.env.layout.N; node++)
		if (cluster.is_running(node))
			nodes_of[side_of[node]].push_back(node);
	std::vector<Nodes> sides;
	for (auto &[side, nodes] : nodes_of)
		sides.push_back(std::move(nodes));
	return sides;
}

// The sides that a path connects to `from`, directly or over other sides, in at least one direction.
static std::vector<size_t> sides_linked_either_way(const Network &network, const std::vector<Nodes> &sides, size_t from)
{
	std::vector<bool> is_linked(sides.size());
	is_linked[from] = true;
	std::vector<size_t> linked{ from };
	for (size_t next = 0; next < linked.size(); next++) {
		const int node = sides[linked[next]].front();
		for (size_t side = 0; side < sides.size(); side++) {
			const int other = sides[side].front();
			if (!is_linked[side] && (network.can_reach(node, other) || network.can_reach(other, node))) {
				is_linked[side] = true;
				linked.push_back(side);
			}
		}
	}
	return linked;
}

static bool reach_each_other(const Network &network, const std::vector<Nodes> &sides, const std::vector<size_t> &linked)
{
	for (size_t from : linked)
		for (size_t to : linked)
			if (!network.can_reach(sides[from].front(), sides[to].front()))
				return false;
	return true;
}

std::vector<int> GroundTruth::connected_nodes() const
{
	const std::vector<Nodes> sides = running_nodes_by_side(cluster);
	std::vector<bool> is_looked_at(sides.size());
	Nodes largest;
	for (size_t side = 0; side < sides.size(); side++) {
		if (is_looked_at[side])
			continue;
		const std::vector<size_t> linked = sides_linked_either_way(cluster.network, sides, side);
		Nodes nodes;
		for (size_t other : linked) {
			is_looked_at[other] = true;
			nodes.insert(nodes.end(), sides[other].begin(), sides[other].end());
		}
		if (nodes.size() > largest.size() && reach_each_other(cluster.network, sides, linked))
			largest = std::move(nodes);
	}
	std::ranges::sort(largest);
	return largest;
}

bool GroundTruth::is_connected_to(int endpoint, const std::vector<int> &nodes) const
{
	return cluster.is_running(endpoint) && std::ranges::all_of(nodes, [&](int node) {
		return cluster.network.can_reach(endpoint, node) && cluster.network.can_reach(node, endpoint);
	});
}

// ---- a node

int GroundTruth::current_shard(int node) const { return cluster.nodes[node].device.node->current_shard(); }

int GroundTruth::loaded_shard(int node) const
{
	const FakeCompute &compute = cluster.nodes[node].compute;
	const bool computes = cluster.is_running(node) && compute.weights == FakeCompute::Weights::loaded &&
		compute.shard == current_shard(node);
	return computes ? compute.shard : no_shard;
}

std::vector<GroundTruth::LoadedNode> GroundTruth::nodes_with_loaded_shard() const
{
	std::vector<LoadedNode> loaded;
	for (const SimulatedNode &simulated_node : cluster.nodes)
		if (const int shard = loaded_shard(simulated_node.device.id); shard != no_shard)
			loaded.push_back({ .node = simulated_node.device.id, .shard = shard });
	return loaded;
}

StorageContents GroundTruth::missing_objects(int node) const
{
	const Layout &layout = cluster.env.layout;
	const FakeStorage &storage = cluster.nodes[node].storage;
	StorageContents missing;
	for (int shard : layout.assigned_shards_by_node[node])
		if (!storage.shards.contains(shard))
			missing.shards.insert(shard);
	for (int stage : layout.assigned_tables(node))
		if (!storage.tables.contains(stage))
			missing.tables.insert(stage);
	return missing;
}

// The last step in a KV cache of this many positions.
static int32_t step_ending_at(const RequestSteps &steps, int32_t positions)
{
	if (positions > steps.prompt_tokens)
		return steps.prompt_step_count() - 1 + (positions - steps.prompt_tokens);
	const auto next = std::lower_bound(steps.chunk_starts.begin(), steps.chunk_starts.end(), positions);
	return common::narrow<int32_t>(next - steps.chunk_starts.begin()) - 1;
}

int32_t GroundTruth::kv_cache_step(int node, uint32_t request) const
{
	if (loaded_shard(node) == no_shard)
		return no_step;
	for (const auto &[run, kv_cache] : cluster.nodes[node].compute.kv_caches)
		if (kv_cache.position_count > 0 && cluster.env.number_in_run(kv_cache.request) == request)
			return step_ending_at(cluster.env.references.at(request).steps, kv_cache.position_count);
	return before_first_step;
}

IndexedVector<int32_t> GroundTruth::farthest_step_by_shard(uint32_t request) const
{
	IndexedVector<int32_t> farthest(cluster.env.layout.S, no_step);
	for (const auto &[node, shard] : nodes_with_loaded_shard())
		farthest[shard] = std::max(farthest[shard], kv_cache_step(node, request));
	return farthest;
}

static std::optional<RequestMark> find_latest_mark(const SimulatedCluster &cluster, int node, int32_t requester)
{
	for (const RequestMark &mark : cluster.nodes[node].storage.marks.latest_marks())
		if (mark.request.requester == requester)
			return mark;
	return std::nullopt;
}

bool GroundTruth::is_ended_on(int node, uint32_t request) const
{
	const RequestId &asked = cluster.process_of_request(request)->request_id();
	const std::optional<RequestMark> latest = find_latest_mark(cluster, node, asked.requester);
	return latest && latest->request.number > asked.number;
}

bool GroundTruth::is_open_on(int node, uint32_t request) const
{
	const RequestId &asked = cluster.process_of_request(request)->request_id();
	const std::optional<RequestMark> latest = find_latest_mark(cluster, node, asked.requester);
	return latest && latest->request == asked && latest->has_request();
}

template <class Logs> static bool has_log_of(const SimulatedCluster &cluster, const Logs &logs, uint32_t request)
{
	return std::ranges::any_of(
		logs, [&](const auto &log) { return cluster.env.number_in_run(log.first.request) == request; });
}

bool GroundTruth::has_log(int node, uint32_t request) const
{
	const FakeStorage &storage = cluster.nodes[node].storage;
	return has_log_of(cluster, storage.logs, request) || has_log_of(cluster, storage.unwritten_logs, request);
}

// ---- the requests, by what these nodes have

// By requester, the mark of the latest request that these storages know of. If several know of it, the mark of one that
// has the request itself wins over one that has only its number.
static std::map<int32_t, RequestMark> latest_marks(const SimulatedCluster &cluster, const Nodes &nodes)
{
	std::map<int32_t, RequestMark> latest;
	for (int node : nodes)
		for (const RequestMark &mark : cluster.nodes[node].storage.marks.latest_marks()) {
			RequestMark &latest_mark = latest.try_emplace(mark.request.requester, mark).first->second;
			const bool is_later = mark.request.number > latest_mark.request.number;
			const bool has_request_itself = mark.request == latest_mark.request && mark.has_request();
			if (is_later || has_request_itself)
				latest_mark = mark;
		}
	return latest;
}

static bool has_every_token(const SimulatedCluster &cluster, int node, const RequestId &request)
{
	const auto &logs = cluster.nodes[node].storage.logs;
	const auto header = logs.find(header_log_id(request));
	if (header == logs.end())
		return false;
	const int n_gen = cluster.env.references.at(cluster.env.number_in_run(request)).n_gen;
	// The header's log holds the request itself and one value for each token.
	return std::ssize(header->second) > n_gen;
}

uint32_t GroundTruth::request_to_compute(const std::vector<int> &nodes) const
{
	std::set<RequestId, RequestOrder> queue;
	for (const auto &[requester, mark] : latest_marks(cluster, nodes))
		if (mark.has_request())
			queue.insert(mark.request);
	for (const RequestId &request : queue)
		if (std::ranges::none_of(nodes, [&](int node) { return has_every_token(cluster, node, request); }))
			return cluster.env.number_in_run(request);
	return 0;
}

bool GroundTruth::is_known_to(uint32_t request, const std::vector<int> &nodes) const
{
	return std::ranges::any_of(
		nodes, [&](int node) { return has_log_of(cluster, cluster.nodes[node].storage.logs, request); });
}

namespace {

enum class SearchedLogs { header, header_and_last_stage };

}  // namespace

// The last step with a value in these logs (before_first_step: only the request itself; no_step: nothing of it).
template <class Logs>
static int32_t last_step_in(const SimulatedCluster &cluster, const Logs &logs, uint32_t request, SearchedLogs searched)
{
	const int last_stage = cluster.env.layout.G - 1;
	int32_t last = no_step;
	for (const auto &[log, values] : logs) {
		const bool is_searched = is_header_log(log) ||
			(searched == SearchedLogs::header_and_last_stage && log.stage == last_stage);
		if (!is_searched || cluster.env.number_in_run(log.request) != request)
			continue;
		for (const auto &[name, value] : values)
			last = std::max(last, name.kind == ValueKind::request ? before_first_step : name.step);
	}
	return last;
}

static int32_t last_step(const GroundTruth &truth, uint32_t request, const Nodes &nodes, SearchedLogs searched)
{
	const SimulatedCluster &cluster = truth.cluster;
	int32_t last = truth.is_known_to(request, nodes) ? before_first_step : no_step;
	for (int node : nodes) {
		const int shard = truth.loaded_shard(node);
		if (shard != no_shard && cluster.env.layout.is_last_stage(shard)) {
			const int32_t step = truth.kv_cache_step(node, request);
			// A node without a KV cache of the request does not show that the request is known.
			if (step != before_first_step)
				last = std::max(last, step);
		}
		const FakeStorage &storage = cluster.nodes[node].storage;
		last = std::max(last, last_step_in(cluster, storage.logs, request, searched));
		last = std::max(last, last_step_in(cluster, storage.unwritten_logs, request, searched));
	}
	return last;
}

int32_t GroundTruth::last_produced_step(uint32_t request, const std::vector<int> &nodes) const
{
	return last_step(*this, request, nodes, SearchedLogs::header);
}

int32_t GroundTruth::last_step_replayable(uint32_t request, const std::vector<int> &nodes) const
{
	return last_step(*this, request, nodes, SearchedLogs::header_and_last_stage);
}

}  // namespace simulator
