// How a request's values depend on each other: what a step takes and gives, who produces a value, who may hold it, and
// what a node holds or will produce by the record it sent. The graph keeps no state: every answer follows from the
// layout, the group's configuration and the arguments.
#pragma once
#include <cstdint>
#include <optional>
#include <variant>
#include <vector>

#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/request_steps.h"
#include "protocol/base/settings.h"

namespace protocol {

// An all-reduce that a step waits at. The step continues once the node holds the sum, or every partial sum to produce
// it from.
struct Allreduce {
	// the stage whose shards produce the partial sums: the step's own, or for the handoff the stage before
	int32_t partial_sum_stage = 0;
	uint8_t number = 0;
	ValueName sum;
	std::vector<ValueName> partial_sums;  // one per shard of partial_sum_stage, in shard order
	// Only for the head: the partial sums of the shards that this shard gathers for (Layout::shards_gathered_by).
	// This shard's partial sum is its own argmax followed by these.
	std::vector<ValueName> gathered_partial_sums;
	// exchanged in slices (Graph::should_slice); never for the head
	bool is_sliced = false;
	bool operator==(const Allreduce &) const = default;
};

// What one step of a request takes and gives on a shard, besides the KV cache after the step before.
//
// At each all-reduce the node produces its own partial sum, then takes the sum or every other shard's partial sum. In
// slices, a node of rank r produces slice r of the sum from slice r of every partial sum, and takes each other slice of
// the sum from the shard of that rank or from a node that holds the whole sum.
struct StepInputsOutputs {
	// The token of the step before (stage 0), or the output of the stage before. nullopt: the prompt's tokens,
	// which the request has.
	std::optional<ValueName> input;
	// from a node that holds the tables (nullopt: the stage reads none, or the node reads its own)
	std::optional<ValueName> table_rows;
	// in the order the step waits at them: the handoff of the stage before, the stage's own, the head's
	std::vector<Allreduce> allreduces;
	// the stage output, the shard's partial sum of the handoff, the token; not the values of `allreduces`
	std::vector<ValueName> outputs;
	bool operator==(const StepInputsOutputs &) const = default;
};

constexpr int any_rank = -1;

// Where a value is produced: by every node of a stage alike (a stage output, a token, a sum), by the nodes of one shard
// (a partial sum), or by the nodes of the stage's shard of one rank (a slice of a sum). no_stage: no step produces it.
struct ProducerLocation {
	int32_t stage = no_stage;
	int32_t shard = no_shard;  // no_shard: any shard of the stage
	int rank = any_rank;       // any_rank: a shard of any rank
};

// The nodes on some shards. includes_former_nodes: also the nodes that left one of them and still hold values produced
// there.
struct ShardNodes {
	ShardSpan shards = {};
	bool includes_former_nodes = false;
	bool operator==(const ShardNodes &) const = default;
};
// The nodes on the shards that produce a value, then those on the shards that take it as a step's input.
struct CandidatesOnShards {
	ShardNodes producers = {}, consumers = {};
	bool operator==(const CandidatesOnShards &) const = default;
};
// The nodes that store a shard's weights, and the nodes on the shard.
struct CandidatesStoringWeights {
	int32_t shard = no_shard;
	bool operator==(const CandidatesStoringWeights &) const = default;
};
// The nodes that store a stage's tables.
struct CandidatesStoringTables {
	int32_t stage = no_stage;
	bool operator==(const CandidatesStoringTables &) const = default;
};
// The groups of nodes that may hold a value, by the layout alone. Placement says which nodes are in them.
struct Candidates {
	// default-constructed: none
	std::variant<CandidatesOnShards, CandidatesStoringWeights, CandidatesStoringTables> nodes;
	int32_t requester = no_node;  // one more endpoint, tried last
	bool operator==(const Candidates &) const = default;
};

// The step a node continues from: the last step in its KV cache. A node without a KV cache starts from the empty one.
inline int32_t last_computed_step(const LaneRecord &lane_record)
{
	return lane_record.kv_cache_step != no_step ? lane_record.kv_cache_step : before_first_step;
}

// Whether a node on `shard` logs the value. For each step of its stage the log has:
// - what the step takes from other nodes: the output of the stage before, the sum of that stage's handoff, table rows;
// - the sum of each all-reduce of the stage, the head's included;
// - the stage output, and the shard's own partial sum of the handoff.
// Not logged: the request and its tokens (the headers hold them), any other partial sum (nobody needs it once the sum
// is held), slices (the log has the whole sum).
bool is_logged(const Layout &layout, int32_t shard, const ValueName &name);
// The values of a step on `shard` that the log has.
std::vector<ValueName> logged_values(const Layout &layout, int32_t shard, const StepInputsOutputs &inputs_outputs);

class Graph {
public:
	struct SharedLogStages {
		int32_t producer_stage = no_stage, consumer_stage = no_stage;
	};

	// Throws std::invalid_argument unless the model's shape has exactly one entry per stage of the layout, and no
	// snapshot has more ranges than a name can say (max_snapshot_ranges).
	Graph(const Layout &layout, const GroupConfig &group_config);
	const Layout &layout() const { return layout_; }
	const GroupConfig &config() const { return config_; }

	// ---- a stage, and what a storage holds of it
	int32_t last_stage() const { return layout_.G - 1; }
	std::vector<int32_t> stage_shards(int32_t stage) const;
	const ModelShape::StageShape &stage_shape(int32_t stage) const { return config_.model.stages[stage]; }
	// The size of a shard's weights or a stage's tables, whole. `name` is any range of them. Not of a snapshot:
	// snapshot_bytes.
	uint64_t stored_object_bytes(const ValueName &name) const;
	int32_t range_count(const ValueName &name) const { return config_.count_ranges(stored_object_bytes(name)); }
	uint64_t snapshot_bytes(int32_t shard, int positions) const  // with so many positions filled
	{
		return stage_shape(layout_.stage(shard)).snapshot_bytes_at(positions);
	}
	// Of this snapshot: the positions are filled up to the end of its step.
	uint64_t snapshot_bytes(const ValueName &snapshot, const RequestSteps &steps) const
	{
		return snapshot_bytes(snapshot.shard(), steps.end_position(snapshot.step));
	}

	// ---- a stage's all-reduces
	// Whether the stage's steps end with a handoff.
	bool has_handoff(int32_t stage) const { return stage < last_stage() && layout_.P > 1; }
	// The stage that sums the partial sums `stage` produces for an all-reduce.
	int32_t sum_stage(int32_t stage, uint8_t allreduce) const
	{
		return allreduce == handoff_allreduce ? stage + 1 : stage;
	}
	// The stage that produced the partial sums which a step of `stage` sums at an all-reduce.
	int32_t partial_sum_stage(int32_t stage, uint8_t allreduce) const
	{
		return allreduce == handoff_allreduce ? stage - 1 : stage;
	}
	// Zero for the head, and for a number the model does not have at this stage.
	AllreduceBytes partial_sum_bytes_per_token(int32_t stage, uint8_t allreduce) const;
	// Whether an all-reduce is exchanged in slices: when that ends it sooner on this link. whole: the bytes of a
	// partial sum; own: those of them that are not summed. Every node must pass the same link: otherwise two nodes
	// ask each other for values that the other does not produce.
	bool should_slice(const Link &link, uint8_t allreduce, size_t whole, size_t own) const;

	// ---- a step: what it takes and what it gives
	// `node` and its storage_diff decide only whether the step takes its table rows from another node.
	StepInputsOutputs step_inputs_outputs(const RequestId &request, const RequestSteps &steps, int32_t shard,
		int32_t node, const StorageDiff &storage_diff, int32_t step) const;
	// Whether the node takes the table rows of its steps at this stage from another node.
	bool needs_remote_rows(int32_t node, const StorageDiff &storage_diff, int32_t stage) const
	{
		return layout_.reads_tables(stage) && !layout_.holds_tables(node, storage_diff, stage);
	}
	// Whether the value belongs to the steps on `shard`: what they take, the partial sums and sums of their
	// all-reduces, what they give. The sum of the shard's own handoff belongs to the next stage's steps. False if
	// `shard` is no shard, and for the request, tokens and stored objects.
	bool is_step_value(const ValueName &name, int32_t shard) const;
	// Whether a node on `shard` keeps a value it holds in memory. kv_cache_step: the last step in its KV cache.
	// holds(name): whether the node holds that value. Always true for the request, its tokens and stored objects.
	//
	// Of its steps' values, only those of the next fetch_ahead_steps steps stay in memory. Whoever needs one later
	// reads it from the log. Once the node holds a sum, it drops the sum's slices and the other shards' partial
	// sums, those gathered for the head from earlier stages too.
	template <class Holds>
	bool belongs_in_memory(const ValueName &name, int32_t shard, int32_t kv_cache_step, Holds &&holds) const
	{
		if (is_request_or_token(name) || is_range(name))
			return true;
		const bool is_of_next_steps = kv_cache_step != no_step && name.step > kv_cache_step &&
			name.step <= kv_cache_step + fetch_ahead_steps;
		if (!is_of_next_steps || !is_step_value(name, shard))
			return false;
		if (name.kind == ValueKind::sum && name.is_slice())
			return !holds(sum_name(name.request, name.stage(), name.allreduce_number, name.step));
		if (name.kind == ValueKind::partial_sum && name.shard() != shard) {
			// The head's sum is the last stage's, whichever stage the partial sum comes from.
			const int32_t sum_stage =
				name.allreduce_number == head_allreduce ? last_stage() : layout_.stage(name.shard());
			return !holds(sum_name(name.request, sum_stage, name.allreduce_number, name.step));
		}
		return true;
	}

	// ---- who produces a value, and when
	ProducerLocation producer_location(const ValueName &name) const;
	bool is_produced_on(const ProducerLocation &producer, int32_t shard) const;
	// The shard that produces the value for an asker on `shard`. If the whole stage produces it, that is the shard
	// of the asker's rank. no_shard: no step produces it, or it is a whole sum, which any node of the stage may
	// provide.
	int32_t producer_shard_for(const ValueName &name, int32_t shard) const;
	// Whether the value is produced only when asked for, whatever step its producer is at: the head's partial sums
	// before the last stage.
	bool is_on_demand(const ValueName &name) const;
	// Whether it is the last stage's output: every shard produces its partial sum of the head's all-reduce from it.
	bool is_head_input(const ValueName &name) const
	{
		return name.kind == ValueKind::stage_output && name.stage() == last_stage();
	}
	// Whether the two are produced at the same point of a step. If so, once one of them has arrived, the other is
	// due. True for:
	// - partial sums of one all-reduce, or their slices;
	// - a stage's output and its partial sums of the handoff;
	// - slices of one sum;
	// - partial sums of the head for one step, whatever their stages: all are produced from the head's input.
	bool are_produced_at_same_point(const ValueName &first, const ValueName &second) const;
	// Whether a node that produces both produces `earlier` before `later`. False unless both are produced within
	// steps of one request at one stage. The order within a step: the sum of the previous stage's handoff; each
	// all-reduce's partial sum, then its sum; the stage output together with the partial sum of the handoff; at the
	// last stage then the head's partial sum, its sum, the token.
	bool is_produced_before(const ValueName &earlier, const ValueName &later) const;

	// ---- who may hold a value, by the layout
	// The nodes that may hold the value:
	// - produced by a step: the nodes on the shard or stage that produces it, and those that left there; for a
	//   stage output also the next stage's, for a token also stage 0's, which take it as input;
	// - a shard's weights: the nodes that store them, and those on the shard;
	// - tables and table rows: the nodes that store the tables;
	// - a snapshot of a shard's KV cache: the nodes that store the shard's weights, and those on the shard
	//   (snapshot_candidates);
	// - the request: every node.
	// The requester is one more for the request and its tokens.
	Candidates candidates(const ValueName &name) const;
	// The nodes that may hold a snapshot of the shard, and in a log its partial sums of the handoff, which are kept
	// with it: those on the shard and those that store its weights.
	Candidates snapshot_candidates(int32_t shard) const
	{
		return layout_.is_shard(shard) ? Candidates{ .nodes = CandidatesStoringWeights{ shard } }
					       : Candidates{};
	}
	// The nodes on the shard: by its record no other node holds a snapshot of it or those partial sums (holds).
	Candidates snapshot_taker_candidates(int32_t shard) const { return shard_candidates({ shard, shard + 1 }); }
	// The nodes that may hold the stage's log: those on its shards, and those that left one.
	Candidates stage_log_candidates(int32_t stage) const
	{
		return shard_candidates(layout_.shards_of_stage(stage));
	}
	// The stages where every node past the value's step has logged it alike: the stage that produces it and, for a
	// stage output, the next stage. A slice counts as its sum. nullopt: neither a stage output nor a sum.
	std::optional<SharedLogStages> shared_log_stages(const ValueName &name) const;
	// Whether every node of this stage past the value's step has logged it alike.
	bool is_in_stage_log(const ValueName &name, int32_t stage) const
	{
		const std::optional<SharedLogStages> stages = shared_log_stages(name);
		return stages && (stage == stages->producer_stage || stage == stages->consumer_stage);
	}
	// For a value of this stage's steps: whether every node of the stage takes it from others or sums it, and logs
	// it alike.
	static bool is_shared_input(const ValueName &name, int32_t stage)
	{
		return name.kind == ValueKind::sum ||
			(name.kind == ValueKind::stage_output && name.stage() == stage - 1);
	}
	// The values of a step that every node of this stage logs alike: is_shared_input's, then the stage's output.
	static std::vector<ValueName> shared_log_values(const StepInputsOutputs &inputs_outputs, int32_t stage);

	// ---- what a node holds and will produce, by its record
	// Whether the node holds the value, by its records:
	// - what its stage's log has up to LaneRecord::log_progress, slices included;
	// - the request and the tokens that its lane record names;
	// - the weights and tables in its storage (NodeRecord::storage_diff);
	// - rows of those tables, for each step whose tokens it has. Rows in a log do not count, because no record says
	//   that a log has them;
	// - a snapshot of the shard it is on, at any step that its KV cache is at or past: a guess, which the node
	//   answers by its storage.
	bool holds(int32_t node, const NodeRecord &node_record, const LaneRecord &lane_record,
		const ValueName &name) const;
	// Whether the node will produce the value, by its records. A node that can compute will produce what its shard
	// and stage produce at every step after the one it continues from. On demand it produces the head's partial sum
	// of its shard. Table rows count too while it stores the tables and lacks a token of the step: it has nothing
	// to produce, and holds them as soon as the token is here.
	bool will_produce(int32_t node, const NodeRecord &node_record, const LaneRecord &lane_record,
		const ValueName &name) const;
	// Whether it will do so soon: on demand, within the next fetch_ahead_steps steps, whose inputs other nodes
	// already ask for, or, for table rows, once a token is here.
	bool will_produce_soon(int32_t node, const NodeRecord &node_record, const LaneRecord &lane_record,
		const ValueName &name) const;
	// How far behind the node is does not matter: the logs have what its next steps take.
	bool can_compute(const NodeRecord &node_record) const
	{
		return layout_.is_shard(node_record.shard) && node_record.is_loaded;
	}
	// The stage whose log LaneRecord::log_progress describes (no_stage: the node is on no shard).
	int32_t log_stage(const NodeRecord &node_record) const
	{
		return layout_.is_shard(node_record.shard) ? layout_.stage(node_record.shard) : no_stage;
	}

	// ---- a value's name, and its slices
	// Whether the name is of a value of this layout and model. Every field that the kind does not use must have its
	// default, so that a value has exactly one name. A node drops a datagram that carries any other name
	// (Node::receive_datagram).
	bool is_valid_name(const ValueName &name) const;
	// Cuts the slice `name` from the whole value. A value has own bytes and added bytes (AllreduceBytes): a partial
	// sum has its shard's own, a sum has those of every shard one after another. Slice r of a partial sum is slice
	// r of its added bytes, after its own bytes if its shard has rank r. Slice r of a sum is rank r's own bytes,
	// then slice r of the added bytes (join_slices takes this form). nullopt: the name is not a slice, or the value
	// is not a whole number of tokens.
	std::optional<std::vector<char>> cut_slice(const ValueName &name, const std::vector<char> &whole) const;

private:
	const Layout &layout_;
	const GroupConfig config_;

	// an all-reduce of a step, by the stage that produces its partial sums
	struct AllreduceId {
		int32_t partial_sum_stage;
		uint8_t number;
		bool operator==(const AllreduceId &) const = default;
	};
	Allreduce make_allreduce(const RequestId &request, const RequestSteps &steps, int32_t stage, uint8_t allreduce,
		int32_t step) const;
	// whether the stage has the all-reduce that this partial sum or sum belongs to
	bool has_allreduce(const ValueName &name, int32_t stage) const;
	// The all-reduce whose partial sums are produced at the same point as the value: a partial sum's own, or the
	// handoff for a stage output. nullopt: none.
	std::optional<AllreduceId> find_allreduce_at_same_point(const ValueName &name) const;
	// Where in a step the value is produced. Only the order of the numbers has a meaning. nullopt: at no point of a
	// step.
	std::optional<int> find_position_in_step(const ValueName &name) const;
	// empty if `first` is no shard
	Candidates shard_candidates(ShardSpan shards) const;
};

}  // namespace protocol
