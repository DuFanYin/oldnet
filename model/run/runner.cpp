// The order of a step's ops is part of its correctness: ggml computes a graph's nodes in the order in which they were
// added.
// - An attention layer stores the step's keys and values before it reads the KV cache (ModelOps::attention).
// - What a recurrent layer keeps, and what one graph carries to the next, is written back at the graph's end
//   (BuiltGraph::stores).
// A step is cut into graphs at its all-reduces, and every graph holds all of a layer's reads and writes of its state. A
// kept graph is run again as it is: whatever changes from step to step is an input of it, never a constant in it.
#include "model/run/runner.h"

#include <algorithm>
#include <cstring>
#include <format>
#include <optional>
#include <stdexcept>
#include <unordered_set>

#include "device/clock.h"
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "model/run/graph_cache.h"
#include "model/step/built.h"
#include "model/step/graph.h"
#include "model/step/inputs.h"
#include "model/step/subgraph.h"
#include "model/tensor_data.h"

using namespace device;

namespace model {

// The values that a step carries from one graph to the next if it keeps no graphs. They are the step's own, so that
// another request's step may run while it waits. (A kept graph holds its values itself, and the next one reads them
// there.)
struct CarryBuffer {
	int token_count = 0;
	int max_token_count = 0;  // that its buffer has room for
	bool is_reused = false;   // it goes back to the Runner as the step ends
	ggml_context *context = nullptr;
	ggml_backend_buffer_t buffer = nullptr;
	ggml_tensor *values[c_n] = {};

	CarryBuffer() = default;
	CarryBuffer(const CarryBuffer &) = delete;
	CarryBuffer &operator=(const CarryBuffer &) = delete;
	~CarryBuffer()
	{
		if (buffer)
			ggml_backend_buffer_free(buffer);
		if (context)
			ggml_free(context);
	}
};

// Metadata for the graph that is being built, and the allocator that places every graph. The next graph takes it over.
struct Runner::Scratch {
	std::vector<uint8_t> memory;
	ggml_gallocr_t allocator;

	explicit Scratch(ggml_backend_t backend)
		: allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend)))
	{
	}
	Scratch(const Scratch &) = delete;
	Scratch &operator=(const Scratch &) = delete;
	~Scratch() { ggml_gallocr_free(allocator); }
	size_t bytes() const { return memory.size() + ggml_gallocr_get_buffer_size(allocator, 0); }
	void *metadata();  // for max_graph_nodes
};

namespace {

constexpr bool with_gradients = false;  // a graph here is only computed forward

size_t metadata_bytes(size_t node_count)
{
	return ggml_tensor_overhead() * node_count + ggml_graph_overhead_custom(node_count, with_gradients);
}

// A graph's output into what a step keeps of it. Null: the step computes nothing, and nothing is read.
template <class V> void read_tensor(ggml_tensor *tensor, V &values)
{
	if (!tensor)
		return;
	values.resize(ggml_nbytes(tensor) / sizeof(values[0]));
	ggml_backend_tensor_get(tensor, values.data(), 0, ggml_nbytes(tensor));
}
// Into entries whose number is settled already: the tensor has as many.
template <class T> void read_tensor(ggml_tensor *tensor, std::span<T> values)
{
	if (!tensor)
		return;
	common::expect(ggml_nbytes(tensor) == values.size_bytes());
	ggml_backend_tensor_get(tensor, values.data(), 0, values.size_bytes());
}

constexpr size_t max_graph_nodes = 4096;  // of a step's

}  // namespace

void *Runner::Scratch::metadata()
{
	if (memory.size() < metadata_bytes(max_graph_nodes))
		memory.resize(metadata_bytes(max_graph_nodes));
	return memory.data();
}

// Where a step's time goes, and what it asks of the device that it is computed on. If the step yields the CPU, another
// step may use both: its own times are put aside until it goes on.
class Runner::StepTimer {
public:
	explicit StepTimer(ComputeDevice &device)
		: device_(device)
	{
	}
	const StepTimes &times() const { return times_; }  // of the step under way
	void begin(int token_count)
	{
		times_ = {};
		token_count_ = token_count;
		device_.begin_step();
	}
	// The work before the first graph.
	void count_setup(uint64_t began_at) { times_.build_ns += device_ns() - began_at; }
	void count_row_reads(const RowReads &reads)
	{
		times_.storage_ops += reads.count;
		times_.ahead_ops += reads.ahead;
		times_.storage_wait_ns += reads.wait_ns;
	}
	// Computes a graph. With a turn, the step yields the CPU between two ops if another step wants it, and calls
	// before_yielding first. The clock is read before the device charges the work so far, so that the reading is
	// part of that work.
	void compute_graph(uint64_t build_began_at, ggml_backend_t backend, ggml_cgraph *graph, CpuTurn *turn,
		const std::function<void()> &before_yielding)
	{
		uint64_t away_ns = 0;
		std::function<void()> between_ops;
		if (turn)
			between_ops = [&] {
				if (!turn->is_wanted())
					return;
				before_yielding();
				away_ns += yield_mid_graph(*turn);
			};
		const uint64_t began_at = device_ns();
		device_.compute(backend, graph, token_count_, between_ops);
		times_.build_ns += began_at - build_began_at;
		times_.compute_ns += device_ns() - began_at - away_ns;
		times_.graphs++;
	}
	// Until the device has done all that the step did so far.
	void settle()
	{
		const uint64_t began_at = device_ns();
		const ComputeDevice::Wait wait = device_.wait_until_done();
		times_.build_ns += device_ns() - began_at - wait.slept_ns;
		times_.compute_ns += wait.slept_ns;
		times_.late_ns += wait.late_ns;
	}
	// Waits without the CPU, once the device has done the work so far. Returns what wait returns.
	[[nodiscard]] bool settle_and_wait(const std::function<bool()> &wait)
	{
		settle();
		bool came = false;
		wait_without_cpu([&] { came = wait(); });
		return came;
	}
	// Before something leaves that the step does not wait for.
	void let_output_go()
	{
		settle();
		device_.resume();
	}
	void end() { settle(); }
	void work_outside_step(const std::function<uint64_t()> &work) { device_.work_outside_step(work); }
	// A graph that is no step's: the head's rows.
	void compute_outside_step(ggml_backend_t backend, ggml_cgraph *graph, int token_count,
		const std::function<void()> &set_inputs, const std::function<void()> &read_outputs)
	{
		device_.resume();
		set_inputs();
		device_.compute(backend, graph, token_count);
		read_outputs();
		(void)device_.wait_until_done();  // how long it took is in no step's times
	}

private:
	// Returns how long the CPU was away. It counts as waiting.
	uint64_t wait_without_cpu(const std::function<void()> &wait)
	{
		const StepTimes own_times = times_;
		const int own_token_count = token_count_;
		const uint64_t left_at = device_ns();
		wait();
		const uint64_t away_ns = device_ns() - left_at;
		times_ = own_times;
		token_count_ = own_token_count;
		device_.resume();
		times_.wait_ns += away_ns;
		return away_ns;
	}
	uint64_t yield_mid_graph(CpuTurn &turn)
	{
		times_.late_ns += device_.wait_until_done().late_ns;
		const uint64_t away_ns = wait_without_cpu([&] { turn.yield(); });
		times_.gave++;
		return away_ns;
	}

	ComputeDevice &device_;
	StepTimes times_;
	int token_count_ = 0;  // of the step under way
};

// The plan of the layers that a Runner runs: the shard's, with the handoff at their ends; or those that it is to run
// alone, the hidden state whole in and out.
static std::optional<StagePlan> plan_of(const Model &model, const RunnerOptions &options)
{
	const ModelShard &shard = model.shard();
	if (!shard.has_layers())
		return std::nullopt;
	if (!options.layers_alone)
		return stage_plan(model.hp, shard.P, shard.splits, shard.first, shard.last, StageEnds::handoff);
	const RunnerOptions::LayersAlone &alone = *options.layers_alone;
	if (alone.first < shard.first || alone.last > shard.last || alone.first > alone.last)
		throw std::logic_error(std::format("a Runner of layers {}-{} alone: the shard holds {}-{}", alone.first,
			alone.last, shard.first, shard.last));
	return stage_plan(model.hp, shard.P, shard.splits, alone.first, alone.last, StageEnds::whole_hidden_state);
}

Runner::Runner(Model &model, ggml_backend_t backend, const RunnerOptions &options)
	: model_(model),
	  backend_(backend),
	  watch_(options.watch),
	  row_reader_(model.index.paths, model.tables, options.are_rows_given),
	  scratch_(std::make_unique<Scratch>(backend)),
	  graph_cache_(std::make_unique<GraphCache>()),
	  plan_(plan_of(model, options)),
	  produces_head_input_(model.shard().has_head_mix && !options.layers_alone),
	  device_(options.device ? *options.device : host_),
	  step_timer_(std::make_unique<StepTimer>(device_))
{
	graph_cache_->cap = options.graph_cap;
}

Runner::~Runner() { graph_cache_.reset(); }

GraphStats Runner::graph_stats() const { return graph_cache_->stats; }

void Runner::each_kept(const std::function<void(const GraphKey &, const BuiltGraph &)> &visit) const
{
	for (const auto &[key, graph] : graph_cache_->graphs)
		visit(key, *graph);
}

static void make_carried_values(CarryBuffer &carry, const UnsplitHparams &hparams, int token_count)
{
	carry.token_count = token_count;
	carry.values[c_res] = ggml_new_tensor_3d(carry.context, GGML_TYPE_F32, hparams.n_embd, hparams.hc, token_count);
	carry.values[c_inj] = ggml_new_tensor_2d(carry.context, GGML_TYPE_F32, hparams.hc, token_count);
	carry.values[c_finj] = ggml_new_tensor_2d(carry.context, GGML_TYPE_F32, hparams.hc, token_count);
}

std::unique_ptr<CarryBuffer> Runner::make_carry(int token_count)
{
	auto carry = std::make_unique<CarryBuffer>();
	ggml_init_params metadata = {
		.mem_size = c_n * ggml_tensor_overhead(), .mem_buffer = nullptr, .no_alloc = true
	};
	carry->context = ggml_init(metadata);
	make_carried_values(*carry, model_.shard().shard_hparams, token_count);
	carry->buffer = ggml_backend_alloc_ctx_tensors(carry->context, backend_);
	if (!carry->buffer)
		throw std::runtime_error("cannot allocate the carried values");
	carry->max_token_count = token_count;
	return carry;
}

// A decode step's values fit in a chunk's buffer: the tensors are made again in it.
std::unique_ptr<CarryBuffer> Runner::take_carry(int token_count)
{
	std::unique_ptr<CarryBuffer> carry;
	if (!free_carries_.empty()) {
		carry = std::move(free_carries_.back());
		free_carries_.pop_back();
	}
	if (!carry || carry->max_token_count < token_count)
		carry = make_carry(token_count);
	else {
		ggml_reset(carry->context);
		make_carried_values(*carry, model_.shard().shard_hparams, token_count);
		ggml_tallocr allocator = ggml_tallocr_new(carry->buffer);
		for (ggml_tensor *value : carry->values)
			if (ggml_tallocr_alloc(&allocator, value) != GGML_STATUS_SUCCESS)
				throw std::runtime_error("cannot place the carried values");
	}
	carry->is_reused = true;
	return carry;
}

// What a graph needs in metadata of its own, now that it is built in metadata for built_node_count nodes: the bytes,
// and the nodes to make room for. (ggml counts leafs, the sources that are no nodes, against the same number.)
static std::pair<size_t, size_t> size_to_keep(const BuiltGraph &graph, size_t built_node_count)
{
	const size_t tensor_count = (ggml_used_mem(graph.ctx) - ggml_graph_overhead_custom(built_node_count, false)) /
			ggml_tensor_overhead() +
		1;
	std::unordered_set<const ggml_tensor *> nodes, leafs;
	for (int i = 0; i < ggml_graph_n_nodes(graph.gf); i++)
		nodes.insert(ggml_graph_node(graph.gf, i));
	// NOLINTNEXTLINE(bugprone-nondeterministic-pointer-iteration-order): what is found goes into a set
	for (const ggml_tensor *node : nodes)
		for (int j = 0; j < GGML_MAX_SRC && node->src[j]; j++)
			if (!nodes.count(node->src[j]))
				leafs.insert(node->src[j]);
	const size_t node_count = std::max(nodes.size(), leafs.size()) + 16;
	return { ggml_tensor_overhead() * (tensor_count + 4) + ggml_graph_overhead_custom(node_count, false),
		node_count };
}

// The tensors that an allocator will place. The others are where they are: weights, the KV cache, values of other
// graphs.
static std::vector<ggml_tensor *> find_unplaced(const BuiltGraph &graph)
{
	std::vector<ggml_tensor *> tensors;
	for (ggml_tensor *t = ggml_get_first_tensor(graph.ctx); t; t = ggml_get_next_tensor(graph.ctx, t))
		if (!t->buffer)
			tensors.push_back(t);
	return tensors;
}

// Moves a graph that an allocator has just placed (`placed`: its tensors that had no place before) into a buffer of its
// own, as large as they reach. So it holds no allocator, and the next graph may be placed. If the allocator is given,
// it is the graph's alone: it is freed before the buffer is made, so that both are never held at once. Returns the
// buffer's bytes.
static size_t move_out(BuiltGraph &graph, const std::vector<ggml_tensor *> &placed,
	ggml_backend_buffer_type_t buffer_type, ggml_gallocr_t allocator = nullptr)
{
	ggml_backend_buffer_t from = nullptr;
	for (ggml_tensor *t : placed)
		if (t->buffer && !t->view_src) {  // an input that no op reads has none
			if (from && t->buffer != from)
				throw std::logic_error("a graph placed in more than one buffer");
			from = t->buffer;
		}
	std::vector<std::pair<ggml_tensor *, size_t>> offsets;
	const size_t alignment = ggml_backend_buft_get_alignment(buffer_type);
	const char *base = from ? static_cast<const char *>(ggml_backend_buffer_get_base(from)) : nullptr;
	size_t end = 0;
	for (ggml_tensor *t : placed)
		if (from && t->buffer == from) {
			const size_t offset = static_cast<size_t>(data_at<const char>(t) - base);
			offsets.emplace_back(t, offset);
			if (!t->view_src)
				end = std::max(end,
					offset + GGML_PAD(ggml_backend_buft_get_alloc_size(buffer_type, t), alignment));
		}
	if (allocator)
		ggml_gallocr_free(allocator);
	if (!from)
		return 0;
	graph.buf = ggml_backend_buft_alloc_buffer(buffer_type, end);
	if (!graph.buf)
		throw std::runtime_error(std::format("cannot allocate a graph's buffer of {} bytes", end));
	char *to = static_cast<char *>(ggml_backend_buffer_get_base(graph.buf));
	for (const auto &[t, offset] : offsets) {
		t->data = to + offset;
		t->buffer = graph.buf;
	}
	return end;
}

void Runner::build_graph(BuiltGraph &graph, void *metadata, size_t metadata_bytes, size_t node_count, int token_count,
	const ShardHparams &hparams, const std::function<void(GraphBuilder &)> &build)
{
	ggml_init_params params = { .mem_size = metadata_bytes, .mem_buffer = metadata, .no_alloc = true };
	graph.ctx = ggml_init(params);
	graph.gf = ggml_new_graph_custom(graph.ctx, node_count, with_gradients);
	GraphBuilder builder{ .b = graph,
		.g = { graph.ctx, hparams, token_count, wants_tensors() ? &graph.named : nullptr },
		.hp = hparams,
		.T = token_count };
	build(builder);
	for (ggml_tensor *t : graph.outs)
		ggml_build_forward_expand(graph.gf, t);
	for (ggml_tensor *t : graph.stores)
		ggml_build_forward_expand(graph.gf, t);
	for (const auto &[name, t] : graph.named)  // copies of the views that are watched (ModelOps::watch)
		ggml_build_forward_expand(graph.gf, t);
}

size_t graph_meta_bytes() { return metadata_bytes(max_graph_nodes); }

const StagePlan &Runner::plan() const
{
	if (!plan_)
		throw std::logic_error("this node has no layers: no stage's plan");
	return *plan_;
}

void Runner::StepVectors::clear()
{
	positions.clear();
	for (std::vector<float> &v : rows)
		v.clear();
	cells.clear();
	mask.clear();
	for (std::vector<float> *v : { &partial_sum, &added, &shares })
		v->clear();
	for (common::Grid<int32_t> *v : { &experts, &own_experts })
		v->clear();
	for (common::Grid<float> *v : { &expert_weights, &own_expert_weights })
		v->clear();
}

// A step under way: what its graphs are built from (SubgraphStep), and what goes from one to the next. Its vectors and
// its buffers are the Runner's, taken as it begins and given back as it ends.
struct Runner::StepRun : SubgraphStep, Runner::StepCall, Runner::StepVectors {
	const int head_flags;
	bool keeps_graphs = false;   // until the cache refuses one
	bool has_attention = false;  // if not, its graphs are the same at every length of the context
	GraphInputs graph_inputs;
	QsaInputs::InputShape index_shape;

	// What the next graph reads of those before it: in the graph before, if graphs are kept, or in carry_buffer.
	ggml_tensor *carried[c_n] = {};
	std::unique_ptr<CarryBuffer> carry_buffer;

	std::unique_ptr<Scratch> taken_scratch;  // the one that its graph is in, while it yields the CPU

	StepRun(Runner &runner, KvCache &kv_cache, const StepCall &call)
		: SubgraphStep(runner.model_, runner.plan(), kv_cache, call.input.token_count,
			  runner.produces_head_input_ && !call.input.skips_head, call.input.wants_all_positions),
		  StepCall(call),
		  head_flags((head ? 1 : 0) | (input.wants_all_positions ? 2 : 0)),
		  runner_(runner)
	{
		for (int il = plan.first; il <= plan.last; il++)
			has_attention = has_attention || !hp.is_recurrent(il);
		index_shape = QsaInputs::shape(hp, n_past, T);
		if (!runner_.free_vectors_.empty()) {
			static_cast<StepVectors &>(*this) = std::move(runner_.free_vectors_.back());
			runner_.free_vectors_.pop_back();
			StepVectors::clear();
		}
	}
	~StepRun()
	{
		runner_.give_scratch_back(*this);
		runner_.free_vectors_.push_back(std::move(static_cast<StepVectors &>(*this)));
		if (carry_buffer && carry_buffer->is_reused)
			runner_.free_carries_.push_back(std::move(carry_buffer));
	}
	StepRun(const StepRun &) = delete;
	StepRun &operator=(const StepRun &) = delete;

	// False: the table rows given are not the step's.
	bool prepare(StepExecutor &executor);
	bool read_data()
	{
		if (input.tokens)
			kv.tokens.insert(kv.tokens.end(), input.tokens, input.tokens + T);
		if (m.tables[tab_ple].there && std::ssize(kv.tokens) < n_end)
			throw std::logic_error("the PLE layer needs the token ids");
		StepRows wanted;
		step_rows(hp, m.tables, kv.tokens, T, wanted);
		const std::optional<RowReads> reads =
			runner_.row_reader_.rows_for_step(kv.id, wanted, runner_.device_, input.table_rows, rows);
		if (!reads)
			return false;
		runner_.step_timer_->count_row_reads(*reads);
		if (input.next_tokens && input.next_token_count > 0 && runner_.row_reader_.can_read_ahead())
			read_next_rows_ahead();
		graph_inputs.data[in_embd] = rows[tab_embd].empty() ? nullptr : rows[tab_embd].data();
		graph_inputs.data[in_hidden] = input.hidden_state;
		graph_inputs.data[in_ple] = rows[tab_ple].empty() ? nullptr : rows[tab_ple].data();
		graph_inputs.data[in_pos] = positions.entries().data();
		graph_inputs.data[in_mask] = mask.entries().empty() ? nullptr : mask.entries().data();
		graph_inputs.data[in_kv_idx] = cells.data();
		return true;
	}

	// Which rows they are follows from all the request's tokens, so the next ones join them for a moment.
	void read_next_rows_ahead()
	{
		const size_t token_count = kv.tokens.size();
		kv.tokens.insert(kv.tokens.end(), input.next_tokens, input.next_tokens + input.next_token_count);
		StepRows next;
		step_rows(hp, m.tables, kv.tokens, input.next_token_count, next);
		kv.tokens.resize(token_count);
		runner_.step_timer_->count_row_reads(runner_.row_reader_.read_ahead(kv.id, next, runner_.device_));
	}

	StepShape shape() const
	{
		return StepShape{ T, has_attention ? n_kv : 0, has_attention ? index_shape.n_pool : 0 };
	}

	GraphKey key_of(int place, int expert_count, int flags) const
	{
		const StepShape step_shape = shape();
		return GraphKey{ kv.id,
			GraphShape{ step_shape.token_count, step_shape.n_kv, step_shape.n_pool,
				has_attention ? index_shape.n_new : 0, place, expert_count, flags } };
	}
	// What a graph has besides its place: the first one reads the embeddings (1) or the stage before (2), and the
	// last one produces the head's input or not (head_flags).
	int flags_of(const Subgraph &subgraph) const
	{
		if (subgraph.kind == SubgraphKind::last)
			return head_flags;
		if (!subgraph.opens || subgraph.il != plan.first)
			return 0;
		return plan.reads_embeddings() ? 1 : 2;
	}

private:
	Runner &runner_;
};

// What a step does at each point of its plan (walk_subgraphs).
struct Runner::StepExecutor {
	virtual ~StepExecutor() = default;
	virtual bool begin_keeping(StepRun &step) = 0;  // whether the step's graphs are to be kept
	virtual bool read_data(StepRun &step) = 0;      // false: the table rows given are not the step's
	virtual std::unique_ptr<CarryBuffer> take_carry(StepRun &step) = 0;  // null: the graphs hold what they carry
	// The graph for the key, kept or built now. It is in `once` if it is not kept.
	virtual BuiltGraph &take_graph(StepRun &step, const GraphKey &key,
		const std::function<void(GraphBuilder &)> &build, std::unique_ptr<BuiltGraph> &once) = 0;
	// is_refused: the graph was built to be kept, and is not.
	virtual void run_graph(StepRun &step, BuiltGraph &graph, uint64_t build_began_at, bool is_refused) = 0;
	virtual ggml_tensor *output(BuiltGraph &graph, int index) = 0;  // null: there is nothing to read
	// As the Communicator's, on the step's partial_sum. False: the step is left.
	virtual bool exchange_sum(StepRun &step, const Subgraph &subgraph) = 0;
	virtual void give_stage_output(StepRun &step) = 0;
	virtual void give_handoff(StepRun &step) = 0;
	virtual bool wait_for_handoff(StepRun &step) = 0;
	virtual int choose_own_experts(StepRun &step) = 0;  // of the router's choice: how many a token at most
};

bool Runner::StepRun::prepare(StepExecutor &executor)
{
	rope_positions(n_past, T, positions);
	cells.clear();
	for (int i = 0; i < T; i++)
		cells.push_back(n_past + i);
	if (masked)
		causal_mask(n_past, T, n_kv, mask);
	graph_inputs.T = T;
	graph_inputs.n_past = n_past;
	graph_inputs.n_kv = n_kv;
	return executor.read_data(*this);
}

class Runner::ComputingExecutor final : public Runner::StepExecutor {
public:
	explicit ComputingExecutor(Runner &runner)
		: runner_(runner)
	{
	}

	bool begin_keeping(StepRun &step) override
	{
		return runner_.graph_cache_->begin(
			step.kv, step.shape(), !runner_.wants_tensors(), step.input.next_has_same_size);
	}
	bool read_data(StepRun &step) override { return step.read_data(); }
	std::unique_ptr<CarryBuffer> take_carry(StepRun &step) override
	{
		return step.keeps_graphs ? nullptr : runner_.take_carry(step.T);
	}

	// Every graph is placed by the scratch's allocator first, so its buffer is as large as the largest of them all.
	BuiltGraph &take_graph(StepRun &step, const GraphKey &key, const std::function<void(GraphBuilder &)> &build,
		std::unique_ptr<BuiltGraph> &once) override
	{
		if (BuiltGraph *graph = step.keeps_graphs ? runner_.graph_cache_->find(key) : nullptr)
			return *graph;
		runner_.graph_cache_->stats.built++;
		once = build_in_scratch(step, build);
		if (!step.keeps_graphs) {
			place(*once);
			return *once;
		}
		once = build_to_keep(step, *once, build);
		if (BuiltGraph *kept = runner_.graph_cache_->keep(key, once))
			return *kept;
		runner_.graph_cache_->stats.refused_most =
			std::max(runner_.graph_cache_->stats.refused_most, once->bytes);
		return *once;
	}

	void run_graph(StepRun &step, BuiltGraph &graph, uint64_t build_began_at, bool is_refused) override
	{
		step.graph_inputs.data[in_cur] = step.partial_sum.data();
		const std::span<const int32_t> own_experts = step.own_experts.entries();
		const std::span<const float> own_expert_weights = step.own_expert_weights.entries();
		step.graph_inputs.data[in_lid] = own_experts.empty() ? nullptr : own_experts.data();
		step.graph_inputs.data[in_lw] = own_expert_weights.empty() ? nullptr : own_expert_weights.data();
		runner_.run_graph(step, graph, build_began_at);
		for (int c = 0; c < c_n; c++)
			if (graph.carried[c])
				step.carried[c] = graph.carried[c];
		if (step.keeps_graphs && is_refused)
			stop_keeping(step);
	}

	ggml_tensor *output(BuiltGraph &graph, int index) override { return graph.outs[index]; }

	// With one node a stage the partial sum is the value.
	bool exchange_sum(StepRun &step, const Subgraph &subgraph) override
	{
		if (!step.communicator)
			return true;
		const SumFormat format{ *subgraph.allreduce, step.plan.P, step.T };
		if (!runner_.step_timer_->settle_and_wait([&] {
			return step.communicator->exchange_sum(
				subgraph.allreduce_number, step.partial_sum, static_cast<size_t>(format.own_floats()));
		}) || !step.communicator->finish_sum(step.partial_sum))
			return false;
		format.put_token_by_token(step.partial_sum, step.shares);
		return true;
	}

	void give_stage_output(StepRun &step) override
	{
		runner_.step_timer_->let_output_go();
		step.communicator->give_stage_output(step.output.hidden_state);
	}
	void give_handoff(StepRun &step) override
	{
		runner_.step_timer_->let_output_go();
		step.communicator->give_handoff(std::move(step.partial_sum));
	}
	bool wait_for_handoff(StepRun &step) override
	{
		return runner_.step_timer_->settle_and_wait([&] {
			return step.communicator->wait_for_handoff(step.partial_sum);
		}) && step.communicator->finish_sum(step.partial_sum);
	}

	int choose_own_experts(StepRun &step) override
	{
		return local_experts(runner_.model_.shard(), step.experts, step.expert_weights, step.own_experts,
			step.own_expert_weights);
	}

private:
	std::unique_ptr<BuiltGraph> build_in_scratch(StepRun &step, const std::function<void(GraphBuilder &)> &build)
	{
		auto graph = std::make_unique<BuiltGraph>();
		runner_.build_graph(*graph, runner_.scratch_->metadata(), metadata_bytes(max_graph_nodes),
			max_graph_nodes, step.T, step.hp, build);
		GraphStats &stats = runner_.graph_cache_->stats;
		stats.work_most = std::max(stats.work_most, ggml_graph_plan(graph->gf, 1, nullptr).work_size);
		return graph;
	}
	// The same graph again, in metadata and a buffer of its own. counted: the one in the scratch, which says how
	// large they are.
	std::unique_ptr<BuiltGraph> build_to_keep(
		StepRun &step, const BuiltGraph &counted, const std::function<void(GraphBuilder &)> &build)
	{
		const auto [metadata_bytes, node_count] = size_to_keep(counted, max_graph_nodes);
		auto graph = std::make_unique<BuiltGraph>();
		graph->mem.resize(metadata_bytes);
		runner_.build_graph(*graph, graph->mem.data(), graph->mem.size(), node_count, step.T, step.hp, build);
		const std::vector<ggml_tensor *> to_place = find_unplaced(*graph);
		place_anew(*graph);
		graph->bytes = graph->mem.size() +
			move_out(*graph, to_place, ggml_backend_get_default_buffer_type(runner_.backend_));
		return graph;
	}
	// The allocator puts a graph of the same nodes as the last one's where the last one's tensors were: a decode
	// step's where its prompt's chunk's were.
	void place(BuiltGraph &graph)
	{
		if (!ggml_gallocr_alloc_graph(runner_.scratch_->allocator, graph.gf))
			throw std::runtime_error("cannot allocate the compute graph");
		GraphStats &stats = runner_.graph_cache_->stats;
		stats.scratch_most = std::max(stats.scratch_most, runner_.scratch_->bytes());
	}
	// By a plan of its own, so that its buffer is of its own size.
	void place_anew(BuiltGraph &graph)
	{
		if (!ggml_gallocr_reserve(runner_.scratch_->allocator, graph.gf))
			throw std::runtime_error("cannot plan the compute graph");
		place(graph);
	}
	// The cache refused a graph: the rest of the step is not kept either, and what it carries goes on in a buffer
	// of its own.
	void stop_keeping(StepRun &step)
	{
		step.carry_buffer = runner_.take_carry(step.T);
		for (int c = 0; c < c_n; c++) {
			ggml_tensor *to = step.carry_buffer->values[c];
			if (const ggml_tensor *from = step.carried[c]) {
				if (from->type != to->type || ggml_nelements(from) != ggml_nelements(to) ||
					!ggml_is_contiguous(from))
					throw std::logic_error(
						std::format("carried value {}: not as a CarryBuffer holds it", c));
				memcpy(to->data, from->data, ggml_nbytes(to));
			}
			step.carried[c] = to;
		}
		step.keeps_graphs = false;
	}

	Runner &runner_;
};

class Runner::SizingExecutor final : public Runner::StepExecutor {
public:
	SizingExecutor(Runner &runner, Sizing &sizing)
		: runner_(runner),
		  sizing_(sizing)
	{
	}

	bool begin_keeping(StepRun &) override { return sizing_.keeps_graphs; }
	bool read_data(StepRun &) override { return true; }
	// A buffer either way: a graph that is sized as a kept one reads its values as it would the graph's before it.
	std::unique_ptr<CarryBuffer> take_carry(StepRun &step) override
	{
		auto carry = runner_.make_carry(step.T);
		sizing_.carry_bytes =
			std::max<uint64_t>(sizing_.carry_bytes, ggml_backend_buffer_get_size(carry->buffer));
		return carry;
	}

	// Nothing of the graph is read, so a step goes on with an empty one if its key was sized before.
	BuiltGraph &take_graph(StepRun &step, const GraphKey &key, const std::function<void(GraphBuilder &)> &build,
		std::unique_ptr<BuiltGraph> &once) override
	{
		once = std::make_unique<BuiltGraph>();
		for (const SizedGraph &sized : sizing_.graphs)
			if (sized.is_kept == step.keeps_graphs && sized.shape == key.shape)
				return *once;
		runner_.build_graph(*once, runner_.scratch_->metadata(), metadata_bytes(max_graph_nodes),
			max_graph_nodes, step.T, step.hp, build);
		// The plan is that of a kept graph's buffer too: the same nodes in the same order.
		size_t buffer_bytes = 0;
		ggml_gallocr_reserve_n_size(runner_.scratch_->allocator, once->gf, nullptr, nullptr, &buffer_bytes);
		sizing_.graphs.push_back({ .shape = key.shape,
			.is_kept = step.keeps_graphs,
			.metadata_bytes = step.keeps_graphs ? size_to_keep(*once, max_graph_nodes).first : 0,
			.buffer_bytes = buffer_bytes });
		return *once;
	}

	void run_graph(StepRun &, BuiltGraph &, uint64_t, bool) override {}
	ggml_tensor *output(BuiltGraph &, int) override { return nullptr; }
	bool exchange_sum(StepRun &, const Subgraph &) override { return true; }
	void give_stage_output(StepRun &) override {}
	void give_handoff(StepRun &) override {}
	bool wait_for_handoff(StepRun &) override { return true; }
	int choose_own_experts(StepRun &) override { return sizing_.expert_count; }

private:
	Runner &runner_;
	Sizing &sizing_;
};

// The Runner may have made another scratch meanwhile. The larger one stays.
void Runner::give_scratch_back(StepRun &step)
{
	if (step.taken_scratch && (!scratch_ || step.taken_scratch->bytes() > scratch_->bytes()))
		scratch_ = std::move(step.taken_scratch);
	step.taken_scratch.reset();
}

void Runner::ensure_scratch()
{
	if (!scratch_)
		scratch_ = std::make_unique<Scratch>(backend_);
}

// The step's graph before this one is done with.
BuiltGraph &Runner::take_graph(StepExecutor &executor, StepRun &step, const GraphKey &key,
	const std::function<void(GraphBuilder &)> &build, std::unique_ptr<BuiltGraph> &once)
{
	give_scratch_back(step);
	ensure_scratch();
	return executor.take_graph(step, key, build, once);
}

void Runner::set_inputs(const StepRun &step, BuiltGraph &graph)
{
	const GraphInputs &inputs = step.graph_inputs;
	for (int k = 0; k < in_n; k++)
		if (graph.in[k] && graph.in[k]->buffer) {  // an input that no op reads has no buffer
			if (!inputs.data[k])
				throw std::runtime_error(std::format("a graph's input {} has no data", k));
			ggml_backend_tensor_set(graph.in[k], inputs.data[k], 0, ggml_nbytes(graph.in[k]));
		}
	if (graph.has_qi) {
		if (graph.ran)  // it was built for an earlier step
			graph.qi.fill(model_.shard().shard_hparams, inputs.n_past, inputs.T, inputs.n_kv);
		graph.qi.set();
	}
}

void Runner::run_graph(StepRun &step, BuiltGraph &graph, uint64_t build_began_at)
{
	set_inputs(step, graph);
	graph.ran = true;
	CpuTurn *turn = step.input.cpu_turn;
	// A graph that is not kept lies in the scratch, so the step takes the scratch along as it yields the CPU.
	const bool is_in_scratch = graph.buf == nullptr;
	step_timer_->compute_graph(
		build_began_at, turn && turn->backend ? turn->backend : backend_, graph.gf, turn, [&] {
		if (is_in_scratch && !step.taken_scratch)
			step.taken_scratch = std::move(scratch_);
	});
	give_watched_tensors(graph);
}

void Runner::give_watched_tensors(const BuiltGraph &graph)
{
	for (const auto &[name, tensor] : graph.named) {
		if (tensor->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensor))
			throw std::runtime_error(std::format("probe {} is not contiguous f32", name));
		WatchedTensor watched_tensor{ name, { tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3] },
			std::vector<float>(static_cast<size_t>(ggml_nelements(tensor))) };
		ggml_backend_tensor_get(tensor, watched_tensor.data.data(), 0, ggml_nbytes(tensor));
		watch_->on_tensor(std::move(watched_tensor));
	}
}

void Runner::work_outside_step(const std::function<uint64_t()> &work) { step_timer_->work_outside_step(work); }

void Runner::check_step(const KvCache &kv_cache, const StepCall &call) const
{
	const StepInput &input = call.input;
	if (input.token_count <= 0 || input.token_count > ubatch)
		throw std::logic_error(std::format("a step of {} tokens: 1 to {}", input.token_count, ubatch));
	if (!plan_)
		throw std::logic_error("this node has no layers: a node of the head alone is not run");
	if (kv_cache.n_past + input.token_count > kv_cache.n_ctx)
		throw std::runtime_error(
			std::format("context {} exceeds {}", kv_cache.n_past + input.token_count, kv_cache.n_ctx));
	if (plan_->reads_embeddings() && !input.tokens)
		throw std::logic_error("the first node needs the token ids");
	if (!plan_->reads_embeddings() && !input.hidden_state)
		throw std::logic_error("this node needs the hidden state of the node before");
	if (!call.communicator && model_.shard().P > 1)
		throw std::logic_error(
			std::format("a step of layers split over {} nodes needs an exchange", model_.shard().P));
}

void Runner::run_step(KvCache &kv_cache, const StepInput &input, StepOutput &output, Communicator *communicator)
{
	ComputingExecutor executor(*this);
	execute_step(kv_cache, { input, output, communicator }, executor);
}

namespace {

// While steps are sized nothing is exchanged.
struct NoOtherNodes final : Communicator {
	bool exchange_sum(uint32_t, std::vector<float> &, size_t) override { return true; }
	void give_stage_output(const std::vector<float> &) override {}
	void give_handoff(std::vector<float> &&) override {}
	bool wait_for_handoff(std::vector<float> &) override { return true; }
};

}  // namespace

void Runner::size_step(KvCache &kv_cache, const StepInput &input, Sizing &sizing)
{
	SizingExecutor executor(*this, sizing);
	NoOtherNodes others;
	StepOutput output;
	execute_step(kv_cache, { input, output, &others }, executor);
}

void Runner::execute_step(KvCache &kv_cache, const StepCall &call, StepExecutor &executor)
{
	const uint64_t began_at = device_ns();
	check_step(kv_cache, call);
	StepRun step(*this, kv_cache, call);
	step_timer_->begin(step.T);
	step.keeps_graphs = executor.begin_keeping(step);
	struct StepEnd {  // however the step ends
		Runner &runner;
		uint64_t kv_cache_id;
		StepOutput &output;
		~StepEnd()
		{
			runner.graph_cache_->end(kv_cache_id);
			output.times = runner.step_timer_->times();
		}
	} end{ *this, kv_cache.id, call.output };
	if (!step.prepare(executor) || !walk_subgraphs(step, executor, began_at)) {
		call.output.is_left = true;
		return;
	}
	step_timer_->end();
	kv_cache.n_past += step.T;
}

// What the step goes on with is read back. The stage output, besides the handoff's sum, leaves at once.
void Runner::read_outputs(StepRun &step, StepExecutor &executor, const Subgraph &subgraph, BuiltGraph &graph)
{
	switch (subgraph.kind) {
	case SubgraphKind::ple:     // this node's share of the value, then what is added: the key's sums
	case SubgraphKind::ffn_in:  // this node's share of the input, then what is added: the router's logits
		read_tensor(executor.output(graph, 0), step.partial_sum);
		read_tensor(executor.output(graph, 1), step.added);
		SumFormat::append_added(step.partial_sum, step.added);
		break;
	case SubgraphKind::router:
		step.experts.assign(step.T, step.hp.n_used);
		step.expert_weights.assign(step.T, step.hp.n_used);
		read_tensor(executor.output(graph, 0), step.experts.entries());
		read_tensor(executor.output(graph, 1), step.expert_weights.entries());
		break;
	case SubgraphKind::last:
		read_tensor(executor.output(graph, 0), step.output.hidden_state);
		if (step.head)
			read_tensor(executor.output(graph, 1), step.output.head_input);
		break;
	case SubgraphKind::attn_mix:
	case SubgraphKind::attn_in:
	case SubgraphKind::mixer:
	case SubgraphKind::ffn_mix:
	case SubgraphKind::experts:
		read_tensor(executor.output(graph, 0), step.partial_sum);
		break;
	}
	if (subgraph.gives_stage_output) {
		const int stage_output = graph.outs.size() - 2;
		read_tensor(executor.output(graph, stage_output), step.output.hidden_state);
		read_tensor(executor.output(graph, stage_output + 1), step.added);
		StageOutputFormat::append_inject(step.output.hidden_state, step.added);
		executor.give_stage_output(step);
	}
}

// The plan's subgraphs in order (model/step/stage_plan.h), a graph each. Between two of them only an all-reduce's value
// and the router's choice go through the host. The rest stays where the next graph reads it.
bool Runner::walk_subgraphs(StepRun &step, StepExecutor &executor, uint64_t began_at)
{
	step.carry_buffer = executor.take_carry(step);
	if (step.carry_buffer)
		for (int k = 0; k < c_n; k++)
			step.carried[k] = step.carry_buffer->values[k];
	step_timer_->count_setup(began_at);
	if (step.plan.incoming_handoff) {
		const SumFormat handoff{ *step.plan.incoming_handoff, step.plan.P, step.T };
		step.partial_sum.assign(static_cast<size_t>(handoff.value_floats()), 0.0f);
		if (!executor.wait_for_handoff(step))
			return false;
	}
	int own_expert_count = 0;  // of this node a token, by the router's choice
	for (const Subgraph &subgraph : step.plan.subgraphs) {
		if (subgraph.kind == SubgraphKind::experts && own_expert_count == 0 &&
			!model_.L[subgraph.il].up_sh)  // this node adds nothing
			step.partial_sum.assign(static_cast<size_t>(int64_t{ step.E } * step.T), 0.0f);
		else {
			std::unique_ptr<BuiltGraph> once;  // a graph that is not kept
			const uint64_t build_began_at = device_ns();
			BuiltGraph &graph = take_graph(executor, step,
				step.key_of(subgraph.place,
					subgraph.kind == SubgraphKind::experts ? own_expert_count : 0,
					step.flags_of(subgraph)),
				[&](GraphBuilder &builder) {
				builder.from = step.carried;
				builder.kept = step.keeps_graphs;
				build_subgraph(builder, step, subgraph, own_expert_count);
			}, once);
			executor.run_graph(step, graph, build_began_at, once != nullptr);
			read_outputs(step, executor, subgraph, graph);
		}
		if (subgraph.kind == SubgraphKind::router) {
			if (watch_)
				watch_->on_routed(subgraph.il, step.experts);
			own_expert_count = executor.choose_own_experts(step);
		}
		if (subgraph.allreduce && !executor.exchange_sum(step, subgraph))
			return false;
		if (subgraph.is_handoff)
			executor.give_handoff(step);
	}
	if (watch_)
		watch_->on_ended(step.output.hidden_state);
	if (step.head)
		step.output.hidden_state.clear();
	return true;
}

std::unique_ptr<BuiltGraph> Runner::make_head_graph(int token_count)
{
	if (!model_.shard().has_head)
		throw std::logic_error("this node has no rows of the head");
	if (token_count <= 0 || token_count > ubatch)
		throw std::logic_error(std::format("the head on {} tokens: 1 to {}", token_count, ubatch));
	auto graph = std::make_unique<BuiltGraph>();
	constexpr size_t node_count = 16;  // the input, the product, a watched tensor's copy
	graph->mem.resize(metadata_bytes(node_count));
	// (the head's rows read no count of heads)
	build_graph(*graph, graph->mem.data(), graph->mem.size(), node_count, token_count, model_.shard().shard_hparams,
		[&](GraphBuilder &builder) {
		builder.out(head_rows_graph(
			builder.g, model_, builder.in(in_cur, GGML_TYPE_F32, model_.hp.n_embd, token_count)));
	});
	return graph;
}

// The graph is kept for the next call with as many tokens. An allocator of its own places it, for another step's graph
// may lie in the scratch: that step yielded the CPU in the middle of it.
void Runner::compute_head(const float *input, int token_count, std::vector<float> &logits)
{
	if (!head_graph_ || head_token_count_ != token_count || head_has_watched_tensors_ != wants_tensors()) {
		head_graph_.reset();
		std::unique_ptr<BuiltGraph> graph = make_head_graph(token_count);
		ggml_backend_buffer_type_t buffer_type = ggml_backend_get_default_buffer_type(backend_);
		const std::vector<ggml_tensor *> to_place = find_unplaced(*graph);
		ggml_gallocr_t allocator = ggml_gallocr_new(buffer_type);
		if (!ggml_gallocr_alloc_graph(allocator, graph->gf))
			throw std::runtime_error("cannot allocate the head's graph");
		graph->bytes = graph->mem.size() + move_out(*graph, to_place, buffer_type, allocator);
		head_graph_ = std::move(graph);
		head_token_count_ = token_count;
		head_has_watched_tensors_ = wants_tensors();
	}
	BuiltGraph &graph = *head_graph_;
	step_timer_->compute_outside_step(backend_, graph.gf, token_count,
		[&] { ggml_backend_tensor_set(graph.in[in_cur], input, 0, ggml_nbytes(graph.in[in_cur])); }, [&] {
		read_tensor(graph.outs[0], logits);
		give_watched_tensors(graph);
	});
}

void Runner::size_head(int token_count, Sizing &sizing)
{
	const std::unique_ptr<BuiltGraph> graph = make_head_graph(token_count);
	size_t buffer_bytes = 0;
	ensure_scratch();
	ggml_gallocr_reserve_n_size(scratch_->allocator, graph->gf, nullptr, nullptr, &buffer_bytes);
	sizing.graphs.push_back({ .shape = { .token_count = token_count, .place = head_rows_place },
		.is_kept = true,
		.metadata_bytes = graph->mem.size(),
		.buffer_bytes = buffer_bytes });
}

int greedy(const float *logits, int n_vocab)
{
	int best = 0;
	for (int i = 1; i < n_vocab; i++)
		if (logits[i] > logits[best])
			best = i;
	return best;
}

}  // namespace model
