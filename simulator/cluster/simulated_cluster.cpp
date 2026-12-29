#include "simulator/cluster/simulated_cluster.h"

#include <algorithm>
#include <format>
#include <utility>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"
#include "protocol/optimize/kept_asks.h"
#include "simulator/model/fake_model.h"
#include "simulator/model/reference.h"

using namespace protocol;

namespace simulator {

namespace {

// Streams of the seed (rng.h).
constexpr uint64_t start_stream = 0x7374617274ULL;
constexpr uint64_t fault_stream = 0x6661756c74ULL;
// Marks a requester's tick in the run's hash.
constexpr uint64_t requester_tick_mark = 0xc1;

constexpr uint64_t max_start_delay_ns = common::ms_to_ns(100);  // each node starts at a random time within this
constexpr Duration one_second = Duration::from_ns(common::s_to_ns(1));
constexpr Duration memory_check_interval = Duration::from_ns(common::ms_to_ns(100));

constexpr int bytes_per_mib = 1 << 20;

struct NodeMemory {
	double mib = 0;
	int step_tokens = 1;  // of the largest step being computed
};

NodeMemory memory_of(const SimulatedNode &node, const FakeModel &model)
{
	NodeMemory memory;
	for (const auto &[run, step] : node.compute.steps)
		if (step.has_begun)
			memory.step_tokens = std::max(memory.step_tokens, step.job.token_count);
	memory.mib = model.base_memory_mib + model.memory_per_token_kib * memory.step_tokens / 1024 +
		common::ratio(node.device.node->held_bytes().values(), bytes_per_mib);
	for (const auto &[run, kv_cache] : node.compute.kv_caches)
		memory.mib += model.compute_graph_mib + model.kv_cache_kib * kv_cache.position_count / 1024;
	return memory;
}

}  // namespace

SimulatedCluster::SimulatedCluster(const Layout &layout, const Settings &settings, const device::Devices &devices,
	const NetworkConfig &network_config, const SimulationConfig &config, uint64_t seed)
	: env(layout, settings, devices, config, seed),
	  network(env.layout, network_config, env.queue, *this, seed),
	  rng_start(mix64(seed, start_stream)),
	  rng_fault(mix64(seed, fault_stream))
{
	const int N = env.layout.N;
	std::vector<SimulatedNode> made;
	made.reserve(common::narrow<size_t>(N));  // the parts of a node refer to each other, so none may move
	for (int node = 0; node < N; node++)
		made.emplace_back(env, network, node);
	nodes = IndexedVector<SimulatedNode>(std::move(made));
	died_at.resize(N);
	stopped_at.resize(N);
	before_.resize(N);
	for (int node = 0; node < N; node++) {
		SimulatedDevice &device = nodes[node].device;
		device.on_input_handled = [this, &device] { on_input_handled(device); };
		device.on_wipe_and_restart = [this, node] { wipe_and_restart(node); };
	}
	for (int node = 0; node < N; node++)
		env.queue.call_at(Time::from_ns(rng_start.next() % max_start_delay_ns),
			[this, node] { start_at_drawn_time(node); });
	env.queue.call_at(Time{} + one_second, [this] { on_second(); });
	const auto has_memory_bound = [](const SimulatedNode &node) { return node.device.spec.memory_bytes > 0; };
	if (std::any_of(nodes.begin(), nodes.end(), has_memory_bound))
		env.queue.call_at(Time{} + memory_check_interval, [this] { check_memory(); });
}

std::string FallenFault::str() const
{
	std::string text = std::format("fault {}: ", spec);
	if (named.empty())
		return text + "names nobody";
	if (struck.empty())
		return text + "spares all it names";
	text += "strikes";
	for (int endpoint : struck)
		text += " " + std::to_string(endpoint);
	return text;
}

// ---- a run

int SimulatedCluster::add_requester()
{
	const int added = requesters.size();
	SimulatedRequester &requester = requesters.emplace_back();
	network.add_requester();
	requester.endpoint = env.layout.N + added;
	requester.io = std::make_unique<SimulatedRequesterNetwork>(*this, requester.endpoint);
	return added;
}

void SimulatedCluster::add_request(RequestPlan plan)
{
	const int request_index = requests.size();
	const uint32_t number = number_of_request_at(request_index);
	env.references[number] = compute_reference(env.model, number, plan.prompt, plan.n_gen);
	const int requester_index = plan.requester ? *plan.requester : add_requester();
	const SimulatedRequester &requester = requesters[requester_index];

	SimulatedRequest &request = requests.emplace_back();
	request.requester_index = requester_index;
	request.starts_at = Time::from_ns(common::s_to_ns(plan.start_s));
	if (plan.gap_s && request_index > 0)
		request.gap_after_previous = Duration::from_ns(common::s_to_ns(*plan.gap_s));
	request.process = std::make_unique<Requester>(env.layout, env.model.shape, env.settings, *requester.io,
		requester.endpoint, std::move(plan.prompt), plan.n_gen);
	if (env.settings.kept_asks)
		request.process->set_producer_forecast(will_produce_token);
	if (!request.gap_after_previous)
		env.queue.call_at(request.starts_at, [this, request_index] { start_request(request_index); });
}

void SimulatedCluster::start_request(int request_index)
{
	SimulatedRequest &request = requests[request_index];
	SimulatedRequester &requester = requesters[request.requester_index];
	if (request.has_started)
		return;
	if (requester.power == Power::off) {
		schedule_request_after(request_index);
		return;
	}
	if (requester.power == Power::stopped) {
		requester.requests_on_resume.insert(request_index);
		return;
	}
	request.has_started = true;
	const bool asked_before = requester.current_request_index >= 0;
	// The new process must not reuse a number that the one before it used.
	const uint32_t used =
		asked_before ? requests[requester.current_request_index].process->highest_used_number() : 0;
	requester.current_request_index = request_index;
	common::Line line("request");
	line.put("requester", requester.endpoint)
		.put("tokens", request.process->request().n_gen)
		.put("prompt", request.process->request().prompt.size());
	env.record.write_event(endpoint_label(requester.endpoint), line);
	request.process->start(env.queue.now, used);
	moments.record_request_start();
	env.queue.push(env.queue.now, EventKind::requester_tick, request_index);
}

void SimulatedCluster::start_requests_on_resume(SimulatedRequester &requester)
{
	for (int request_index : std::exchange(requester.requests_on_resume, {}))
		start_request(request_index);
}

void SimulatedCluster::schedule_request_after(int request_index)
{
	const int next = request_index + 1;
	if (!requests.has(next))
		return;
	const SimulatedRequest &request = requests[next];
	if (!request.has_started && request.gap_after_previous)
		env.queue.call_at(std::max(request.starts_at, env.queue.now + *request.gap_after_previous),
			[this, next] { start_request(next); });
}

void SimulatedCluster::on_requester_tick(int request_index)
{
	SimulatedRequest &request = requests[request_index];
	const SimulatedRequester &requester = requesters[request.requester_index];
	if (requester.power == Power::off || requester.current_request_index != request_index)
		return;
	env.record.mix_into_hash(requester_tick_mark ^ common::narrow<uint64_t>(request_index));
	if (requester.power == Power::running)
		request.process->tick(env.queue.now);
	if (request.process->has_all_tokens())
		schedule_request_after(request_index);
	env.queue.push(env.queue.now + request.process->tick_interval(), EventKind::requester_tick, request_index);
}

void SimulatedCluster::dispatch(const Event &event)
{
	switch (event.kind) {
	case EventKind::callback:
		env.queue.take_callback(event.callback_slot)();
		break;
	case EventKind::device_callback:
		nodes[event.subject].device.on_callback(event.power_epoch, event.callback_slot);
		break;
	case EventKind::tick:
		nodes[event.subject].device.on_tick(event.power_epoch);
		break;
	case EventKind::core_turn:
		nodes[event.subject].device.on_core_turn(event.power_epoch);
		break;
	case EventKind::requester_tick:
		on_requester_tick(event.subject);
		break;
	case EventKind::datagram_at_downlink:
	case EventKind::datagram_delivered:
		network.on_event(event);
		break;
	}
}

void SimulatedCluster::run_until(Time until, const std::function<bool()> &stop)
{
	while (const std::optional<Event> event = env.queue.take_next(until)) {
		dispatch(*event);
		if (stop && stop())
			return;
	}
	env.queue.now = until;
}

const Requester *SimulatedCluster::process_of_request(uint32_t request) const
{
	const int index = index_of_request(request);
	return requests.has(index) ? requests[index].process.get() : nullptr;
}

bool SimulatedCluster::is_given_up(uint32_t request) const
{
	const int index = index_of_request(request);
	const SimulatedRequest &asked = requests[index];
	const bool is_asked_still = requesters[asked.requester_index].current_request_index == index;
	return asked.has_started && !is_asked_still && !asked.process->has_all_tokens();
}

Node::Counts SimulatedCluster::counts() const
{
	Node::Counts counts;
	for (const SimulatedNode &node : nodes) {
		counts += node.device.past_counts;
		if (node.device.node)
			counts += node.device.node->counts();
	}
	return counts;
}

void SimulatedCluster::on_second()
{
	env.queue.call_at(env.queue.now + one_second, [this] { on_second(); });
	if (watcher)
		watcher->on_second();
	if (!env.counters)
		return;
	WorkSample &work = work_so_far_by_second.emplace_back();
	for (const SimulatedRequest &request : requests)
		work.tokens += request.process->tokens().tokens.size();
	for (const SimulatedNode &node : nodes)
		for (size_t kind = 0; kind < WorkMeter::input_kind_count; kind++) {
			const WorkMeter::WorkTotals &of_node = node.device.meter.work.items[kind];
			work.by_input.items[kind].instructions += of_node.instructions;
			work.by_input.items[kind].input_count += of_node.input_count;
		}
}

void SimulatedCluster::check_memory()
{
	env.queue.call_at(env.queue.now + memory_check_interval, [this] { check_memory(); });
	for (int node_id = 0; node_id < env.layout.N; node_id++) {
		if (!has_process(node_id))
			continue;
		const SimulatedNode &node = nodes[node_id];
		const NodeMemory memory = memory_of(node, env.config.model);
		max_memory_mib = std::max(max_memory_mib, memory.mib);
		const uint64_t max_bytes = node.device.spec.memory_bytes;
		if (max_bytes > 0 && memory.mib > common::ratio(max_bytes, bytes_per_mib)) {
			over_memory_events.push_back(
				std::format("at {:.3f} node {}: out of memory ({:.1f} MiB, a step of {} tokens)",
					common::ns_to_s(env.queue.now.ns()), node_id, memory.mib, memory.step_tokens));
			env.record.write_note(over_memory_events.back());
			power_off(node_id);
		}
	}
}

// ---- a node's process

// A node that a fault turned off before then starts only when it is restarted, which may already have happened.
void SimulatedCluster::start_at_drawn_time(int node)
{
	SimulatedDevice &device = nodes[node].device;
	const bool has_started = device.node != nullptr;
	if (has_started || device.power == Power::off)
		return;
	if (device.power == Power::stopped)
		device.calls_on_resume.push_back([this, node] { start_node(node); });
	else
		start_node(node);
}

// The first tick comes at a random time within one tick interval.
void SimulatedCluster::start_node(int node)
{
	SimulatedNode &started = nodes[node];
	SimulatedDevice &device = started.device;
	started.start();
	const std::vector<StoredLog> logs = started.storage.stored_logs();
	size_t values = 0;
	for (const StoredLog &log : logs)
		values += log.names.size();
	common::Line line("start");
	line.put("incarnation", device.incarnation).put("logs", logs.size()).put("values", values);
	env.record.write_event(endpoint_label(node), line);
	before_[node] = device.node->state();
	write_node_events(node, NodeState{}, before_[node]);
	const uint64_t delay_ns = 1 + rng_start.next() % device.node->tick_interval().ns();
	env.queue.push(env.queue.now + Duration::from_ns(delay_ns), EventKind::tick, node, device.power_epoch);
}

void SimulatedCluster::on_input_handled(SimulatedDevice &device)
{
	if (!device.node)
		return;
	const Node &node = *device.node;
	NodeState &before = before_[device.id];
	max_unwritten_steps = std::max(max_unwritten_steps, node.logs().count_unwritten_steps());
	max_asked_names = std::max(max_asked_names, node.fetcher().asked_name_count());
	if (watcher)
		watcher->on_input_handled(device.id, before);
	NodeState now = node.state();
	const bool is_queued_still = now.request && node.request_headers().queued().count(before.request);
	const bool is_put_off = is_queued_still && RequestOrder()(now.request, before.request);
	moments.record_node_change(device.id, before, now, is_put_off);
	write_node_events(device.id, before, now);
	before = std::move(now);
}

void SimulatedCluster::write_node_events(int node_id, const NodeState &before, const NodeState &now)
{
	if (!env.record.has_reader() || now == before)
		return;
	const std::string node = endpoint_label(node_id);
	for (const NodeEvent &event : events_between(before, now))
		env.record.write_event(node, common::Line(event));
}

// The same as a `wipe` fault that ends at once.
void SimulatedCluster::wipe_and_restart(int node)
{
	self_emptied_storage_count++;
	env.record.write_event(endpoint_label(node), common::Line("restarts").put("emptied", 1));
	power_off_to_restart(node);
	wipe_storage(node);
	restart_wiped(node);
}

// ---- who is there

std::string SimulatedCluster::endpoint_label(int endpoint) const
{
	return network.is_node(endpoint) ? nodes[endpoint].device.name() : "requester " + std::to_string(endpoint);
}

std::set<int> SimulatedCluster::present_nodes() const
{
	std::set<int> present;
	for (int node = 0; node < env.layout.N; node++)
		if (is_part_of_group(node))
			present.insert(node);
	return present;
}

// ---- what the network asks (EndpointHost)

bool SimulatedCluster::has_process(int endpoint) const
{
	if (!network.is_node(endpoint))
		return requester(endpoint).power != Power::off;
	const SimulatedDevice &device = nodes[endpoint].device;
	return device.incarnation > 0 && device.power != Power::off;
}

bool SimulatedCluster::is_running(int endpoint) const
{
	if (!network.is_node(endpoint))
		return requester(endpoint).power == Power::running;
	const SimulatedDevice &device = nodes[endpoint].device;
	return device.incarnation > 0 && device.power == Power::running;
}

// A stopped endpoint's kernel still takes them and keeps them for it. A frozen node's does not.
bool SimulatedCluster::can_take_datagrams(int endpoint) const
{
	if (!network.is_node(endpoint))
		return requester(endpoint).current_request_index >= 0;
	const SimulatedDevice &device = nodes[endpoint].device;
	const bool is_frozen = device.power == Power::stopped && device.is_frozen;
	return device.incarnation > 0 && !is_frozen;
}

void SimulatedCluster::record_address(int node, int requester)
{
	nodes[node].device.known_requesters.insert(requester);
}

void SimulatedCluster::deliver(int to, int from, std::vector<char> &&bytes)
{
	delivered_count++;
	delivered_bytes += bytes.size();
	if (network.is_node(to))
		nodes[to].receive(from, std::move(bytes));
	else
		deliver_to_requester(to, from, std::move(bytes));
}

void SimulatedCluster::deliver_to_requester(int endpoint, int from, std::vector<char> &&datagram)
{
	SimulatedRequester &taker = requester(endpoint);
	if (taker.power == Power::stopped) {
		taker.waiting_datagrams.push_back(WaitingDatagram{ .from = from, .bytes = std::move(datagram) });
		return;
	}
	env.record.mix_datagram_into_hash(endpoint, from, datagram.size());
	Requester &process = *requests[taker.current_request_index].process;
	const int before = process.tokens().tokens.size();
	process.receive_datagram(env.queue.now, from, std::move(datagram));
	const RequestId id = process.request_id();
	// A requester has no number until it has heard from enough nodes to choose one (0).
	if (id.number)
		env.numbers_in_run.try_emplace(id, number_of_request_at(taker.current_request_index));

	const int now = process.tokens().tokens.size();
	const int all = process.request().n_gen;
	for (int token = before + 1; token <= now; token++)
		env.record.write_event(endpoint_label(endpoint),
			common::Line("token")
				.put("requester", endpoint)
				.put("request", id.number)
				.put("n", token)
				.put("value", process.tokens().tokens[token - 1]));
	if (before < all && now >= all)
		env.record.write_event(endpoint_label(endpoint),
			common::Line("done").put("requester", endpoint).put("request", id.number).put("tokens", now));
	moments.record_tokens(before, now, all);
}

// ---- faults

// Of a node whose process runs.
static common::Line held_counts(const SimulatedNode &simulated_node)
{
	return common::Line("counts held")
		.put("held_requests", simulated_node.device.node->request_headers().held_request_count())
		.put("held_kv_caches", simulated_node.compute.kv_caches.size());
}

static common::Line storage_counts(const SimulatedNode &simulated_node)
{
	const SimulatedDevice &device = simulated_node.device;
	common::Line storage("counts storage");
	storage.put("storage_waited_ns", device.storage_wait_ns - simulated_node.counted_before.storage_wait_ns);
	if (device.node) {
		const Node::StoredBytes stored = device.node->stored_bytes();
		storage.put("stored_weights_bytes", stored.weights)
			.put("stored_tables_bytes", stored.tables)
			.put("stored_snapshots_bytes", stored.snapshots)
			.put("stored_log_bytes", simulated_node.storage.log_bytes());
	}
	return storage;
}

void SimulatedCluster::write_counts(int node)
{
	if (!env.record.has_reader())
		return;
	const SimulatedNode &simulated_node = nodes[node];
	const SimulatedDevice &device = simulated_node.device;
	const std::string who = device.name();
	const SimulatedNode::CountedBefore &before = simulated_node.counted_before;
	if (device.node) {
		env.record.write_event(who, common::Line("counts protocol").add(device.node->counts()));
		env.record.write_event(who, held_counts(simulated_node));
		env.record.write_event(who, common::Line("counts memory").add(device.of_process.most_held));
	}
	env.record.write_event(who,
		common::Line("counts core")
			.put("core_charged_ns", device.core_charged_ns - before.core_charged_ns)
			.put("core_waited", device.core_wait_count - before.core_wait_count)
			.put("core_wait_ns", device.core_wait_ns - before.core_wait_ns)
			.put("core_wait_most_ns", device.of_process.max_core_wait_ns));
	env.record.write_event(who, storage_counts(simulated_node));
	const FakeCompute::Counts &counts = simulated_node.compute.counts;
	env.record.write_event(who,
		common::Line("counts steps")
			.put("decode_steps", counts.decode_steps - before.compute.decode_steps)
			.put("decode_tokens", counts.decode_tokens - before.compute.decode_tokens)
			.put("prompt_steps", counts.prompt_steps - before.compute.prompt_steps)
			.put("prompt_tokens", counts.prompt_tokens - before.compute.prompt_tokens));
}

void SimulatedCluster::write_what_is_held(int node)
{
	const SimulatedNode &simulated_node = nodes[node];
	if (!env.record.has_reader() || !simulated_node.device.node)
		return;
	env.record.write_event(simulated_node.device.name(), held_counts(simulated_node));
	env.record.write_event(simulated_node.device.name(), storage_counts(simulated_node));
}

void SimulatedCluster::power_off(int endpoint)
{
	if (network.is_node(endpoint)) {
		SimulatedNode &node = nodes[endpoint];
		if (node.device.power == Power::off)
			return;
		died_at[endpoint] = env.queue.now;
		const int shard = node.device.node ? node.device.node->current_shard() : no_shard;
		write_counts(endpoint);  // the last of this process, which a real one that is killed cannot write
		node.power_off();
		network.lose_unsent(endpoint);
		env.record.write_event("run", common::Line("off").put("node", endpoint).put("shard", shard));
		return;
	}
	SimulatedRequester &stopped = requester(endpoint);
	if (stopped.power == Power::off)
		return;
	stopped.power_off();
	network.lose_unsent(endpoint);
	env.record.write_event("run", common::Line("off").put("requester", endpoint));
	if (stopped.current_request_index >= 0)
		schedule_request_after(stopped.current_request_index);
	start_requests_on_resume(stopped);
}

void SimulatedCluster::power_off_to_restart(int node)
{
	nodes[node].device.will_restart = true;
	power_off(node);
}

void SimulatedCluster::wipe_storage(int node)
{
	wiped_storage_count++;
	nodes[node].wipe();
}

void SimulatedCluster::restart(int node) { restart_node(node, StorageThen::kept); }

void SimulatedCluster::restart_wiped(int node) { restart_node(node, StorageThen::wiped); }

void SimulatedCluster::restart_node(int node, StorageThen storage)
{
	SimulatedDevice &device = nodes[node].device;
	if (device.power != Power::off)
		return;
	device.will_restart = false;
	env.record.write_event("run", common::Line("on").put("node", node).put("wiped", storage == StorageThen::wiped));
	start_node(node);
}

void SimulatedCluster::stop(int endpoint)
{
	if (network.is_node(endpoint)) {
		stop_node(endpoint, Stopped::process);
		return;
	}
	SimulatedRequester &stopped = requester(endpoint);
	if (stopped.power != Power::running)
		return;
	stopped.stop();
	env.record.write_event("run", common::Line("stop").put("requester", endpoint).put("frozen", false));
}

void SimulatedCluster::freeze(int node) { stop_node(node, Stopped::process_and_kernel); }

void SimulatedCluster::stop_node(int node, Stopped what)
{
	const bool is_frozen = what == Stopped::process_and_kernel;
	SimulatedNode &stopped = nodes[node];
	if (stopped.device.power != Power::running)
		return;
	if (is_frozen)
		stopped.freeze();
	else
		stopped.stop();
	stopped_at[node] = env.queue.now;
	env.record.write_event("run", common::Line("stop").put("node", node).put("frozen", is_frozen));
}

// The endpoint takes what arrived in the meantime. That was delivered when it arrived, and counts once.
void SimulatedCluster::resume(int endpoint)
{
	if (network.is_node(endpoint)) {
		SimulatedNode &node = nodes[endpoint];
		if (node.device.power != Power::stopped)
			return;
		env.record.write_event("run", common::Line("cont").put("node", endpoint));
		node.resume();
		return;
	}
	SimulatedRequester &resumed = requester(endpoint);
	if (resumed.power != Power::stopped)
		return;
	env.record.write_event("run", common::Line("cont").put("requester", endpoint));
	resumed.power = Power::running;
	for (WaitingDatagram &datagram : std::exchange(resumed.waiting_datagrams, {}))
		deliver_to_requester(endpoint, datagram.from, std::move(datagram.bytes));
	start_requests_on_resume(resumed);
}

void SimulatedCluster::corrupt_node(int node)
{
	nodes[node].compute.corrupt_kv_caches();
	env.record.write_event("run", common::Line("corrupt").put("node", node));
}

void SimulatedCluster::hang_node(int node)
{
	nodes[node].compute.is_hung = true;
	env.record.write_event("run", common::Line("hang").put("node", node));
}

void SimulatedCluster::lose_logs(int node)
{
	nodes[node].storage.lose_logs();
	env.record.write_event("run", common::Line("forget").put("node", node));
}

int SimulatedCluster::add_cut(
	const std::set<int> &first_side, const std::set<int> &second_side, const CutOptions &options)
{
	const int id = network.add_cut(first_side, second_side, options);
	common::Line line("cut");
	line.put("id", id).put("a", first_side).put("b", second_side);
	line.put("oneway", options.is_oneway && !second_side.empty()).put("for_good", options.is_permanent);
	env.record.write_event("run", line);
	return id;
}

void SimulatedCluster::remove_cut(int id)
{
	network.remove_cut(id);
	env.record.write_event("run", common::Line("heal").put("id", id));
}

// ---- whether a request can still be computed

const std::set<int> &SimulatedCluster::shards_of(int node, const std::map<int, StorageContents> &stored_instead) const
{
	const auto found = stored_instead.find(node);
	return found != stored_instead.end() ? found->second.shards : nodes[node].storage.shards;
}

const std::set<int> &SimulatedCluster::tables_of(int node, const std::map<int, StorageContents> &stored_instead) const
{
	const auto found = stored_instead.find(node);
	return found != stored_instead.end() ? found->second.tables : nodes[node].storage.tables;
}

int SimulatedCluster::count_unstored_shards(
	const std::set<int> &among, const std::map<int, StorageContents> &stored_instead) const
{
	std::set<int> stored;
	for (int node : among) {
		const std::set<int> &shards = shards_of(node, stored_instead);
		stored.insert(shards.begin(), shards.end());
	}
	return env.layout.S - common::narrow<int>(stored.size());
}

bool SimulatedCluster::is_feasible(
	const std::set<int> &among, const std::map<int, StorageContents> &stored_instead) const
{
	const Layout &layout = env.layout;
	const bool is_one_for_each_shard = std::ssize(among) >= layout.S;
	if (!is_one_for_each_shard || count_unstored_shards(among, stored_instead) != 0)
		return false;
	const auto are_tables_stored = [&](int stage) {
		return std::any_of(among.begin(), among.end(),
			[&](int node) { return tables_of(node, stored_instead).contains(stage); });
	};
	return std::all_of(layout.table_stages.begin(), layout.table_stages.end(), are_tables_stored);
}

bool SimulatedCluster::will_be_there(int node) const
{
	const SimulatedDevice &device = nodes[node].device;
	const bool is_on = device.power != Power::off || device.will_restart;
	return is_on && !network.is_cut_off_for_good(node);
}

bool SimulatedCluster::can_lose(const std::set<int> &lost, LossKind loss) const
{
	std::set<int> remaining_nodes;
	std::map<int, StorageContents> stored_instead;
	for (int node = 0; node < env.layout.N; node++) {
		const bool is_lost = lost.contains(node);
		const bool is_node_lost = is_lost && loss == LossKind::node;
		if (is_node_lost || !will_be_there(node))
			continue;
		remaining_nodes.insert(node);
		if (is_lost)
			stored_instead[node] =
				loss == LossKind::memory ? nodes[node].storage.written_objects() : StorageContents{};
	}
	return is_feasible(remaining_nodes, stored_instead);
}

}  // namespace simulator
