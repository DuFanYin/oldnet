#include "simulator/run/account.h"

#include <algorithm>
#include <format>
#include <print>

using namespace protocol;

namespace simulator {

static constexpr const char *class_names[piece_classes] = { "parts of the receiver's counterpart", "parts of another",
	"a sum's slices of the counterpart", "a sum's slices of another", "sums whole", "handed of the counterpart",
	"handed of another", "the rest" };
static constexpr const char *kind_names[kind_count] = { "", "the request", "tokens", "handed", "parts", "sums",
	"weights", "rows", "tables" };
static constexpr double mib = 1024.0 * 1024.0;

// ---- as the run goes

void Account::attach(SimulatedCluster &cluster, const SimulateOptions &options)
{
	cluster.env.step_times = &step_times_;
	watched_.node = options.account_node;
	watched_.from = s_to_ns(options.account_from);
	watched_.to = s_to_ns(options.account_to);
	true_placement_.emplace(cluster.env.graph);
	for (int32_t node = 0; node < cluster.env.layout.N; node++)
		last_shard_.push_back(cluster.env.layout.home_shard(node));
	cluster.network.on_send = [this, &cluster](int from, int to, const std::vector<char> &bytes) {
		record_datagram(cluster, from, to, bytes);
	};
}

// nullptr: not a node, or powered off.
static const Node *find_process(const SimulatedCluster &cluster, int endpoint)
{
	if (!cluster.env.layout.is_node(endpoint) || !cluster.has_process(endpoint))
		return nullptr;
	return cluster.nodes[(size_t)endpoint].device.node.get();
}

void Account::record_datagram(const SimulatedCluster &cluster, int from, int to, const std::vector<char> &bytes)
{
	const uint32_t group_id = cluster.env.model.group_id;
	const uint64_t now = cluster.env.queue.now;
	update_sender_shard(cluster, from);
	by_endpoint_.resize(std::max(by_endpoint_.size(), (size_t)std::max(from, to) + 1));
	bytes_between_[{ from, to }] += bytes.size();
	const std::optional<ReceivedPiece> received = decode_piece(bytes, group_id);
	// A piece's datagram counts as one with nothing else in it.
	const std::optional<Datagram> datagram = received ? Datagram{} : decode(bytes, group_id);
	if (!datagram) {
		unread_++;
		return;
	}
	count_datagram(from, to, *datagram);
	if (watched_.is_watching(from, to, now)) {
		if (datagram->wants_answer || !datagram->asks.empty())
			watched_.record_asks(from, to, now, *datagram);
		if (received)
			watched_.record_piece(from, to, now, received->piece);
	}
	if (received)
		count_piece(cluster, from, to, received->piece);
}

void Account::update_sender_shard(const SimulatedCluster &cluster, int from)
{
	const Node *sender = find_process(cluster, from);
	if (!sender || sender->current_shard() == last_shard_[(size_t)from])
		return;
	last_shard_[(size_t)from] = sender->current_shard();
	true_placement_->update_node(from, sender->current_shard(), {}, {});
}

void Account::count_datagram(int from, int to, const Datagram &datagram)
{
	EndpointTraffic &sender = by_endpoint_[(size_t)from];
	EndpointTraffic &receiver = by_endpoint_[(size_t)to];
	sender.sent_datagrams++;
	receiver.received_datagrams++;
	sender.sent_wants_answer += datagram.wants_answer;
	receiver.received_wants_answer += datagram.wants_answer;
	sender.sent_ask_datagrams += !datagram.asks.empty();
	receiver.received_ask_datagrams += !datagram.asks.empty();
	for (const Ask &ask : datagram.asks) {
		sender.sent_asks[(size_t)ask.name.kind]++;
		receiver.received_asks[(size_t)ask.name.kind]++;
	}
}

static PieceClass class_of(const ValueName &name, bool is_from_counterpart)
{
	switch (name.kind) {
	case ValueKind::partial_sum:
		return is_from_counterpart ? PieceClass::partial_sum_from_counterpart
					   : PieceClass::partial_sum_from_another;
	case ValueKind::sum:
		if (!name.is_slice())
			return PieceClass::whole_sum;
		return is_from_counterpart ? PieceClass::slice_from_counterpart : PieceClass::slice_from_another;
	case ValueKind::stage_output:
		return is_from_counterpart ? PieceClass::stage_output_from_counterpart
					   : PieceClass::stage_output_from_another;
	default:
		return PieceClass::rest;
	}
}

void Account::count_piece(const SimulatedCluster &cluster, int from, int to, const Piece &piece)
{
	const Node *receiver = find_process(cluster, to);
	const int32_t shard = receiver ? receiver->current_shard() : no_shard;
	// The counterpart depends on which nodes are present: those on the receiver's shard, and those on the shard
	// that produces the value.
	if (receiver)
		for (int32_t of : { shard, true_placement_->graph.producer_shard_for(piece.name, shard) })
			for (int32_t node : true_placement_->listed_nodes(of))
				true_placement_->set_failed(node, !find_process(cluster, node));
	const bool is_from_counterpart =
		shard != no_shard && true_placement_->counterpart(piece.name, shard, to) == from;
	EndpointTraffic &sender = by_endpoint_[(size_t)from];
	sender.sent_piece_datagrams++;
	sender.piece_bytes[(size_t)class_of(piece.name, is_from_counterpart)] += piece.bytes.size();
}

void WatchedTraffic::record_asks(int sender, int receiver, uint64_t now, const Datagram &datagram)
{
	const bool is_sent = sender == node;
	std::string line = std::format("{} {}{}:", is_sent ? "to" : "from", is_sent ? receiver : sender,
		datagram.wants_answer ? " asking" : "");
	for (const Ask &ask : datagram.asks)
		line += std::format(" {}[{}+{}]", ask.name.str(), ask.offset, ask.length);
	asks.emplace_back(now, line);
}

void WatchedTraffic::record_piece(int sender, int receiver, uint64_t now, const Piece &piece)
{
	const bool is_sent = sender == node;
	Pieces &of_value = pieces[{ is_sent, is_sent ? receiver : sender, piece.name }];
	if (of_value.count == 0)
		of_value.first = now;
	of_value.last = now;
	of_value.count++;
	of_value.bytes += piece.bytes.size();
}

// ---- where a request's time goes
// On each stage this goes by the node whose step ended last (SimulatedStepTimes::StageStepTimes). With one node on each
// shard, all others wait for that step.
//
// A decode step is a chain: stage 0 starts from the token of the step before, and each other stage from the stage
// before it. Its time on a stage has four parts: from the end of what it starts from until the compute side is asked
// for the step; the wait for the handoff's sum; the waits at its own all-reduces, the head's included; and the rest,
// computing or waiting for the core. The model's own time is printed beside the rest.
//
// The prompt's steps overlap from stage to stage, so they are averaged for one step on one stage.

namespace {

using StageTimes = std::vector<SimulatedStepTimes::StageStepTimes>;  // of one step, by stage

struct AccountedRequest {
	const SimulatedCluster &cluster;
	const uint32_t request;
	const Reference &reference;
	const Requester *const requester = cluster.process_of_request(request);
	const size_t stages = (size_t)cluster.env.layout.G;
	const int32_t prompt_steps = reference.steps.prompt_step_count();

	const StageTimes *ended_step(int32_t step) const;  // (nullptr: it did not end on every stage)
	double model_ms(size_t stage, int32_t step) const
	{
		return cluster.env.config.model.step_duration_ms((int)stage, reference.steps.token_count(step));
	}
	uint64_t started_at() const { return requester ? requester->started_at() : 0; }
};

// The times of some steps on a stage, added up.
struct StepSums {
	double step_count = 0;
	double before_start_s = 0;  // since the end of what it starts from
	double handoff_wait_s = 0;
	double allreduce_wait_s = 0;
	double allreduce_wait_count = 0;  // how many waits
	double rest_s = 0;
	double model_s = 0;

	void add(const SimulatedStepTimes::StageStepTimes &times, uint64_t from, double model_ms);
};

}  // namespace

const StageTimes *AccountedRequest::ended_step(int32_t step) const
{
	const auto &steps = cluster.env.step_times->steps;
	const auto found = steps.find({ request, step });
	if (found == steps.end() || found->second.size() != stages)
		return nullptr;
	const StageTimes &times = found->second;
	const bool has_ended = std::all_of(times.begin(), times.end(),
		[](const SimulatedStepTimes::StageStepTimes &on_stage) { return on_stage.ended_at != 0; });
	return has_ended ? &times : nullptr;
}

static uint64_t rest_ns(const SimulatedStepTimes::StageStepTimes &times)
{
	return times.ended_at - times.started_at - times.handoff_wait_ns - times.allreduce_wait_ns;
}

void StepSums::add(const SimulatedStepTimes::StageStepTimes &times, uint64_t from, double model_ms)
{
	step_count++;
	before_start_s += ((double)times.started_at - (double)from) / 1e9;
	handoff_wait_s += (double)times.handoff_wait_ns / 1e9;
	allreduce_wait_s += (double)times.allreduce_wait_ns / 1e9;
	allreduce_wait_count += times.allreduce_wait_count;
	rest_s += (double)rest_ns(times) / 1e9;
	model_s += model_ms / 1e3;
}

// When that ended which a decode step starts from on this stage: the stage before, or, on the first stage, the last
// stage of the step before.
static uint64_t previous_end(const StageTimes &times, const StageTimes &step_before, size_t stage)
{
	return stage > 0 ? times[stage - 1].ended_at : step_before.back().ended_at;
}

// The longest decode step by stage, with the steps before and after it: they show where a wait began.
static void print_longest_step(const AccountedRequest &request, int32_t longest)
{
	for (int32_t step = longest - 1; step <= longest + 1; step++) {
		const StageTimes *times = request.ended_step(step);
		const StageTimes *before = request.ended_step(step - 1);
		if (!times || !before)
			continue;
		std::string by_stage;
		for (size_t stage = 0; stage < request.stages; stage++) {
			const SimulatedStepTimes::StageStepTimes &on_stage = (*times)[stage];
			const double from = (double)previous_end(*times, *before, stage);
			by_stage += std::format(
				"; stage {}: asked {:.3f} s after what it goes on from, at {:.3f}, the handoff's sum {:.3f}, its all-reduces {:.3f}, "
				"the rest {:.3f}, ended at {:.3f}",
				stage, ((double)on_stage.started_at - from) / 1e9, (double)on_stage.started_at / 1e9,
				(double)on_stage.handoff_wait_ns / 1e9, (double)on_stage.allreduce_wait_ns / 1e9,
				(double)rest_ns(on_stage) / 1e9, (double)on_stage.ended_at / 1e9);
		}
		std::println("account: request {}, step {}{}{}", request.request, step,
			step == longest ? " (the longest)" : "", by_stage);
	}
}

static void print_decode_steps(const AccountedRequest &request)
{
	StepSums sums;
	double steps = 0;
	double period_s = 0;
	double longest_s = 0;
	int32_t longest = no_step;
	std::string each;
	for (int32_t step = request.prompt_steps; step <= request.reference.last_step(); step++) {
		const StageTimes *times = request.ended_step(step);
		const StageTimes *before = request.ended_step(step - 1);
		if (!times || !before)
			continue;
		const double took_s = (double)(times->back().ended_at - before->back().ended_at) / 1e9;
		steps++;
		period_s += took_s;
		each += std::format(" {}:{:.2f}", step, took_s);
		if (took_s > longest_s) {
			longest_s = took_s;
			longest = step;
		}
		for (size_t stage = 0; stage < request.stages; stage++)
			sums.add((*times)[stage], previous_end(*times, *before, stage), request.model_ms(stage, step));
	}
	if (steps == 0)
		return;
	std::println(
		"account: request {}, a decode step on average of {:.0f}: {:.3f} s from the step before's end to its own, through {} "
		"stages; from one stage's end to the next's step asked {:.3f} s; waiting for the handoff's sum {:.3f} s; at its "
		"own all-reduces {:.3f} s ({:.0f} of them); the rest of its steps, computing or waiting for the core, {:.3f} s "
		"(the model's own {:.3f} s)",
		request.request, steps, period_s / steps, request.stages, sums.before_start_s / steps,
		sums.handoff_wait_s / steps, sums.allreduce_wait_s / steps, sums.allreduce_wait_count / steps,
		sums.rest_s / steps, sums.model_s / steps);
	// Each step as step:seconds, to show where a pause is.
	std::println("account: request {}, each decode step, s from the step before's end to its own:{}",
		request.request, each);
	if (longest != no_step)
		print_longest_step(request, longest);
}

// The prompt's steps on average.
static void print_prompt_average(const AccountedRequest &request)
{
	StepSums sums;
	for (int32_t step = 0; step < request.prompt_steps; step++) {
		const StageTimes *times = request.ended_step(step);
		const StageTimes *before = request.ended_step(step - 1);
		if (!times)
			continue;
		for (size_t stage = 0; stage < request.stages; stage++) {
			// It starts from two things, the stage before and the step before on its own stage. The later
			// one counts.
			const uint64_t stage_before = stage > 0 ? (*times)[stage - 1].ended_at : request.started_at();
			const uint64_t step_before = before ? (*before)[stage].ended_at : 0;
			sums.add((*times)[stage], std::max(stage_before, step_before), request.model_ms(stage, step));
		}
	}
	const StageTimes *first = request.ended_step(0);
	const StageTimes *last = request.ended_step(request.prompt_steps - 1);
	if (sums.step_count == 0 || !first || !last || !request.requester)
		return;
	std::println(
		"account: request {}, the prompt's {} steps: the first leaves the last stage {:.3f} s after the request began, the "
		"last {:.3f} s; a step on a stage on average: asked {:.3f} s after what it goes on from (the stage before's "
		"step, or its own stage's step before, the later); waiting for the handoff's sum {:.3f} s; at its own all-reduces "
		"{:.3f} s ({:.1f} of them); the rest {:.3f} s (the model's own {:.3f} s)",
		request.request, request.prompt_steps, (double)(first->back().ended_at - request.started_at()) / 1e9,
		(double)(last->back().ended_at - request.started_at()) / 1e9, sums.before_start_s / sums.step_count,
		sums.handoff_wait_s / sums.step_count, sums.allreduce_wait_s / sums.step_count,
		sums.allreduce_wait_count / sums.step_count, sums.rest_s / sums.step_count,
		sums.model_s / sums.step_count);
}

// When each prompt step ends on the first stage and on the last: this shows where the pipeline is delayed.
static void print_each_prompt_step(const AccountedRequest &request)
{
	std::string each;
	for (int32_t step = 0; step < request.prompt_steps; step++)
		if (const StageTimes *times = request.ended_step(step))
			each += std::format(" {}:{:.2f}/{:.2f}", step, (double)times->front().ended_at / 1e9,
				(double)times->back().ended_at / 1e9);
	if (!each.empty())
		std::println(
			"account: request {}, each of the prompt's steps, s when it ends on the first stage / on the last:{}",
			request.request, each);
}

// The prompt's steps by stage: a pipeline goes at the pace of its slowest stage.
static void print_prompt_by_stage(const AccountedRequest &request)
{
	std::string stages;
	for (size_t stage = 0; stage < request.stages; stage++) {
		StepSums sums;
		for (int32_t step = 1; step < request.prompt_steps; step++) {
			const StageTimes *times = request.ended_step(step);
			const StageTimes *before = request.ended_step(step - 1);
			if (!times || !before)
				continue;
			const uint64_t stage_before = stage > 0 ? (*times)[stage - 1].ended_at : 0;
			sums.add((*times)[stage], std::max(stage_before, (*before)[stage].ended_at),
				request.model_ms(stage, step));
		}
		if (sums.step_count > 0)
			stages += std::format("; {}: {:.3f} + {:.3f} + {:.3f} + {:.3f}", stage,
				sums.before_start_s / sums.step_count, sums.handoff_wait_s / sums.step_count,
				sums.allreduce_wait_s / sums.step_count, sums.rest_s / sums.step_count);
	}
	if (!stages.empty())
		std::println(
			"account: request {}, the prompt's steps after the first on each stage, s on average (asked after what it goes on "
			"from + waiting for the handoff's sum + at its all-reduces + the rest){}",
			request.request, stages);
}

// ---- the uplinks, and what they carried

static double run_ns(const SimulatedCluster &cluster) { return (double)std::max<uint64_t>(cluster.env.queue.now, 1); }

// The share of the run in which a node's uplink was busy.
static double uplink_busy_share(const SimulatedCluster &cluster, int node)
{
	return (size_t)node < cluster.network.uplink_busy_ns.size()
		? (double)cluster.network.uplink_busy_ns[(size_t)node] / run_ns(cluster)
		: 0;
}

// At the run's end (no_shard, no_stage: on no shard, or powered off).
static int32_t shard_of(const SimulatedCluster &cluster, int node)
{
	const Node *process = cluster.nodes[(size_t)node].device.node.get();
	return process ? process->current_shard() : no_shard;
}
static int stage_of(const SimulatedCluster &cluster, int node)
{
	const int32_t shard = shard_of(cluster, node);
	return shard != no_shard ? cluster.env.layout.stage(shard) : no_stage;
}

// The uplinks of a stage's nodes: their busy share on average, and the busiest node's ("": the stage has no node).
static std::string describe_uplinks(const SimulatedCluster &cluster, int stage)
{
	double sum = 0;
	double max_busy = 0;
	int nodes = 0;
	int busiest = no_node;
	for (int node = 0; node < cluster.env.layout.N; node++) {
		if (stage_of(cluster, node) != stage)
			continue;
		const double busy = uplink_busy_share(cluster, node);
		nodes++;
		sum += busy;
		if (busiest == no_node || busy > max_busy) {
			max_busy = busy;
			busiest = node;
		}
	}
	if (nodes == 0)
		return "";
	const std::string place = stage == no_stage ? "on no shard" : std::to_string(stage);
	return std::format("; {}: {:.1f}%, node {} {:.1f}%", place, 100 * sum / nodes, busiest, 100 * max_busy);
}

// The uplinks by stage. A node counts for the stage it is on at the end. Those on no shard are taken together.
static void print_uplinks(const SimulatedCluster &cluster)
{
	std::string links = describe_uplinks(cluster, no_stage);
	for (int stage = 0; stage < cluster.env.layout.G; stage++)
		links += describe_uplinks(cluster, stage);
	std::println("account: the links up by stage, busy of the run on average and the busiest node's{}", links);
}

static bool is_not_from_counterpart(PieceClass piece_class)
{
	return piece_class == PieceClass::partial_sum_from_another || piece_class == PieceClass::slice_from_another ||
		piece_class == PieceClass::whole_sum || piece_class == PieceClass::stage_output_from_another;
}

// The pieces sent, by class. The model of a step's time assumes that every value comes from the asker's counterpart.
// The bytes by stage are those for which that is not so.
void Account::print_pieces(const SimulatedCluster &cluster) const
{
	struct StageBytes {
		double all = 0;
		double not_from_counterpart = 0;
	};
	std::array<double, piece_classes> by_class{};
	std::vector<StageBytes> by_stage((size_t)cluster.env.layout.G);
	const size_t nodes = std::min((size_t)cluster.env.layout.N, by_endpoint_.size());
	for (size_t node = 0; node < nodes; node++) {
		const int stage = stage_of(cluster, (int)node);
		for (size_t piece_class = 0; piece_class < piece_classes; piece_class++) {
			const double bytes = (double)by_endpoint_[node].piece_bytes[piece_class];
			by_class[piece_class] += bytes;
			if (stage == no_stage)
				continue;
			by_stage[(size_t)stage].all += bytes;
			if (is_not_from_counterpart((PieceClass)piece_class))
				by_stage[(size_t)stage].not_from_counterpart += bytes;
		}
	}
	std::string classes;
	for (size_t piece_class = 0; piece_class < piece_classes; piece_class++)
		classes += std::format("{}{} {:.0f}", piece_class > 0 ? ", " : "", class_names[piece_class],
			by_class[piece_class] / mib);
	std::string stages;
	for (size_t stage = 0; stage < by_stage.size(); stage++)
		stages += std::format("; {}: {:.0f} of {:.0f}", stage, by_stage[stage].not_from_counterpart / mib,
			by_stage[stage].all / mib);
	std::println(
		"account: the pieces the nodes sent, MiB: {} ({} datagrams not read); of another than the counterpart or a sum whole, by the "
		"sender's stage{}",
		classes, unread_, stages);
}

// What the three nodes with the busiest uplinks sent and to whom, and every node on no shard.
void Account::print_busiest_nodes(const SimulatedCluster &cluster) const
{
	const int nodes = cluster.env.layout.N;
	constexpr size_t busiest_count = 3;
	std::vector<int> shown;
	for (int node = 0; node < nodes; node++)
		shown.push_back(node);
	std::stable_sort(shown.begin(), shown.end(),
		[&](int a, int b) { return uplink_busy_share(cluster, a) > uplink_busy_share(cluster, b); });
	shown.resize(std::min(busiest_count, shown.size()));
	for (int node = 0; node < nodes; node++)
		if (stage_of(cluster, node) == no_stage && std::find(shown.begin(), shown.end(), node) == shown.end())
			shown.push_back(node);
	for (int node : shown)
		print_node(cluster, node);
}

static std::string describe_asks(const std::array<uint64_t, kind_count> &asks)
{
	std::string text;
	for (size_t kind = 1; kind < kind_count; kind++)
		if (asks[kind])
			text += std::format(", {} {}", kind_names[kind], asks[kind]);
	return text;
}

static std::string describe_pieces(const EndpointTraffic &traffic)
{
	std::string text;
	for (size_t piece_class = 0; piece_class < piece_classes; piece_class++)
		if (traffic.piece_bytes[piece_class])
			text += std::format("{}{} {:.1f}", text.empty() ? "" : ", ", class_names[piece_class],
				(double)traffic.piece_bytes[piece_class] / mib);
	return text.empty() ? "none" : text;
}

namespace {

// The bytes a node sent, by where the receivers are.
struct SentTo {
	double all = 0;
	double own_shard = 0;
	double own_stage = 0;
	double stage_after = 0;
	double stage_before = 0;
	double rest = 0;
	int receivers = 0;
};

}  // namespace

static SentTo sent_to(
	const SimulatedCluster &cluster, const std::map<std::pair<int, int>, uint64_t> &bytes_between, int node)
{
	const int32_t shard = shard_of(cluster, node);
	const int stage = stage_of(cluster, node);
	SentTo sent;
	const auto sum_for = [&](int receiver) -> double & {
		const bool is_node = cluster.env.layout.is_node(receiver);
		const int its_stage = is_node ? stage_of(cluster, receiver) : no_stage;
		if (stage == no_stage || its_stage == no_stage)
			return sent.rest;
		if (its_stage == stage)
			return shard_of(cluster, receiver) == shard ? sent.own_shard : sent.own_stage;
		if (its_stage == stage + 1)
			return sent.stage_after;
		if (its_stage == stage - 1)
			return sent.stage_before;
		return sent.rest;
	};
	for (const auto &[between, bytes] : bytes_between) {
		const auto &[from, to] = between;
		if (from != node)
			continue;
		sent.all += (double)bytes;
		sent.receivers++;
		sum_for(to) += (double)bytes;
	}
	return sent;
}

void Account::print_node(const SimulatedCluster &cluster, int node) const
{
	const SimulatedDevice &device = cluster.nodes[(size_t)node].device;
	const Node *process = device.node.get();
	const int stage = stage_of(cluster, node);
	const std::string where = stage == no_stage
		? "on no shard"
		: std::format("shard {} of stage {}", process->current_shard(), stage);
	const SentTo sent = sent_to(cluster, bytes_between_, node);
	const EndpointTraffic traffic =
		(size_t)node < by_endpoint_.size() ? by_endpoint_[(size_t)node] : EndpointTraffic{};
	const Node::Counts counts = process ? process->counts() : Node::Counts{};
	const double run_s = run_ns(cluster) / 1e9;
	const double waited_ms = device.core_wait_count
		? (double)device.core_wait_ns / (double)device.core_wait_count / 1e6
		: 0;  // on average
	std::println(
		"account: node {} ({}), its link up busy {:.1f}% of the run: {:.1f} MiB sent to {} others: {:.1f} to its shard's, {:.1f} to "
		"its stage's other, {:.1f} to the stage after's, {:.1f} to the stage before's, {:.1f} to the rest; its pieces, MiB: {}; "
		"{} datagrams sent ({:.0f} a second): {} with a piece, {} asking, {} with asks{}; {} sent to it ({:.0f} a second): {} asking, "
		"{} with asks{}; pieces taken {}, of them not used {}; its core at the protocol's and the kernel's work {:.1f}% of the "
		"run, {} inputs waited for it, {:.1f} ms on average, {:.1f} at the most",
		node, where, 100 * uplink_busy_share(cluster, node), sent.all / mib, sent.receivers,
		sent.own_shard / mib, sent.own_stage / mib, sent.stage_after / mib, sent.stage_before / mib,
		sent.rest / mib, describe_pieces(traffic), traffic.sent_datagrams,
		(double)traffic.sent_datagrams / run_s, traffic.sent_piece_datagrams, traffic.sent_wants_answer,
		traffic.sent_ask_datagrams, describe_asks(traffic.sent_asks), traffic.received_datagrams,
		(double)traffic.received_datagrams / run_s, traffic.received_wants_answer,
		traffic.received_ask_datagrams, describe_asks(traffic.received_asks), counts.pieces_in,
		counts.pieces_unused, 100 * (double)device.core_charged_ns / run_ns(cluster), device.core_wait_count,
		waited_ms, (double)device.max_core_wait_ns / 1e6);
}

// In the order they began.
void Account::print_watched_node() const
{
	if (watched_.node == no_node)
		return;
	std::vector<std::pair<uint64_t, std::string>> lines = watched_.asks;
	for (const auto &[key, pieces] : watched_.pieces)
		lines.emplace_back(pieces.first,
			std::format("{} {}: pieces of {} until {:.3f}, {} of them, {} bytes",
				key.is_sent ? "to" : "from", key.peer, key.value.str(), (double)pieces.last / 1e9,
				pieces.count, pieces.bytes));
	std::stable_sort(lines.begin(), lines.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
	for (const auto &[began, line] : lines)
		std::println("account: {:.3f} node {} {}", (double)began / 1e9, watched_.node, line);
}

void Account::print(const SimulatedCluster &cluster) const
{
	print_watched_node();
	for (const auto &[number, reference] : cluster.env.references) {
		const AccountedRequest request{ .cluster = cluster, .request = number, .reference = reference };
		print_decode_steps(request);
		print_prompt_average(request);
		print_each_prompt_step(request);
		print_prompt_by_stage(request);
	}
	print_uplinks(cluster);
	print_pieces(cluster);
	print_busiest_nodes(cluster);
}

}  // namespace simulator
