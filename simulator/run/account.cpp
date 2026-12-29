#include "simulator/run/account.h"

#include <algorithm>
#include <format>
#include <print>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/time.h"

using namespace protocol;

namespace simulator {

namespace {

struct ClassInfo {
	const char *name;
	bool is_not_from_counterpart = false;
};

}  // namespace

static constexpr ClassInfo class_infos[piece_classes] = {
	// by PieceClass
	{ "parts of the receiver's counterpart" },
	{ "parts of another", true },
	{ "a sum's slices of the counterpart" },
	{ "a sum's slices of another", true },
	{ "sums whole", true },
	{ "handed of the counterpart" },
	{ "handed of another", true },
	{ "the rest" },
};
static constexpr auto kind_names = std::to_array<const char *>(
	{ "", "the request", "tokens", "handed", "parts", "sums", "weights", "rows", "tables", "snapshots" });
static_assert(kind_names.size() == kind_count);
static constexpr double mib = 1024.0 * 1024.0;

// ---- as the run goes

void Account::attach(SimulatedCluster &cluster, const SimulateOptions &options)
{
	watched_.node = options.account_node;
	watched_.from = Time::from_ns(common::s_to_ns(options.account_from));
	watched_.to = Time::from_ns(common::s_to_ns(options.account_to));
	true_placement_.emplace(cluster.env.graph);
	for (int32_t node = 0; node < cluster.env.layout.N; node++)
		last_shard_.push_back(cluster.env.layout.home_shard(node));
	cluster.network.on_send = [this, &cluster](int from, int to, const std::vector<char> &bytes) {
		record_datagram(cluster, from, to, bytes);
	};
}

// nullptr: not a node, or off.
static const Node *find_process(const SimulatedCluster &cluster, int endpoint)
{
	if (!cluster.env.layout.is_node(endpoint) || !cluster.has_process(endpoint))
		return nullptr;
	return cluster.nodes[endpoint].device.node.get();
}

void Account::record_datagram(const SimulatedCluster &cluster, int from, int to, const std::vector<char> &bytes)
{
	const uint32_t group_id = cluster.env.model.group_id;
	const Time now = cluster.env.queue.now;
	update_sender_shard(cluster, from);
	by_endpoint_.resize(std::max({ by_endpoint_.size(), from + 1, to + 1 }));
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
	if (!sender || sender->current_shard() == last_shard_[from])
		return;
	last_shard_[from] = sender->current_shard();
	true_placement_->update_node(from, sender->current_shard(), {}, {});
}

void Account::count_datagram(int from, int to, const Datagram &datagram)
{
	EndpointTraffic &sender = by_endpoint_[from];
	EndpointTraffic &receiver = by_endpoint_[to];
	sender.sent_datagrams++;
	receiver.received_datagrams++;
	sender.sent_wants_answer += datagram.wants_answer;
	receiver.received_wants_answer += datagram.wants_answer;
	sender.sent_ask_datagrams += !datagram.asks.empty();
	receiver.received_ask_datagrams += !datagram.asks.empty();
	for (const Ask &ask : datagram.asks) {
		sender.sent_asks[std::to_underlying(ask.name.kind)]++;
		receiver.received_asks[std::to_underlying(ask.name.kind)]++;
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
	case ValueKind::request:
	case ValueKind::token:
	case ValueKind::weights:
	case ValueKind::table_rows:
	case ValueKind::tables:
	case ValueKind::snapshot:
		break;
	}
	return PieceClass::rest;
}

void Account::count_piece(const SimulatedCluster &cluster, int from, int to, const Piece &piece)
{
	const Node *receiver = find_process(cluster, to);
	const int32_t shard = receiver ? receiver->current_shard() : no_shard;
	// The counterpart depends on which nodes of these two shards are present.
	if (receiver)
		for (int32_t of : { shard, true_placement_->graph().producer_shard_for(piece.name, shard) })
			for (int32_t node : true_placement_->listed_nodes(of))
				true_placement_->set_failed(node, !find_process(cluster, node));
	const bool is_from_counterpart =
		shard != no_shard && true_placement_->counterpart(piece.name, shard, to) == from;
	EndpointTraffic &sender = by_endpoint_[from];
	sender.sent_piece_datagrams++;
	sender.piece_bytes[std::to_underlying(class_of(piece.name, is_from_counterpart))] += piece.bytes.size();
}

void WatchedTraffic::record_asks(int sender, int receiver, Time now, const Datagram &datagram)
{
	const bool is_sent = sender == node;
	std::string line = std::format("{} {}{}:", is_sent ? "to" : "from", is_sent ? receiver : sender,
		datagram.wants_answer ? " asking" : "");
	for (const Ask &ask : datagram.asks)
		line += std::format(" {}[{}+{}]", ask.name.str(), ask.offset, ask.length);
	asks.emplace_back(now, line);
}

void WatchedTraffic::record_piece(int sender, int receiver, Time now, const Piece &piece)
{
	const bool is_sent = sender == node;
	Pieces &of_value = pieces[{ is_sent, is_sent ? receiver : sender, piece.name }];
	if (of_value.count == 0)
		of_value.first = now;
	of_value.last = now;
	of_value.count++;
	of_value.bytes += piece.bytes.size();
}

// ---- the uplinks, and what they carried

static uint64_t run_ns(const SimulatedCluster &cluster) { return std::max<uint64_t>(cluster.env.queue.now.ns(), 1); }

static double uplink_busy_share(const SimulatedCluster &cluster, int node)
{
	return cluster.network.uplink_busy_ns.has(node)
		? common::ratio(cluster.network.uplink_busy_ns[node], run_ns(cluster))
		: 0;
}

// At the run's end. A node that is off counts on the shard it was on.
static int32_t shard_of(const SimulatedCluster &cluster, int node)
{
	const Node *process = cluster.nodes[node].device.node.get();
	return process ? process->current_shard() : no_shard;
}
static int stage_of(const SimulatedCluster &cluster, int node)
{
	const int32_t shard = shard_of(cluster, node);
	return shard != no_shard ? cluster.env.layout.stage(shard) : no_stage;
}

// "": the stage has no node.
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

static void print_uplinks(const SimulatedCluster &cluster)
{
	std::string links = describe_uplinks(cluster, no_stage);
	for (int stage = 0; stage < cluster.env.layout.G; stage++)
		links += describe_uplinks(cluster, stage);
	std::println("account: the links up by stage, busy of the run on average and the busiest node's{}", links);
}

// The model of a step's time assumes that every value comes from the asker's counterpart. The bytes by stage are those
// for which that is not so.
void Account::print_pieces(const SimulatedCluster &cluster) const
{
	struct StageBytes {
		double all = 0;
		double not_from_counterpart = 0;
	};
	std::array<double, piece_classes> by_class{};
	IndexedVector<StageBytes> by_stage(cluster.env.layout.G);
	const int nodes = std::min(cluster.env.layout.N, by_endpoint_.size());
	for (int node = 0; node < nodes; node++) {
		const int stage = stage_of(cluster, node);
		for (size_t piece_class = 0; piece_class < piece_classes; piece_class++) {
			const double bytes = static_cast<double>(by_endpoint_[node].piece_bytes[piece_class]);
			by_class[piece_class] += bytes;
			if (stage == no_stage)
				continue;
			by_stage[stage].all += bytes;
			if (class_infos[piece_class].is_not_from_counterpart)
				by_stage[stage].not_from_counterpart += bytes;
		}
	}
	std::string classes;
	for (size_t piece_class = 0; piece_class < piece_classes; piece_class++)
		classes += std::format("{}{} {:.0f}", piece_class > 0 ? ", " : "", class_infos[piece_class].name,
			by_class[piece_class] / mib);
	std::string stages;
	for (int stage = 0; stage < by_stage.size(); stage++)
		stages += std::format("; {}: {:.0f} of {:.0f}", stage, by_stage[stage].not_from_counterpart / mib,
			by_stage[stage].all / mib);
	std::println(
		"account: the pieces the nodes sent, MiB: {} ({} datagrams not read); of another than the counterpart or a sum whole, by the "
		"sender's stage{}",
		classes, unread_, stages);
}

// Those with the busiest uplinks, and every node on no shard.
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
			text += std::format("{}{} {:.1f}", text.empty() ? "" : ", ", class_infos[piece_class].name,
				static_cast<double>(traffic.piece_bytes[piece_class]) / mib);
	return text.empty() ? "none" : text;
}

namespace {

// Bytes, by where the receivers are.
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
		sent.all += static_cast<double>(bytes);
		sent.receivers++;
		sum_for(to) += static_cast<double>(bytes);
	}
	return sent;
}

void Account::print_node(const SimulatedCluster &cluster, int node) const
{
	const SimulatedDevice &device = cluster.nodes[node].device;
	const Node *process = device.node.get();
	const int stage = stage_of(cluster, node);
	const std::string where = stage == no_stage
		? "on no shard"
		: std::format("shard {} of stage {}", process->current_shard(), stage);
	const SentTo sent = sent_to(cluster, bytes_between_, node);
	const EndpointTraffic traffic = by_endpoint_.has(node) ? by_endpoint_[node] : EndpointTraffic{};
	const Node::Counts counts = process ? process->counts() : Node::Counts{};
	const double run_s = common::ns_to_s(run_ns(cluster));
	const double waited_ms =
		device.core_wait_count ? common::ratio(device.core_wait_ns, device.core_wait_count) / 1e6 : 0;
	std::println(
		"account: node {} ({}), its link up busy {:.1f}% of the run: {:.1f} MiB sent to {} others: {:.1f} to its shard's, {:.1f} to "
		"its stage's other, {:.1f} to the stage after's, {:.1f} to the stage before's, {:.1f} to the rest; its pieces, MiB: {}; "
		"{} datagrams sent ({:.0f} a second): {} with a piece, {} asking, {} with asks{}; {} sent to it ({:.0f} a second): {} asking, "
		"{} with asks{}; pieces taken {}, of them not used {}; its core at the protocol's and the kernel's work {:.1f}% of the "
		"run, {} inputs waited for it, {:.1f} ms on average, {:.1f} at the most",
		node, where, 100 * uplink_busy_share(cluster, node), sent.all / mib, sent.receivers,
		sent.own_shard / mib, sent.own_stage / mib, sent.stage_after / mib, sent.stage_before / mib,
		sent.rest / mib, describe_pieces(traffic), traffic.sent_datagrams,
		static_cast<double>(traffic.sent_datagrams) / run_s, traffic.sent_piece_datagrams,
		traffic.sent_wants_answer, traffic.sent_ask_datagrams, describe_asks(traffic.sent_asks),
		traffic.received_datagrams, static_cast<double>(traffic.received_datagrams) / run_s,
		traffic.received_wants_answer, traffic.received_ask_datagrams, describe_asks(traffic.received_asks),
		counts.pieces_in, counts.pieces_unused,
		100 * static_cast<double>(device.core_charged_ns) / static_cast<double>(run_ns(cluster)),
		device.core_wait_count, waited_ms, common::ns_to_ms(device.max_core_wait_ns));
}

void Account::print_watched_node() const
{
	if (watched_.node == no_node)
		return;
	std::vector<std::pair<Time, std::string>> lines = watched_.asks;
	for (const auto &[key, pieces] : watched_.pieces)
		lines.emplace_back(pieces.first,
			std::format("{} {}: pieces of {} until {:.3f}, {} of them, {} bytes",
				key.is_sent ? "to" : "from", key.peer, key.value.str(),
				common::ns_to_s(pieces.last.ns()), pieces.count, pieces.bytes));
	std::stable_sort(lines.begin(), lines.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
	for (const auto &[began, line] : lines)
		std::println("account: {:.3f} node {} {}", common::ns_to_s(began.ns()), watched_.node, line);
}

void Account::print(const SimulatedCluster &cluster) const
{
	print_watched_node();
	print_uplinks(cluster);
	print_pieces(cluster);
	print_busiest_nodes(cluster);
}

}  // namespace simulator
