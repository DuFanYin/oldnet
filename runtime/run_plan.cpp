#include "runtime/run_plan.h"

#include <algorithm>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "common/indexed_vector.h"
#include "common/numbers.h"
#include "common/parse_number.h"
#include "planning/budget.h"

using namespace protocol;

namespace runtime {

namespace {

// Reads the values that are left of a line. False if they are not these alone.
template <class... T> bool read_to_end(std::istringstream &words, T &...values)
{
	std::string rest;
	if (!(words >> ... >> values) || words >> rest)
		return false;
	words.clear();  // the end was reached, as it should be
	return true;
}

// Whether a line was read well and to its end: no word of it is left.
bool is_read_whole(std::istringstream &words)
{
	std::string rest;
	return !words.fail() && !(words >> rest);
}

// Reads a word, which is to be `name`, and the values after it. False if the line does not go on so.
template <class... T> bool read_named(std::istringstream &words, std::string_view name, T &...values)
{
	std::string word;
	return words >> word && word == name && static_cast<bool>((words >> ... >> values));
}

// Reads a plan line by line. What a line says goes into the plan at once, or is kept until the last line is read: then
// it is checked, and what follows from it is filled in.
class PlanReader {
public:
	explicit PlanReader(const std::string &path)
		: path_(path)
	{
	}
	RunPlan read();

private:
	[[noreturn]] void refuse(const std::string &why) const
	{
		throw std::runtime_error(std::format("plan {}: {}", path_, why));
	}
	[[noreturn]] void refuse_line(std::string_view why, const std::string &line) const
	{
		refuse(std::format("{}: {}", why, line));
	}

	void read_line(const std::string &line);
	bool read_device_line(const std::string &line, device::DeviceSpec &spec) const;
	void read_node_line(const std::string &line, std::istringstream &words);
	void read_stage_line(const std::string &line, std::istringstream &words);
	std::optional<uint64_t> read_graph_cap(const std::string &line, std::istringstream &words) const;

	void check() const;
	void check_device(const device::DeviceSpec &spec) const;

	void fill_in();
	device::Devices make_devices() const;

	const std::string path_;
	RunPlan plan_;
	int G_ = 0, P_ = 0, N_ = 0, shards_per_node_ = 1, n_ctx_ = Settings{}.n_ctx;
	std::optional<std::vector<int>> table_stages_;
	std::map<int, ModelShape::StageShape> stages_;
	std::vector<std::pair<std::string, std::string>> settings_;  // a setting's name, and its value
	device::DeviceSpec nominal_device_;
	std::vector<std::pair<std::string, std::string>> kind_lines_;  // a kind's name, and a line of a device's
	common::IndexedVector<std::string> kind_of_node_;              // its name. Empty: the nominal device
};

RunPlan PlanReader::read()
{
	std::ifstream file(path_);
	if (!file)
		throw std::runtime_error(std::format("cannot read the plan {}", path_));
	for (std::string line; std::getline(file, line);)
		read_line(line);
	check();
	fill_in();
	return std::move(plan_);
}

// ---------------------------------------------------------------- a line

void PlanReader::read_line(const std::string &line)
{
	std::istringstream words(line);
	std::string name;
	if (!(words >> name) || name[0] == '#' || read_device_line(line, nominal_device_))
		return;
	if (name == "model")
		words >> plan_.model;
	else if (name == "dir")
		words >> plan_.dir;
	else if (name == "layout")
		words >> G_ >> P_ >> N_;
	else if (name == "shards_per_node")
		words >> shards_per_node_;
	else if (name == "tables") {
		std::string text;
		words >> text;
		table_stages_ = common::parse_rising(text == "none" ? "" : text, 0);
		if (!table_stages_)
			refuse_line("tables <stages, rising> or none", line);
	} else if (name == "node")
		read_node_line(line, words);
	else if (name == "stage")
		read_stage_line(line, words);
	else if (name == "vocab") {
		if (!(words >> plan_.n_vocab) || plan_.n_vocab < 1)
			refuse_line("vocab <how many tokens the model has>", line);
	} else if (name == "link_up_mbit")
		words >> plan_.network.up_mbit;
	else if (name == "link_down_mbit")
		words >> plan_.network.down_mbit;
	else if (name == "link_delay_ms")
		words >> plan_.network.delay_ms;
	else if (name == "link_jitter_ms")
		words >> plan_.network.jitter_ms;
	else if (name == "link_loss")
		words >> plan_.network.loss;
	else if (name == "set") {
		auto &[setting, value] = settings_.emplace_back();
		words >> setting >> value;
	} else if (name == "n_ctx")
		words >> n_ctx_;
	else if (name == "device") {
		auto &[kind, device_line] = kind_lines_.emplace_back();
		words >> kind;
		std::getline(words >> std::ws, device_line);
		if (kind == plan_.devices.kinds[0].name)
			refuse_line(std::format("the {} device's lines have no name before them", kind), line);
	} else if (name == "products" || name == "product" || name == "ops" || name == "op") {
		plan_.cost_lines.push_back(line);  // (read by whoever charges the costs: runtime/emulated/host_costs.h)
		return;
	} else if (name == "calibrated") {
		std::getline(words >> std::ws, plan_.calibrated);
		words.clear();  // (it may say nothing)
	} else if (name == "threads")
		words >> plan_.threads;
	else if (name == "graph_cap")
		plan_.graph_cap = read_graph_cap(line, words);
	else if (name == "division") {
		std::string text;
		words >> text;
		const std::optional<std::vector<int>> first_layers = planning::parse_division(text);
		if (!first_layers || !plan_.division.empty())
			refuse_line("division <first layers of stages 1 to G - 1, rising>, once", line);
		plan_.division = *first_layers;
	} else if (name == "log_t0")
		words >> plan_.log_t0;
	else if (name == "dilation")
		words >> plan_.dilation;
	else
		refuse_line("unknown line", line);
	if (!is_read_whole(words))
		refuse_line("bad line, or a word too many", line);
}

// False if the line is none of a device's.
bool PlanReader::read_device_line(const std::string &line, device::DeviceSpec &spec) const
{
	std::istringstream words(line);
	std::string name;
	words >> name;
	if (name == "pad") {
		if (!read_to_end(words, spec.extra_ns_per_op_ns, spec.extra_ns_per_other_ns, spec.memory_gbs))
			refuse_line("pad <ops> <sw> <GB/s>", line);
	} else if (name == "cache_kib") {
		double kib = 0;
		words >> kib;
		spec.cache_bytes = kib > 0 ? static_cast<size_t>(kib * 1024) : 0;
	} else if (name == "core") {
		if (!read_to_end(words, spec.core.datagram_in_ns, spec.core.datagram_out_ns, spec.core.instruction_ps,
			    spec.core.message_instructions))
			refuse_line("core <in ns> <out ns> <instruction ps> <message instructions>", line);
	} else if (name == "storage_mbs")
		words >> spec.storage.rate_mbs;
	else if (name == "storage_ms")
		words >> spec.storage.latency_ms;
	else if (name == "storage_gb")
		words >> spec.storage.size_gb;
	else if (name == "memory") {
		double mib = 0;
		words >> mib;
		if (!(mib > 0) || mib > 1e9)
			refuse_line("memory <MiB>", line);
		spec.memory_bytes = common::mib_to_bytes(mib);
	} else if (name == "socket_max") {
		if (!read_to_end(words, spec.socket_limits.max_receive_bytes, spec.socket_limits.max_send_bytes) ||
			spec.socket_limits.max_receive_bytes <= 0 || spec.socket_limits.max_send_bytes <= 0)
			refuse_line("socket_max <rmem_max> <wmem_max>, bytes, each above 0", line);
	} else
		return false;
	if (!is_read_whole(words))
		refuse_line("bad line, or a word too many", line);
	return true;
}

void PlanReader::read_node_line(const std::string &line, std::istringstream &words)
{
	int node = -1;
	int port = 0;
	EndpointAddress address;
	std::string kind, rest;
	if (!(words >> node >> address.ip >> port) || (words >> kind && words >> rest) ||
		!std::in_range<uint16_t>(port))
		refuse_line("node <id> <ip> <port> [<device>]", line);
	words.clear();  // the end was reached, as it should be
	address.port = common::narrow<uint16_t>(port);
	if (node < 0 || node >= N_)
		refuse(std::format("node {} out of the layout's {} nodes", node, N_));
	plan_.node_addresses.resize(N_);
	plan_.node_addresses[node] = std::move(address);
	kind_of_node_.resize(N_);
	kind_of_node_[node] = std::move(kind);
}

void PlanReader::read_stage_line(const std::string &line, std::istringstream &words)
{
	int stage = -1;
	ModelShape::StageShape shape;
	bool ok = words >> stage && read_named(words, "weights", shape.weights_bytes) &&
		read_named(words, "tables", shape.tables_bytes) &&
		read_named(words, "history", shape.row_history_tokens) &&
		read_named(words, "handoff", shape.handoff.own, shape.handoff.added) &&
		read_named(words, "handed", shape.output_bytes_per_token);
	std::string next;
	ok = ok && words >> next;
	if (ok && next == "snapshot")
		ok = static_cast<bool>(words >> shape.snapshot_bytes >> shape.snapshot_position_bytes >> next);
	ok = ok && next == "allreduces" && stage >= 0 && shape.row_history_tokens >= 0;
	while (ok && !(words >> std::ws).eof()) {
		AllreduceBytes &allreduce = shape.allreduces.emplace_back();
		ok = static_cast<bool>(words >> allreduce.own >> allreduce.added);
	}
	if (!ok || !stages_.emplace(stage, std::move(shape)).second)
		refuse_line(
			"stage <g> weights <bytes> tables <bytes> history <tokens> handoff <own> <added> handed <bytes> "
			"allreduces [<own> <added>].., once a stage",
			line);
	words.clear();  // the end was reached, as it should be
}

std::optional<uint64_t> PlanReader::read_graph_cap(const std::string &line, std::istringstream &words) const
{
	std::string text;
	words >> text;
	if (text == "none")
		return std::nullopt;
	const std::optional<double> mib = common::parse_number<double>(text);
	if (!mib || !(*mib >= 0) || *mib > 1e9)
		refuse_line("graph_cap <MiB> or none", line);
	return common::mib_to_bytes(*mib);
}

// ---------------------------------------------------------------- what the lines say together

void PlanReader::check() const
{
	const bool has_layout = G_ >= 1 && P_ >= 1 && N_ >= 1;
	const bool has_every_node = plan_.node_addresses.size() == N_ &&
		std::ranges::none_of(plan_.node_addresses, [](const EndpointAddress &a) { return a.port == 0; });
	if (!has_layout || !has_every_node || plan_.model.empty() || plan_.dir.empty())
		refuse("needs model, dir, layout G P N, and a node line for each node");
	if (!plan_.division.empty() && std::cmp_not_equal(plan_.division.size(), G_ - 1))
		refuse(std::format(
			"a division of {} stages: {} first layers, not {}", G_, G_ - 1, plan_.division.size()));
	if (table_stages_ && !table_stages_->empty() && table_stages_->back() >= G_)
		refuse(std::format("tables of stage {}: the layout has {} stages", table_stages_->back(), G_));
	if (!stages_.empty() && stages_.rbegin()->first >= G_)
		refuse(std::format("a stage line of stage {}: the layout has {} stages", stages_.rbegin()->first, G_));
	const device::NetworkSpec &network = plan_.network;
	if (!(network.up_mbit > 0) || !(network.down_mbit > 0))
		refuse("link_up_mbit and link_down_mbit above 0");
	const bool is_loss_sound = network.loss >= 0 && network.loss < 1;
	if (!(network.delay_ms >= 0) || !(network.jitter_ms >= 0) || !is_loss_sound)
		refuse("link_delay_ms and link_jitter_ms 0 or more, link_loss 0 to below 1");
	if (!(plan_.dilation >= 1) || (plan_.dilation != 1 && !plan_.log_t0))
		refuse("a dilation of 1 or more, and with log_t0 (the device's clock is the host's from then)");
}

// A device's numbers are the plan's to say (device/device_lines.h). None is assumed here.
void PlanReader::check_device(const device::DeviceSpec &spec) const
{
	if (spec.is_cpu_emulated() && plan_.threads > 1)
		refuse("padding counts one thread's CPU: threads 1 with a pad line");
	if (spec.is_cpu_emulated() && !(spec.cache_bytes > 0 && spec.memory_gbs > 0))
		refuse("a pad line needs the device's bandwidth and cache_kib (each above 0)");
	if (spec.core.is_charged() && !spec.is_cpu_emulated())
		refuse("a core line needs a pad line (the device's compute waits behind its core's high work)");
	if (spec.storage.rate_mbs < 0 || spec.storage.latency_ms < 0 || spec.storage.size_gb < 0)
		refuse("storage_mbs, storage_ms and storage_gb 0 or more");
}

// ---------------------------------------------------------------- what follows from the lines

void PlanReader::fill_in()
{
	plan_.devices = make_devices();
	plan_.layout = make_block_layout(G_, P_, N_, shards_per_node_);
	if (table_stages_)
		plan_.layout.table_stages = *table_stages_;
	plan_.shape = ModelShape(G_);
	for (auto &[stage, shape] : stages_)
		plan_.shape.stages[stage] = std::move(shape);
	plan_.network.core = plan_.devices.nominal().core;
	plan_.settings.compute_threads = plan_.threads;
	// The times that follow from the network come before the settings, which may say one of them otherwise.
	plan_.settings.n_ctx = n_ctx_;
	set_from_network(plan_.settings, plan_.network);
	for (const auto &[setting, value] : settings_) {
		if (!set_setting(plan_.settings, setting, value))
			refuse(std::format("no setting {}, or {} is not a value of it", setting, value));
		plan_.is_timeout_set |= setting == "failure_timeout_ms";
	}
}

// Each kind of device is the nominal one but for the lines that name the kind.
device::Devices PlanReader::make_devices() const
{
	std::vector<device::DeviceKind> kinds;
	for (const auto &[name, line] : kind_lines_) {
		auto kind = std::ranges::find(kinds, name, &device::DeviceKind::name);
		if (kind == kinds.end())
			kind = kinds.insert(kinds.end(), { name, nominal_device_ });
		if (!read_device_line(line, kind->spec))
			refuse_line(std::format("device {}: not a line of a device's", name), line);
	}
	device::Devices devices(nominal_device_);
	for (const device::DeviceKind &kind : kinds) {
		std::vector<int> nodes;
		for (int node = 0; node < N_; node++)
			if (kind_of_node_[node] == kind.name)
				nodes.push_back(node);
		devices.add(kind.name, kind.spec, nodes);
	}
	for (int node = 0; node < N_; node++)
		if (const std::string &name = kind_of_node_[node];
			!name.empty() && !std::ranges::contains(devices.kinds, name, &device::DeviceKind::name))
			refuse(std::format("node {} is a device {}, which no line says", node, name));
	for (const device::DeviceKind &kind : devices.kinds)
		check_device(kind.spec);
	return devices;
}

}  // namespace

RunPlan read_plan(const std::string &path) { return PlanReader(path).read(); }

bool RunPlan::has_tokens(const std::vector<int32_t> &tokens) const
{
	return std::ranges::all_of(
		tokens, [&](int32_t token) { return token >= 0 && (n_vocab == 0 || token < n_vocab); });
}

}  // namespace runtime
