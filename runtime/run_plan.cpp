#include "runtime/run_plan.h"

#include <algorithm>
#include <charconv>
#include <format>
#include <fstream>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <utility>

using namespace protocol;

namespace runtime {

namespace {

// The number that the whole text is, or nothing.
template <class T> std::optional<T> parse_number(std::string_view text)
{
	T number{};
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), number);
	return error == std::errc() && end == text.data() + text.size() ? std::optional(number) : std::nullopt;
}

// The numbers of "a,b,..", each at least `min` and larger than the one before. Nothing if the text is not that.
std::optional<std::vector<int>> parse_rising(std::string_view text, int min)
{
	std::vector<int> numbers;
	while (!text.empty()) {
		const size_t comma = std::min(text.find(','), text.size());
		const std::optional<int> number = parse_number<int>(text.substr(0, comma));
		if (!number || *number < min || (!numbers.empty() && *number <= numbers.back()))
			return std::nullopt;
		numbers.push_back(*number);
		text.remove_prefix(std::min(comma + 1, text.size()));
	}
	return numbers;
}

// Reads the values that are left of a line. False if they are not these alone.
template <class... T> bool read_to_end(std::istringstream &words, T &...values)
{
	std::string rest;
	if (!(words >> ... >> values) || words >> rest)
		return false;
	words.clear();  // the end was reached, as it should be
	return true;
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
	int64_t read_graph_cap(const std::string &line, std::istringstream &words) const;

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
	std::vector<std::string> kind_of_node_;                        // its name. Empty: the nominal device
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
		table_stages_ = parse_rising(text == "none" ? "" : text, 0);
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
	} else if (name == "products" || name == "product" || name == "ops" || name == "op")
		plan_.cost_lines.push_back(line);
	else if (name == "calibrated") {
		std::getline(words >> std::ws, plan_.calibrated);
		words.clear();  // (it may say nothing)
	} else if (name == "threads")
		words >> plan_.threads;
	else if (name == "graph_cap")
		plan_.graph_cap = read_graph_cap(line, words);
	else if (name == "division") {
		std::string text;
		words >> text;
		const std::optional<std::vector<int>> first_layers = parse_division(text);
		if (!first_layers || !plan_.division.empty())
			refuse_line("division <first layers of stages 1 to G - 1, rising>, once", line);
		plan_.division = *first_layers;
	} else if (name == "log_t0")
		words >> plan_.log_t0;
	else if (name == "dilation")
		words >> plan_.dilation;
	else
		refuse_line("unknown line", line);
	if (words.fail())
		refuse_line("bad line", line);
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
		spec.cache_bytes = kib > 0 ? (size_t)(kib * 1024) : 0;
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
		spec.memory_bytes = (uint64_t)(mib * 1048576);
	} else if (name == "socket_max") {
		if (!read_to_end(words, spec.socket_limits.max_receive_bytes, spec.socket_limits.max_send_bytes) ||
			spec.socket_limits.max_receive_bytes <= 0 || spec.socket_limits.max_send_bytes <= 0)
			refuse_line("socket_max <rmem_max> <wmem_max>, bytes, each above 0", line);
	} else
		return false;
	if (words.fail())
		refuse_line("bad line", line);
	return true;
}

void PlanReader::read_node_line(const std::string &line, std::istringstream &words)
{
	int node = -1;
	EndpointAddress address;
	std::string kind, rest;
	if (!(words >> node >> address.ip >> address.port) || (words >> kind && words >> rest))
		refuse_line("node <id> <ip> <port> [<device>]", line);
	words.clear();  // the end was reached, as it should be
	if (node < 0 || node >= N_)
		refuse(std::format("node {} out of the layout's {} nodes", node, N_));
	plan_.node_addresses.resize((size_t)N_);
	plan_.node_addresses[(size_t)node] = std::move(address);
	kind_of_node_.resize((size_t)N_);
	kind_of_node_[(size_t)node] = std::move(kind);
}

void PlanReader::read_stage_line(const std::string &line, std::istringstream &words)
{
	const auto read_word = [&words](std::string_view expected) {
		std::string word;
		return words >> word && word == expected;
	};
	int stage = -1;
	ModelShape::StageShape shape;
	bool ok = words >> stage && stage >= 0;
	ok = ok && read_word("weights") && words >> shape.weights_bytes;
	ok = ok && read_word("tables") && words >> shape.tables_bytes;
	ok = ok && read_word("history") && words >> shape.row_history_tokens && shape.row_history_tokens >= 0;
	ok = ok && read_word("handoff") && words >> shape.handoff.own >> shape.handoff.added;
	ok = ok && read_word("handed") && words >> shape.output_bytes_per_token;
	ok = ok && read_word("allreduces");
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

int64_t PlanReader::read_graph_cap(const std::string &line, std::istringstream &words) const
{
	std::string text;
	words >> text;
	if (text == "none")
		return INT64_MAX;
	const std::optional<double> mib = parse_number<double>(text);
	if (!mib || !(*mib >= 0) || *mib > 1e9)
		refuse_line("graph_cap <MiB> or none", line);
	return (int64_t)(*mib * 1048576);
}

// ---------------------------------------------------------------- what the lines say together

void PlanReader::check() const
{
	if (G_ < 1 || P_ < 1 || N_ < 1 || (int)plan_.node_addresses.size() != N_ ||
		std::ranges::any_of(plan_.node_addresses, [](const EndpointAddress &a) { return a.port <= 0; }) ||
		plan_.model.empty() || plan_.dir.empty())
		refuse("needs model, dir, layout G P N, and a node line for each node");
	if (!plan_.division.empty() && (int)plan_.division.size() != G_ - 1)
		refuse(std::format(
			"a division of {} stages: {} first layers, not {}", G_, G_ - 1, plan_.division.size()));
	if (table_stages_ && !table_stages_->empty() && table_stages_->back() >= G_)
		refuse(std::format("tables of stage {}: the layout has {} stages", table_stages_->back(), G_));
	if (!stages_.empty() && stages_.rbegin()->first >= G_)
		refuse(std::format("a stage line of stage {}: the layout has {} stages", stages_.rbegin()->first, G_));
	const device::NetworkSpec &network = plan_.network;
	if (!(network.up_mbit > 0) || !(network.down_mbit > 0))
		refuse("link_up_mbit and link_down_mbit above 0");
	if (!(network.delay_ms >= 0) || !(network.jitter_ms >= 0) || !(network.loss >= 0 && network.loss < 1))
		refuse("link_delay_ms and link_jitter_ms 0 or more, link_loss 0 to below 1");
	if (!(plan_.dilation >= 1) || (plan_.dilation != 1 && !plan_.log_t0))
		refuse("a dilation of 1 or more, and with log_t0 (the device's clock is the host's from then)");
}

// A device's numbers are the plan's to say (device_lines). None is assumed here.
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
		plan_.shape.stages[(size_t)stage] = std::move(shape);
	plan_.network.core = plan_.devices.nominal().core;
	// The times that follow from the network come before the settings, which may say one of them otherwise.
	plan_.settings.n_ctx = n_ctx_;
	set_from_network(plan_.settings, plan_.network);
	for (const auto &[setting, value] : settings_)
		if (!set_setting(plan_.settings, setting, value))
			refuse(std::format("no setting {}, or {} is not a value of it", setting, value));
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
			if (kind_of_node_[(size_t)node] == kind.name)
				nodes.push_back(node);
		devices.add(kind.name, kind.spec, nodes);
	}
	for (int node = 0; node < N_; node++)
		if (const std::string &name = kind_of_node_[(size_t)node];
			!name.empty() && !std::ranges::contains(devices.kinds, name, &device::DeviceKind::name))
			refuse(std::format("node {} is a device {}, which no line says", node, name));
	for (const device::DeviceKind &kind : devices.kinds)
		check_device(kind.spec);
	return devices;
}

// The host's net.core.<name>.
int64_t host_socket_limit(const char *name)
{
	std::ifstream file(std::format("/proc/sys/net/core/{}", name));
	int64_t limit = 0;
	if (!(file >> limit) || limit <= 0)
		throw std::runtime_error(std::format("cannot read /proc/sys/net/core/{}", name));
	return limit;
}

}  // namespace

RunPlan read_plan(const std::string &path) { return PlanReader(path).read(); }

std::optional<std::vector<int>> parse_division(std::string_view text) { return parse_rising(text, 1); }

bool RunPlan::has_tokens(const std::vector<int32_t> &tokens) const
{
	return std::ranges::all_of(
		tokens, [&](int32_t token) { return token >= 0 && (n_vocab == 0 || token < n_vocab); });
}

std::vector<std::string> device_lines(const device::DeviceFacts &facts, double host_ghz, bool is_core_charged)
{
	std::vector<std::string> lines;
	if (facts.is_cpu_emulated()) {
		// how many ns more each ns of the host's work takes on the device
		const double ghz = host_ghz > 0 ? host_ghz : device::measured_core.host_ghz;
		lines.push_back(std::format("pad {:g} {:g} {:g}", std::max(0.0, ghz / facts.ops_ghz - 1),
			std::max(0.0, ghz / facts.other_ghz - 1), facts.memory_gbs));
		lines.push_back(std::format("cache_kib {}", facts.cache_kib));
		if (is_core_charged) {
			const device::CoreCosts core = device::make_core_costs(facts);
			lines.push_back(std::format("core {} {} {} {}", core.datagram_in_ns, core.datagram_out_ns,
				core.instruction_ps, core.message_instructions));
		}
	}
	lines.push_back(std::format("storage_mbs {:g}", facts.storage.rate_mbs));
	lines.push_back(std::format("storage_ms {:g}", facts.storage.latency_ms));
	lines.push_back(std::format("storage_gb {:g}", facts.storage.size_gb));
	const device::SocketLimits sockets = facts.socket_limits.is_given()
		? facts.socket_limits
		: device::SocketLimits{ host_socket_limit("rmem_max"), host_socket_limit("wmem_max") };
	lines.push_back(std::format("socket_max {} {}", sockets.max_receive_bytes, sockets.max_send_bytes));
	lines.push_back(std::format("memory {:g}", facts.memory_mib));
	lines.push_back(
		facts.graph_cap_mib < 0 ? "graph_cap none" : std::format("graph_cap {:g}", facts.graph_cap_mib));
	const device::NetworkSpec network;
	lines.push_back(std::format("link_up_mbit {:g}", network.up_mbit));
	lines.push_back(std::format("link_down_mbit {:g}", network.down_mbit));
	lines.push_back(std::format("link_delay_ms {:g}", network.delay_ms));
	lines.push_back(std::format("link_jitter_ms {:g}", network.jitter_ms));
	lines.push_back(std::format("link_loss {:g}", network.loss));
	return lines;
}

}  // namespace runtime
