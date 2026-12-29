#include "experiments/llama/model_check/reference.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <print>
#include <span>
#include <sstream>
#include <stdexcept>
#include <system_error>

#include "common/find_in.h"
#include "experiments/arguments.h"

namespace experiments {

static std::ifstream open_file(const std::string &path)
{
	std::ifstream file(path, std::ios::binary);
	if (!file)
		throw std::system_error(errno, std::generic_category(), std::format("cannot read {}", path));
	return file;
}

// A line of index.txt is a tensor's name, which may have spaces in it, and its four sizes.
ReferenceStep::ReferenceStep(std::string dir)
	: dir_(std::move(dir))
{
	const std::string path = dir_ + "/index.txt";
	std::ifstream index = open_file(path);
	for (std::string line; std::getline(index, line);) {
		size_t float_count = 1;
		for (int i = 0; i < 4; i++) {
			const size_t space = line.rfind(' ');
			if (space == std::string::npos)
				throw std::runtime_error(std::format("bad line in {}: {}", path, line));
			float_count *= to_number<uint64_t>(line.substr(space + 1), path);
			line.resize(space);
		}
		float_counts_[line] = float_count;
	}
}

std::optional<std::vector<float>> ReferenceStep::find(const std::string &name) const
{
	const size_t *float_count = common::find_in(float_counts_, name);
	if (!float_count)
		return std::nullopt;
	const std::string path = std::format("{}/{}.f32", dir_, name);
	std::ifstream file = open_file(path);
	std::vector<float> values(*float_count);
	const std::span<std::byte> stored = std::as_writable_bytes(std::span(values));
	// NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): a stream reads chars
	if (!file.read(reinterpret_cast<char *>(stored.data()), std::ssize(stored)))
		throw std::runtime_error(std::format("{} is shorter than its index says", path));
	return values;
}

// tokens.txt: "prompt" and the prompt's tokens, then for each generated token a line: the token, and a token:logit for
// each of the five best.
Reference::Reference(const std::string &reference_dir)
	: dir(reference_dir)
{
	std::ifstream tokens = open_file(dir + "/tokens.txt");
	for (std::string line; std::getline(tokens, line);) {
		std::istringstream words(line);
		int32_t token = 0;
		if (line.starts_with("prompt")) {
			words.ignore(std::ssize(std::string("prompt")));
			while (words >> token)
				prompt.push_back(token);
			continue;
		}
		words >> token;
		generated.push_back(token);
		std::vector<std::pair<int, float>> &best = top_logits.emplace_back();
		char colon = 0;
		float logit = 0;
		while (words >> token >> colon >> logit)
			best.emplace_back(token, logit);
	}
	if (prompt.empty())
		throw std::runtime_error(std::format("{}/tokens.txt has no prompt", dir));
}

std::optional<ReferenceStep> Reference::find_step(int step) const
{
	const std::string step_dir = std::format("{}/step{}", dir, step);
	if (!std::filesystem::exists(step_dir + "/index.txt"))
		return std::nullopt;
	return ReferenceStep(step_dir);
}

double relative_error(const std::vector<float> &values, const std::vector<float> &reference)
{
	double difference = 0, length = 0;
	for (size_t i = 0; i < reference.size(); i++) {
		const double wanted = static_cast<double>(reference[i]), d = static_cast<double>(values[i]) - wanted;
		difference += d * d;
		length += wanted * wanted;
	}
	return std::sqrt(difference / std::fmax(length, 1e-30));
}

double compare(const ReferenceStep &reference, const std::vector<model::WatchedTensor> &tensors, ErrorsPrinted printed)
{
	double worst = 0;
	std::string worst_name;
	int compared_count = 0;
	for (const model::WatchedTensor &tensor : tensors) {
		const std::optional<std::vector<float>> wanted = reference.find(tensor.name);
		if (!wanted)
			continue;
		const double error = wanted->size() == tensor.data.size() ? relative_error(tensor.data, *wanted)
									  : std::numeric_limits<double>::infinity();
		if (printed == ErrorsPrinted::every)
			std::println("  {:<24} rel {:.2e}", tensor.name, error);
		if (!(error <= worst)) {  // an error that is no number counts as the worst
			worst = error;
			worst_name = tensor.name;
		}
		compared_count++;
	}
	std::println(
		"  {} tensors compared in {}, worst rel {:.2e} {}", compared_count, reference.dir(), worst, worst_name);
	return worst;
}

}  // namespace experiments
