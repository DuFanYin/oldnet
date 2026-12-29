// llama.cpp's outputs for a prompt, as dump-ref writes them (experiments/llama/dump_ref.cpp).
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "common/indexed_vector.h"
#include "model/run/runner.h"

namespace experiments {

// The tensors saved of one step.
class ReferenceStep {
public:
	explicit ReferenceStep(std::string dir);
	const std::string &dir() const { return dir_; }
	// Nothing: it was not saved.
	std::optional<std::vector<float>> find(const std::string &name) const;

private:
	std::string dir_;
	std::map<std::string, size_t> float_counts_;
};

struct Reference {
	std::string dir;
	std::vector<int32_t> prompt;
	common::IndexedVector<int32_t> generated;
	// Of each generated token, the five tokens with the largest logits, and those to four decimals.
	common::IndexedVector<std::vector<std::pair<int, float>>> top_logits;

	explicit Reference(const std::string &reference_dir);
	// Step 0 is the prompt, step k the k-th generated token's. Nothing: none of its tensors were saved.
	std::optional<ReferenceStep> find_step(int step) const;
};

// The length of the difference, in lengths of the reference.
double relative_error(const std::vector<float> &values, const std::vector<float> &reference);
// The largest relative error of the tensors that the reference has. It is printed, or each tensor's too. 0 too if the
// two have no tensor in common; a tensor of another size counts as infinitely wrong.
enum class ErrorsPrinted { largest, every };
double compare(const ReferenceStep &reference, const std::vector<model::WatchedTensor> &tensors, ErrorsPrinted printed);

}  // namespace experiments
