// The step values that a request's run holds whole in memory. The request itself and its tokens are in RequestHeaders.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "protocol/base/bytes.h"
#include "protocol/base/memory.h"
#include "protocol/base/names.h"

namespace protocol {

// What a held value costs in memory besides its bytes, at most: its map entry with its name, its vector's header and
// the allocator's. It covers a run's value (RunValues) and one read for others (ReadsForPeers).
constexpr uint64_t value_overhead_bytes = 224;

// The sizes of a stage's values in bytes per token, for the memory budget (max_run_values). PLE: the per-layer
// embedding, which one layer of the model has, with an all-reduce of its own.
struct BytesPerToken {
	uint64_t sums = 0;             // the sums of one layer's all-reduces, without the PLE layer's own
	int allreduces = 0;            // how many all-reduces those are
	uint64_t ple_sum = 0;          // the sum of the PLE layer's own all-reduce
	uint64_t max_partial_sum = 0;  // the largest partial sum
	uint64_t stage_output = 0;
	uint64_t handoff = 0;     // one partial sum of the handoff, as large as the handoff's sum
	uint64_t table_rows = 0;  // the table rows the stage reads (0: it reads none)
};

// The bytes of a held value never change, and they outlive it while the uplink or the storage shares them
// (share_bytes).
class RunValues {
public:
	// Why a value is held, and so how long. Its name does not tell: a partial sum of the head may be an input of
	// the node's own step, or produced for another node.
	enum class RetainReason : uint8_t {
		step,       // for this node's own steps (RequestRun::drop_unneeded_values)
		on_demand,  // for other nodes, while they ask for it (OnDemandValues)
	};
	struct HeldValue {
		SharedBytes bytes_ptr;
		RetainReason reason = RetainReason::step;
		const std::vector<char> &bytes() const { return *bytes_ptr; }
	};

	// changed: gets each name that comes to be held or is dropped, in the order this happens, but not a name whose
	// value is replaced.
	explicit RunValues(std::vector<ValueName> &changed)
		: changed_(changed)
	{
	}

	// Replaces a held value of the same name, and its reason.
	void put(const ValueName &name, std::vector<char> &&bytes, RetainReason reason)
	{
		HeldValue value{ std::make_shared<const std::vector<char>>(std::move(bytes)), reason };
		const bool is_new = values_.insert_or_assign(name, std::move(value)).second;
		version_++;
		if (is_new)
			changed_.push_back(name);
	}
	const HeldValue *find(const ValueName &name) const
	{
		const auto found = values_.find(name);
		return found == values_.end() ? nullptr : &found->second;
	}
	const std::vector<char> *find_bytes(const ValueName &name) const
	{
		const HeldValue *value = find(name);
		return value ? value->bytes_ptr.get() : nullptr;
	}
	SharedBytes share_bytes(const ValueName &name) const
	{
		const HeldValue *value = find(name);
		return value ? value->bytes_ptr : nullptr;
	}
	// Drops the values for which should_drop(name, value) is true. It is called in name order.
	template <class ShouldDrop> void drop_if(ShouldDrop &&should_drop)
	{
		std::erase_if(values_, [&](const auto &entry) {
			const auto &[name, value] = entry;
			if (!should_drop(name, value))
				return false;
			version_++;
			changed_.push_back(name);
			return true;
		});
	}
	// Grows with each value that is stored, replaced or dropped.
	uint64_t version() const { return version_; }
	const std::map<ValueName, HeldValue> &all() const { return values_; }
	uint64_t total_bytes() const
	{
		uint64_t total = 0;
		for (const auto &[name, value] : values_)
			total += value.bytes().size();
		return total;
	}

private:
	static_assert(tree_entry_bytes<std::pair<const ValueName, HeldValue>> +
			allocated_bytes(2 * sizeof(void *) + sizeof(std::vector<char>)) + 16 <=
		value_overhead_bytes);

	std::map<ValueName, HeldValue> values_;
	std::vector<ValueName> &changed_;
	uint64_t version_ = 0;
};

}  // namespace protocol
