// The values a request's run holds whole in memory: made here, received from another node, or read from the storage.
// The request itself and its tokens are not here but in RequestHeaders. This class does not know who wants a value or
// who asked for one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// What a held value costs in memory besides its bytes: its map entry, its name, its vector's header and malloc's.
constexpr uint64_t value_overhead_bytes = 192;

// Bytes per token of each kind of value that a stage makes or takes. The memory budget of a run's values is computed
// from them (max_run_values). PLE: the per-layer embedding. One layer of the model has it, with an all-reduce of its
// own.
struct BytesPerToken {
	uint64_t sums = 0;             // the sums of one layer's all-reduces, without the PLE layer's own
	int allreduces = 0;            // how many all-reduces those are
	uint64_t ple_sum = 0;          // the sum of the PLE layer's own all-reduce
	uint64_t max_partial_sum = 0;  // the largest partial sum
	uint64_t stage_output = 0;
	uint64_t handoff = 0;     // one partial sum of the handoff, as large as the handoff's sum
	uint64_t table_rows = 0;  // the table rows the stage reads (0: it reads none)
	// the table rows a node reads from its storage for another node that asks: the largest over the stages
	uint64_t rows_for_peers = 0;
};

// A name determines its bytes, so a held value never changes. share_bytes copies nothing: pieces that wait in the
// uplink point into the same bytes. The bytes live until the last piece has left, even if the value is dropped before
// that.
class RunValues {
public:
	// Why a value is held, which decides how long it is held. The caller of store says why, because the kind of
	// value does not tell: table rows may be an input of the node's own step, or read for another node.
	enum class RetainReason : uint8_t {
		step,       // made or taken for a step: held until the step is done (Lane::can_leave_memory)
		on_demand,  // made or read for other nodes: held while they ask for it (OnDemandValues)
	};
	using Bytes = std::shared_ptr<const std::vector<char>>;
	struct HeldValue {
		Bytes bytes_ptr;
		RetainReason reason = RetainReason::step;
		const std::vector<char> &bytes() const { return *bytes_ptr; }
	};

	// changed: gets each name that comes to be held or is dropped, in the order this happens. Replacing a held
	// value is not a change. Whatever is cached from the set of held values is repaired for these names alone.
	explicit RunValues(std::vector<ValueName> &changed)
		: changed_(changed)
	{
	}

	// Holds a value. It replaces a held value of the same name.
	void store(const ValueName &name, std::vector<char> &&bytes, RetainReason reason)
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
	// The bytes, shared (nullptr: not held).
	Bytes share_bytes(const ValueName &name) const
	{
		const HeldValue *value = find(name);
		return value ? value->bytes_ptr : nullptr;
	}
	// Drops each value for which should_drop(name, value) is true. Calls it in name order.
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
	// Grows by one each time a value is stored, replaced or dropped. While it is the same, so are the held values
	// and why each is held.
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
	std::map<ValueName, HeldValue> values_;
	std::vector<ValueName> &changed_;
	uint64_t version_ = 0;
};

}  // namespace protocol
