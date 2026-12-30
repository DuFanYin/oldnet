// The parts of a recovery that are timed, and what was measured of them. From when to when each part goes, and what its
// due time follows from, is said where it is timed: replaced and loaded in recovery_pace.h, pulled and refilled in
// copy_pace.h, caught_up, resumed, prompt and steady in step_pace.h, the cores in core_pace.h.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/base/names.h"

namespace simulator {

enum class RecoveryPart {
	replaced,
	pulled,
	loaded,
	caught_up,
	resumed,
	prompt,
	steady,
	refilled,
	core_steady,
	core_recovery
};
const char *name_of(RecoveryPart part);
// How many times its due time a part may take.
double max_ratio_of(RecoveryPart part);

struct MeasuredPart {
	RecoveryPart part;
	int node = protocol::no_node;  // that came, pulled, loaded, caught up last, or made the step
	int shard = protocol::no_shard;
	uint32_t request = 0;   // 0: none
	double ended_at_s = 0;  // now, if it is still under way
	double took_s = 0;      // for a core: how long it was busy with what counts (core_pace.h)
	double expected_s = 0;  // how long it was due to take; for a core: the time that was looked at

	double ratio_to_expected() const { return took_s / expected_s; }
	bool has_expected_time() const { return expected_s > 0; }  // otherwise there is nothing to compare it with
	bool is_slow() const { return has_expected_time() && ratio_to_expected() > max_ratio_of(part); }
};
std::string describe(const MeasuredPart &measured);

// The parts of a run that are over, in the order in which they ended.
class MeasuredParts {
public:
	void add(const MeasuredPart &measured)
	{
		if (measured.has_expected_time())
			all_.push_back(measured);
	}
	const std::vector<MeasuredPart> &all() const { return all_; }

private:
	std::vector<MeasuredPart> all_;
};

}  // namespace simulator
