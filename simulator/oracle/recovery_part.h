// The parts of a recovery that are timed, and what was measured of them. From when to when each part goes, and what its
// due time follows from, is said where it is timed: replaced in recovery_pace.h, pulled, loaded and refilled in
// copy_pace.h, caught_up, resumed, prompt and steady in step_pace.h, the cores in core_pace.h.
#pragma once
#include <cstdint>
#include <map>
#include <string>
#include <utility>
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
	double took_s = 0;      // for a core: how long it was at work (core_pace.h)
	double expected_s = 0;  // how long it was due to take, on average
	double besides_s = 0;   // how much longer it may take, however little was due

	double ratio_to_expected() const { return took_s / expected_s; }
	bool has_expected_time() const { return expected_s > 0; }  // otherwise there is nothing to compare it with
	bool is_slow() const { return has_expected_time() && took_s > max_ratio_of(part) * expected_s + besides_s; }
};
std::string describe(const MeasuredPart &measured);

// The parts of a run that are over, in the order in which they ended; and why others were not judged, how often.
class MeasuredParts {
public:
	void add(const MeasuredPart &measured)
	{
		if (measured.has_expected_time())
			all_.push_back(measured);
		else
			leave_unjudged(measured.part, "no time was due");
	}
	void leave_unjudged(RecoveryPart part, const std::string &reason) { unjudged_[{ part, reason }]++; }
	// One that something cut short: it counts if it had been too slow by then, and is left unjudged if not.
	void cut_short(const MeasuredPart &so_far, const std::string &reason)
	{
		if (so_far.is_slow())
			all_.push_back(so_far);
		else
			leave_unjudged(so_far.part, reason);
	}

	const std::vector<MeasuredPart> &all() const { return all_; }
	const std::map<std::pair<RecoveryPart, std::string>, int> &unjudged() const { return unjudged_; }

private:
	std::vector<MeasuredPart> all_;
	std::map<std::pair<RecoveryPart, std::string>, int> unjudged_;  // by part and reason
};

}  // namespace simulator
