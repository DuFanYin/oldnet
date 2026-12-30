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
	core_steady_share,
	core_recovery
};
const char *name_of(RecoveryPart part);
// Whether the part is due at a bound, which no run may exceed: replaced and the core's share are. The others are due
// what the links, storages and cores give on average, and no formula says how far beyond that one run may go. One run
// is not judged by them; a batch of runs is compared with them (experiments/record/parts.py).
bool is_due_at_bound(RecoveryPart part);

struct MeasuredPart {
	RecoveryPart part;
	int node = protocol::no_node;  // that came, pulled, loaded, caught up last, or made the step
	int shard = protocol::no_shard;
	uint32_t request = 0;       // 0: none
	double ended_at_s = 0;      // now, if it is still under way
	double took_s = 0;          // for a core: how long it was at work (core_pace.h)
	double expected_s = 0;      // how long it was due to take: at the most (is_due_at_bound), or on average
	double besides_s = 0;       // how much longer it may take, however little was due
	bool is_under_way = false;  // it had not ended when it was measured

	double ratio_to_expected() const { return took_s / expected_s; }
	bool has_expected_time() const { return expected_s > 0; }  // otherwise there is nothing to compare it with
	bool is_over_bound() const
	{
		return is_due_at_bound(part) && has_expected_time() && took_s > expected_s + besides_s;
	}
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
	// One that something cut short. It counts if it was over its bound by then. Of a part that is due an average
	// only one that came to its end says how long it took, so it is left unjudged.
	void cut_short(const MeasuredPart &so_far, const std::string &reason)
	{
		if (so_far.is_over_bound())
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
