// Times what the work of the protocol and the kernel would take of a nominal core, while a request should make
// progress. The limits are for how much work the protocol makes, so the time that a slower device's core takes over it
// is counted as the nominal core's. It is the share of the time that was looked at, on the node where it is largest:
// - core_steady: while the request goes on with nothing lost.
// - core_recovery: while something is lost, or the node's own storage lacks something.
#pragma once
#include <cstdint>
#include <map>

#include "simulator/oracle/recovery_facts.h"
#include "simulator/oracle/recovery_part.h"

namespace simulator {

class CorePace {
public:
	CorePace(const RecoveryFacts &facts, MeasuredParts &measured)
		: facts_(facts),
		  measured_(measured)
	{
	}

	// The second since the last call, for each node that ran all through it. The facts are still those of its
	// start. is_recovering: something was lost.
	void count_second(bool is_recovering);
	void on_run_end();

private:
	struct CoreShare {
		double seconds = 0;
		double busy_s = 0;  // with the work of the protocol and the kernel, as a nominal core's time

		double busy_share() const { return busy_s / seconds; }
	};
	struct CoreUse {
		uint64_t power_epoch = 0;  // as of the last second
		uint64_t last_charged_ns = 0;
		CoreShare steady;
		CoreShare recovering;
	};
	void add_busiest_core(RecoveryPart part, CoreShare CoreUse::*share);
	double core_slowdown(int node) const;  // how many times longer its core takes than the nominal device's

	const RecoveryFacts &facts_;
	MeasuredParts &measured_;
	std::map<int, CoreUse> core_uses_;  // by node
};

}  // namespace simulator
