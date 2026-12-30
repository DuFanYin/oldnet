// Times what the work of the protocol and the kernel would take of a nominal core, while a request should make
// progress. The limits are for how much work the protocol makes, so the time that a slower device's core takes over it
// is counted as the nominal core's. It is the share of the time that was looked at, on the node where it is largest:
// - core_steady: while the request goes on with nothing lost. A step of a prompt has several tokens, and the pieces of
//   its values grow with them. What the further tokens' pieces are due to take (RecoveryRates' pieces_core, a chunk's
//   less a token's) does not count: the limit is for the work of a token's step, and for all that a prompt takes beyond
//   that. Every node takes a step's pieces once, however far behind it is, and not again when it replays the step. It
//   is given them by the nodes of the other shards, and where a shard has fewer nodes each of them gives more.
// - core_recovery: while something is lost, or the node's own storage lacks something.
#pragma once
#include <cstdint>
#include <map>
#include <utility>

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

	void on_kv_cache_step_changed(int node);
	// The second since the last call, for each node that ran all through it. The facts are still those of its
	// start. is_recovering: something was lost.
	void count_second(bool is_recovering);
	void on_run_end();

private:
	struct CoreShare {
		double seconds = 0;
		double busy_s = 0;  // with the work that counts, as a nominal core's time

		double busy_share() const { return busy_s / seconds; }
	};
	struct CoreUse {
		uint64_t power_epoch = 0;  // as of the last second
		uint64_t last_charged_ns = 0;
		uint64_t power_epoch_of_steps = 0;                                  // as of the last step made
		uint32_t incarnation = 0;                                           // the same
		std::map<std::pair<uint32_t, int>, int32_t> last_steps_taken = {};  // by request and stage
		double further_pieces_s = 0;                                        // due since the last second
		CoreShare steady;
		CoreShare recovering;
	};
	void forget_steps_if_wiped(int node);
	// The further tokens' pieces of a step that the node has made.
	void add_further_pieces(int node, int shard, uint32_t request, int32_t step);
	void add_busiest_core(RecoveryPart part, CoreShare CoreUse::*share);
	double core_slowdown(int node) const;  // how many times longer its core takes than the nominal device's

	const RecoveryFacts &facts_;
	MeasuredParts &measured_;
	std::map<int, CoreUse> core_uses_;  // by node
};

}  // namespace simulator
