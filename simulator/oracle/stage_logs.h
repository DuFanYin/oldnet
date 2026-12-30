// Which nodes' logs, written or being written, have what the steps of a request on a stage take, and which nodes still
// lack how much of it.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "common/indexed_vector.h"
#include "protocol/base/names.h"
#include "simulator/oracle/recovery_facts.h"

namespace simulator {

protocol::RequestId latest_id_of(const SimulationEnvironment &env, uint32_t request);

// Of a stage, the steps of a request from the first that a node lacks to the last.
class StageLogs {
public:
	StageLogs(const RecoveryFacts &facts, const protocol::RequestId &request, int stage, int32_t first_step,
		int32_t last_step);

	struct Held {               // of one step
		bool input = true;  // the output of the stage before
		bool sums = true;
		bool output = true;  // the stage's own, which a snapshot after the step needs
		bool all() const { return input && sums; }
	};
	Held held_by(int node, int32_t step) const
	{
		const auto it = held_by_node_.find(node);
		return it != held_by_node_.end() ? it->second[step - first_step_] : Held{ false, false, false };
	}
	std::vector<int> holders() const;  // the nodes with a log of the stage or of one beside it

private:
	int32_t first_step_;
	std::map<int, common::IndexedVector<Held>> held_by_node_;  // by step after first_step_
};

// What a node backfills its log with.
struct LackedLog {
	int steps = 0;
	double bytes = 0;               // as they are sent
	double bytes_per_s = 0;         // no faster than so many steps come at once (RecoveryRates' fill_round_s)
	std::vector<int> holders = {};  // that have the last of it; if there are none, nothing comes
	// No node on its shard is as far as the last step made, so the request waits for these.
	bool is_holding_up = false;
};
// By node: those on a shard that lack some step that was made. The steps that a node with a KV cache replays next are
// not counted: they are its inputs. A node with a snapshot to install lacks its stage's outputs up to there too, as no
// step will give them.
std::map<int, LackedLog> find_lacked_logs(const RecoveryFacts &facts);

}  // namespace simulator
