// What a run found and how it is printed: its result line, the counts behind it, and the parts of its recoveries
// (--pace).
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "simulator/oracle/oracle.h"
#include "simulator/run/options.h"

namespace simulator {

// A setting given by hand (--set) that does not suit the run's conditions (planning/numbers.h). The run goes on with
// it. When a setting that was not given by hand does not suit them, nothing runs.
struct UnsuitableSetting {
	std::string setting;
	std::string reason;
};
void print_unsuitable_setting(const UnsuitableSetting &unsuitable);

struct RunResult {
	std::vector<UnsuitableSetting> unsuitable_settings;

	// ---- whether it passed
	bool is_ok = false;
	bool is_done = false;
	std::vector<std::string> problems;
	size_t wrong_count = 0;  // failed checks of steps, and wrong tokens (Oracle::Verdict)

	// ---- the tokens, and when they came
	std::map<uint32_t, std::vector<int32_t>> tokens;  // by request: those its requester has
	// The largest over the requests, in seconds: from its start to its first token, to its last, and between two
	// tokens.
	double max_first_token_s = 0;
	double max_last_token_s = 0;
	double max_pause_s = 0;
	double end_s = 0;                         // when the run ended
	double last_request_completed_at_s = 0;   // when the last token of the last request was produced
	double first_request_completed_at_s = 0;  // when the first request's last token was produced (0: it was not)

	// ---- what the nodes did
	uint64_t move_count = 0;
	// Times that nodes went from a request to an earlier one. The nodes that follow the first do not count again.
	uint64_t put_off_count = 0;
	uint64_t replayed_step_count = 0;         // steps replayed from a node's own log (Oracle)
	uint64_t kv_cache_rollback_count = 0;     // KV caches that went back (Oracle)
	uint64_t remote_row_count = 0;            // steps with table rows from another node
	uint64_t self_emptied_storage_count = 0;  // wiped because their own process asked for it
	uint64_t storage_blocked_count = 0;       // steps that had to wait for their node's storage
	int max_unwritten_steps = 0;              // the most steps a node held that its storage had not written

	// ---- what the simulation counted
	uint64_t delivered_count = 0;  // datagrams
	double delivered_bytes = 0;
	uint64_t hash = 0;  // of the run's events (RunRecord::hash)

	// ---- what is left at its end
	bool is_feasible = false;  // the nodes left can compute a request (SimulatedCluster::is_feasible)
	int extra_node_count = 0;  // how many nodes are left beyond one for each shard
};

// Added up over all nodes and all their power epochs.
struct NodeTotals {
	uint64_t written_incarnation_count = 0;
	uint64_t storage_wait_ns = 0;
	uint64_t remote_row_count = 0;
	uint64_t dropped_step_answer_count = 0;
};
NodeTotals node_totals(const SimulatedCluster &cluster);

// A run's verdict (ok) and then its counts, by name, in the order they are printed.
using ResultLine = std::vector<std::pair<std::string, std::string>>;
// All but the verdict, which comes only once every check is done.
ResultLine result_of(const SimulatedCluster &cluster, const RunResult &result, int requests, uint64_t seed);
// Prints where the run waits if it did not finish, its problems, and its result line (simulation-result: name=value
// ...).
void report(const Oracle &oracle, const RunResult &result, const ResultLine &line);

// For the runs of a batch, which print nothing themselves: prints each unsuitable setting once, after the first run
// that has it.
class UnsuitableSettingPrinter {
public:
	void print_new(const RunResult &result);

private:
	std::set<std::string> printed_settings_;
};

// --pace: appends the parts of the run's recoveries to the file, and what switching providers cost in duplicate pieces.
void append_pace_lines(
	const RecoveryPace &pace, const SimulatedCluster &cluster, const SimulateOptions &options, uint64_t seed);

}  // namespace simulator
