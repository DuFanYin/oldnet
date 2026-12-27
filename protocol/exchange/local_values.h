// Where a value is on this node when another node asks for it, and how it is brought into memory for them. There are
// three local stores: the lane's run (its memory, its request's headers, and the table rows that the storage reads by
// its tokens), the stored weights and tables, and the stored logs and headers. The state kept here is what was read
// from storage for other nodes (ReadsForPeers).
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/exchange/reads_for_peers.h"
#include "protocol/io/storage.h"
#include "protocol/membership/peer_records.h"
#include "protocol/membership/placement.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/log.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/run_values.h"

namespace protocol {

// Where a node may have a value that another node asks for.
enum class LocalStore : uint8_t {
	weights,  // the ranges of weights and tables in its storage
	logs,     // the requests' logs and headers in its storage
	run,      // the values of the lane's run: held in memory, made on demand, or table rows read by its tokens
};
constexpr std::array all_local_stores{ LocalStore::weights, LocalStore::logs, LocalStore::run };
constexpr size_t local_store_count = all_local_stores.size();

// Whether a store takes an arriving piece of this value, if it asked for it. weights: a value of no request. logs: a
// request or a token that the stored headers do not have. run: a value of the lane's request that neither the run nor
// the stored headers have.
bool accepts_name(LocalStore store, const ValueName &name, const Lane &lane, const RequestHeaders &headers);

class LocalValues {
public:
	// changes: the node's change list, where each value read from storage for others is recorded as it arrives.
	LocalValues(const Env &env, const Lane &lane, RequestHeaders &headers, Logs &logs,
		const HostedShard &hosted_shard, const Placement &placement, NodeStorage &storage, ChangeList &changes);
	// The lane's run was replaced (nullptr: it ended).
	void on_run_changed(OnDemandValues *on_demand_values) { on_demand_values_ = on_demand_values; }

	// The store to ask for a name (nullopt: the value is not here and will not be). Weights and tables have a store
	// of their own. For a value of a request, in this order: the run, if it can give the value now or have it read;
	// the logs, if the value is in storage or already read from it; the run, if the lane computes this request.
	std::optional<LocalStore> find_store(const ValueName &name) const;
	// The value's bytes, shared with its pieces on the uplink (nullptr: they are not in memory). Of what was read
	// from storage, only what was read for this priority. A slice is cut from the whole value.
	RunValues::Bytes find_bytes(LocalStore store, const ValueName &name, Priority priority) const;
	// The value can be read from storage when asked for: it was given to the storage, written or not. For a slice:
	// the whole value can. For table rows: the storage holds the tables, and the tokens they are read by are here.
	bool is_in_storage(LocalStore store, const ValueName &name) const;
	// Whether the run produces the value once it is asked for, so that this node can answer that it holds it. This
	// is so for the head's partial sum of this node's shard, with the weights loaded, for the request the lane
	// computes (find_store has checked the request). If one of the three failed, the node would promise a value it
	// cannot give.
	bool can_produce_on_demand(LocalStore store, const ValueName &name) const;
	// Whether the store will have a value it lacks now: it is in storage, or, for the run, it is made on demand, or
	// the run will come to it as it computes or gets a token (Graph::will_produce).
	bool will_hold(LocalStore store, const NodeRecord &node_record, const ValueName &name) const;
	// Everything will_hold depends on, for all names of one store.
	struct WillHoldKey {
		int32_t shard = no_shard;
		bool is_loaded = false;
		bool has_request = false;
		LaneRecord lane_record = {};
		uint64_t storage_version = 0;
		uint64_t placement_version = 0;
		bool operator==(const WillHoldKey &) const = default;
	};
	WillHoldKey make_will_hold_key(LocalStore store, const NodeRecord &node_record) const;

	// Node `asker` asks for a value that is not in memory. A stored value is queued to be read. A value the run
	// produces on demand becomes a job, and so do table rows that lack a token.
	void request_value(LocalStore store, const ValueName &name, int32_t asker, Priority priority, uint64_t now);
	// Pieces of the value were given to node `asker`. What was read from storage is held a while longer, and a
	// value produced on demand counts as asked for again.
	void record_provided(LocalStore store, const ValueName &name, int32_t asker, Priority priority, uint64_t now);
	// Queues the table rows asked for whose last token has come, drops what was read and is no longer needed, then
	// starts the queued reads: of the logs' values and the table rows first, then of the weights.
	void start_reads(uint64_t now);
	// The storage finished a read. ok is false: it could not read the value.
	void finish_weights_read(const ValueName &range, bool ok, std::vector<char> &&data, uint64_t now);
	void finish_log_read(const ValueName &name, bool ok, std::vector<char> &&data, uint64_t now);
	void finish_rows_read(const ValueName &rows, std::vector<char> &&data, uint64_t now);

	const ReadsForPeers &weight_reads() const { return weight_reads_; }
	const ReadsForPeers &log_reads() const { return log_reads_; }
	// What is held in memory for others.
	uint64_t memory_bytes() const { return weight_reads_.memory_bytes() + log_reads_.memory_bytes(); }
	// Memory budget (max_memory_bytes) of what is read for others. A slice cut from such a value is not counted
	// here: only its pieces on the uplink hold it (Uplink::max_queue_bytes_per_asker).
	static uint64_t max_read_bytes(const GroupConfig &group_config)
	{
		constexpr uint64_t tables = 2;  // weights, logs
		constexpr uint64_t priorities_used =
			2;  // weights: background and extra_copy; logs and table rows: step and background
		return tables * priorities_used * ReadsForPeers::values_per_priority *
			(group_config.range_bytes + value_overhead_bytes);
	}

private:
	const Env &env_;
	const Lane &lane_;
	RequestHeaders &request_headers_;  // used to read stored requests and tokens
	Logs &logs_;
	const HostedShard &hosted_shard_;
	const Placement &placement_;
	NodeStorage &storage_;
	OnDemandValues *on_demand_values_ = nullptr;  // produced on demand by the run (nullptr: no run)
	ReadsForPeers weight_reads_;                  // ranges of weights and tables
	ReadsForPeers log_reads_;                     // values of logs and headers, each whole, and table rows

	RunValues::Bytes find_run_bytes(const ValueName &name) const;
	RunValues::Bytes find_log_bytes(const ValueName &name, Priority priority) const;
	bool start_weights_read(const ValueName &range);  // false: it is not in storage any more
};

}  // namespace protocol
