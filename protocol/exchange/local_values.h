// Where a value is on this node when another node asks for it, and how it is brought into memory for them. The only
// state kept here is what was read from storage for other nodes (ReadsForPeers).
#pragma once
#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/base/change_list.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/exchange/reads_for_peers.h"
#include "protocol/io/storage.h"
#include "protocol/membership/peer_records.h"
#include "protocol/serving/hosted_shard.h"
#include "protocol/serving/lane.h"
#include "protocol/serving/log.h"
#include "protocol/serving/on_demand_values.h"
#include "protocol/serving/request_headers.h"
#include "protocol/serving/run_values.h"
#include "protocol/serving/stored_objects.h"

namespace protocol {

// The parts of a node that hold values. Each provides its values to other nodes, and has a FetchTable of its own for
// what it lacks (Fetcher).
enum class LocalPlace : uint8_t {
	// the ranges in its storage; its table has all that the node pulls into its storage with no step waiting
	stored_objects,
	logs,  // the requests' logs and headers in its storage
	run,   // the values of the lane's run: held in memory, produced on demand, or table rows read by its tokens
};
constexpr std::array all_local_places{ LocalPlace::stored_objects, LocalPlace::logs, LocalPlace::run };
template <class T> using ByLocalPlace = common::EnumArray<LocalPlace, T, all_local_places.size()>;

// Whether the local place takes a piece of this value or an answer about it, if it asked for it. stored_objects: a
// range (is_range), or a value of a stage's log, which it pulls with a snapshot. logs: a request or a token that the
// stored headers lack. run: a value of the lane's request that neither the run nor the stored headers have.
bool can_use(LocalPlace local_place, const ValueName &name, const Lane &lane, const RequestHeaders &headers);

class LocalValues {
public:
	// node_record: what the node says of itself, which will_hold goes by. The node keeps it and sets it at each
	// reconcile, so it is as of the last one. max_step_value_bytes: the longest value that it reads for a step
	// (protocol::max_step_value_bytes). changes: the node's change list, which gets the name of each value read
	// from storage for others.
	LocalValues(const Env &env, const NodeRecord &node_record, const Lane &lane, RequestHeaders &headers,
		Logs &logs, const HostedShard &hosted_shard, const StoredObjects &stored_objects, NodeStorage &storage,
		uint64_t max_step_value_bytes, ChangeList &changes);
	// The lane's run was replaced (nullptr: it ended).
	void on_run_changed(OnDemandValues *on_demand_values) { on_demand_values_ = on_demand_values; }

	// The local place to ask for a name (nullopt: none has the value or will have it). Weights, tables and
	// snapshots have a store of their own. For a value of a request, in this order: the run, if it has the value or
	// can have it read; the logs, if the value is in storage or already read from it; the run, if the lane computes
	// this request.
	std::optional<LocalPlace> find_local_place(const ValueName &name) const;
	// The value's bytes, shared with its pieces on the uplink (nullptr: they are not in memory). Of what was read
	// from storage, only what was read for this priority.
	SharedBytes find_bytes(LocalPlace local_place, const ValueName &name, Priority priority) const;
	// Whether the value can be read from storage when asked for. stored_objects: the storage holds the whole
	// object. logs: the value, or for a slice the whole value, was given to the storage, written or not. run: the
	// value is table rows, the storage holds the tables, and the tokens of the rows are here.
	bool is_in_storage(LocalPlace local_place, const ValueName &name) const;
	// Whether the run produces the value once it is asked for, so that this node can answer that it holds it. This
	// is so for the head's partial sum of this node's shard and of the lane's request, with the weights loaded.
	bool can_produce_on_demand(LocalPlace local_place, const ValueName &name) const;
	// Whether an ask for the value at this priority would get it: its bytes are in memory, it is in storage, or the
	// run produces it once it is asked for. Not so while a local place is only to come to hold it.
	bool can_give(const ValueName &name, Priority priority) const;
	// Whether the local place has or will have a value that is not in memory: it is in storage, or, for the run, it
	// is produced on demand, or the run will come to it as it computes or gets a token (Graph::will_produce).
	bool will_hold(LocalPlace local_place, const ValueName &name) const;
	// While this is the same, no name of the local place for which will_hold() was true has become false.
	struct WillHoldKey {
		int32_t shard = no_shard;
		bool is_loaded = false;
		bool has_request = false;
		LaneRecord lane_record = {};
		uint64_t storage_version = 0;
		bool operator==(const WillHoldKey &) const = default;
	};
	WillHoldKey make_will_hold_key(LocalPlace local_place) const;

	// Whether the read of a stored value asked for at this priority has to wait: until what was read for others has
	// left, or until the storage has loaded this node's own shard, which goes before it.
	bool is_read_held_up(LocalPlace local_place, const ValueName &name, Priority priority) const;

	// Node `asker` asks for a value that is not in memory. A stored value is queued to be read. A value the run
	// produces on demand becomes a job, and so do table rows that lack a token (OnDemandValues::record_ask).
	void record_ask(LocalPlace local_place, const ValueName &name, int32_t asker, Priority priority, Time now);
	// Pieces of the value were provided to node `asker`. What was read from storage is held a while longer, and a
	// value produced on demand counts as asked for again.
	void record_provided(LocalPlace local_place, const ValueName &name, int32_t asker, Priority priority, Time now);
	// Queues the table rows asked for whose last token has come, drops what was read and is not needed any more,
	// then starts the queued reads: of the logs' values and the table rows first, then of the ranges.
	void start_reads(Time now);
	// The storage finished a read. ok is false: it could not read the value.
	void finish_range_read(const ValueName &range, bool ok, std::vector<char> &&data, Time now);
	void finish_log_read(const ValueName &name, bool ok, std::vector<char> &&data, Time now);
	void finish_rows_read(const ValueName &rows, std::vector<char> &&data, Time now);

	// What is held in memory for others.
	uint64_t memory_bytes() const { return range_reads_.memory_bytes() + log_reads_.memory_bytes(); }
	// Memory budget (max_memory_bytes) of what is read for others. A slice cut from such a value is not counted
	// here: it lives only while its pieces are on the uplink, and is counted there
	// (Uplink::max_queue_bytes_per_asker).
	static uint64_t max_read_bytes(const GroupConfig &group_config, uint64_t max_step_value_bytes);

private:
	SharedBytes find_run_bytes(const ValueName &name) const;
	SharedBytes find_log_bytes(const ValueName &name, Priority priority) const;
	bool start_range_read(const ValueName &range, Priority priority);  // false: it is not in storage

	const Env &env_;
	const NodeRecord &node_record_;  // this node's own
	const Lane &lane_;
	RequestHeaders &request_headers_;  // used to read stored requests and tokens
	Logs &logs_;
	const HostedShard &hosted_shard_;
	const StoredObjects &stored_objects_;
	NodeStorage &storage_;
	OnDemandValues *on_demand_values_ = nullptr;  // nullptr: no run
	ReadsForPeers range_reads_;                   // ranges of weights, tables and snapshots
	ReadsForPeers log_reads_;                     // values of logs and headers, each whole, and table rows
};

}  // namespace protocol
