// Where a node serves: the shard it is on, whether the compute side has that shard's weights loaded, and which weights
// and tables its storage holds, with what the node pulls into its storage, range by range. It knows nothing of
// requests: what goes when weights are loaded (every KV cache) is dropped by its holder before load is called.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/base/env.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"

namespace protocol {

class Residence {
public:
	explicit Residence(const Env &env) : env(env) {}

	int32_t shard() const { return shard_; }	// the shard it is on (-1: none)
	void moves_to(int32_t q) { shard_ = q; }	// the only place it is assigned
	int32_t loaded() const { return loaded_; }	// the shard the compute side has loaded (-1: none)
	int32_t loading() const { return loading_; }	// the shard the compute side is loading (-1: none)
	uint32_t epoch() const { return epoch_; }	// the load epoch: the compute side's answers carry the one they were asked in
	const std::set<int32_t> &stored() const { return stored_; }	// the shards whose weights its storage holds
	const std::set<int32_t> &tables() const { return tables_; }	// the stages whose tables its storage holds
	// the storage held these shards' weights and these stages' tables when the process started
	void found(const std::set<int> &shards, const std::set<int> &of_stages)
	{
		stored_ = std::set<int32_t>(shards.begin(), shards.end());
		tables_ = std::set<int32_t>(of_stages.begin(), of_stages.end());
	}
	// version of `stored` and `tables`: one more at each change (a key of what is cached from them)
	uint64_t stored_changes() const { return stored_changes_; }
	// Whether its storage holds the whole that `range` is a range of: the shard's weights, or the stage's tables.
	bool holds(const Name &range) const { return (range.kind == Kind::weights ? stored_ : tables_).count(range.at) > 0; }
	// its storage report: how its storage differs from the layout
	OffLayout said() const { return env.layout.off_layout(env.id, stored_, tables_); }
	// The storage report its own steps go by: the same, except that the tables its shard's stage reads count as
	// they were when its weights were loaded (tables_loaded_).
	OffLayout as_loaded() const
	{
		std::set<int32_t> with = tables_;
		if (tables_loaded_)
			with.insert(env.layout.stage(shard_));
		else
			with.erase(env.layout.stage(shard_));
		return env.layout.off_layout(env.id, stored_, with);
	}
	struct Pulled {			// a shard's weights, or a stage's tables, being pulled into its storage
		Name unit;		// the whole whose ranges these are (whole_of)
		int32_t ranges = 0;
		std::vector<bool> written;	// by range, a bit each
		int32_t done = 0;		// how many ranges are written
		std::set<int32_t> writing;	// handed to the storage: at most those of lacked
		int32_t to_come() const { return ranges - done - (int32_t)writing.size(); }
		bool has(int32_t r) const { return r >= 0 && r < ranges && written[(size_t)r]; }
	};
	const std::optional<Pulled> &pulled() const { return pulled_; }
	// what it pulls is its shard's weights
	bool pulls_its_shard() const { return pulled_ && shard_ >= 0 && pulled_->unit == weights_name(shard_, 0); }

	// the compute side has its shard's weights
	bool ready() const { return loaded_ == shard_ && shard_ >= 0; }
	// Whether its shard's weights should be loaded now: its storage holds them, the compute side has another
	// shard's or none, and no load is under way.
	bool to_load() const { return loading_ < 0 && shard_ >= 0 && loaded_ != shard_ && stored_.count(shard_) > 0; }
	// Starts loading them, in a new load epoch.
	void load(ComputeSide &cmp);
	// Starts pulling what its storage should hold and does not, in ranges (Graph::ranges), one whole at a time. Its
	// shard's weights come first, whatever else was being pulled (that one begins again later). Then what the
	// layout assigns its storage, which it pulls back after a wipe whatever shard it is on: the other shards in
	// their order, then the tables, its own shard's stage's first. Weights go before tables because a shard's
	// weights are in fewer storages than a stage's tables, and far smaller. All but its shard's weights are only
	// more copies: its steps take their rows from others meanwhile. Returns whether a pull began now.
	bool pull();
	// The compute side's answer to a load. false: it is of an earlier load epoch, and nothing changes. On success
	// the shard is `loaded`; on failure its storage does not hold the shard after all (it is pulled again).
	bool answered(uint32_t of_epoch, bool ok);
	// Of what it pulls, how many ranges may have arrived and not be written yet before it asks for no new one: the
	// one being written and one more, so that the next has arrived by the time one is written and the storage
	// writes without a gap. More would not pull faster (where the storage writes slower than the downlink delivers,
	// the pull waits for the storage), only hold more; so it is the same for every device, and each node's own.
	static constexpr int32_t unwritten_most = 2;
	// The ranges asked of one node at once: the one it is giving and the next, so that its uplink goes on from one
	// to the other. With one, the giver would wait from a range's last piece until the asker had written what came,
	// asked for another, and that one was read.
	static constexpr int32_t of_each = 2;
	// The ranges of what it pulls to ask for now: those it lacks, `at_once` at a time, less one for each range
	// arrived beyond unwritten_most. So beyond that bound a range that arrives makes no room for a new one, and one
	// written makes room again; no range on its way is abandoned. On their way plus waiting to be written: at most
	// at_once + unwritten_most - 1.
	std::vector<Name> lacked(int at_once) const;
	// a range of what it pulls arrived: it is handed to the storage to write
	void put(const Name &range, std::vector<char> &&bytes, NodeStorage &store);
	// the storage wrote it: once every range is written, the storage holds the whole
	void written(const Name &range, NodeStorage &store);

	// Memory budget (Node::held_most). Of what it pulls, the ranges on their way and those arrived and not yet
	// written (lacked): of_each from each of as many givers as its downlink takes at once (Link::givers_at_once),
	// and unwritten_most - 1 more. Each costs a range's bytes and value_held, whether its pieces are still being
	// assembled (Fetch) or it waits for the storage (NodeStorage::range_write). And which ranges are written: one
	// bit per range of the largest whole it may pull.
	static uint64_t held_most(const Terms &t);

private:
	const Env &env;
	int32_t shard_ = -1, loaded_ = -1, loading_ = -1;
	uint32_t epoch_ = 0;
	std::set<int32_t> stored_, tables_;
	uint64_t stored_changes_ = 0;
	// The weights were loaded while the storage held the tables their stage reads, so the compute side reads a
	// step's rows itself. It is of the load epoch, as the loaded weights are: tables that came into the storage
	// since then are there for whoever asks for their rows, the node's own steps among them, and its next load has
	// them.
	bool tables_loaded_ = false;
	std::optional<Pulled> pulled_;
};

}	// namespace protocol
