// Where a node serves: the shard it is on, whether the compute side has that shard's weights, and what its storage
// holds of what a storage holds from the start, a shard's weights and a stage's tables, with what of it the node pulls
// into it, range by range, when it is not there. It knows nothing of the requests: what goes when weights are loaded
// (every KV cache) is let go of by who holds them, before load is called.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/io/compute.h"
#include "protocol/io/storage.h"
#include "protocol/base/layout.h"
#include "protocol/base/names.h"
#include "protocol/base/settings.h"

namespace protocol {

class Residence {
public:
	Residence(const Layout &layout, const Terms &terms, int32_t id) : layout(layout), terms(terms), id(id) {}

	int32_t shard = -1;		// the shard it is on
	int32_t loaded = -1;		// the shard the compute side has loaded (-1: none)
	int32_t loading = -1;		// ... is loading
	uint32_t epoch = 0;		// the load epoch: the compute side's answers carry the one they were asked in
	std::set<int32_t> stored;	// the shards whose weights its storage holds
	std::set<int32_t> tables;	// the stages whose tables its storage holds
	uint64_t stored_changes = 0;	// counts the changes of those two (what is made of them is made again when it is other)
	// The weights were loaded with the tables their stage reads in the storage: the compute side reads a step's rows
	// itself. Of the load epoch, as the weights loaded are: tables that came into the storage since are there for who
	// asks their rows, the node itself among them (Node::compute_step), and its next load has them
	bool tables_loaded = false;
	// its storage holds what a range is of: the shard's weights, the stage's tables
	bool holds(const Name &range) const { return (range.kind == Kind::weights ? stored : tables).count(range.at) > 0; }
	// what it says of its storage, where that is not as the layout has it
	OffLayout said() const { return layout.off_layout(id, stored, tables); }
	// ... and what its own steps go by: the same, but the tables its shard's stage reads as they were when its weights
	// were loaded
	OffLayout as_loaded() const
	{
		std::set<int32_t> with = tables;
		if (tables_loaded)
			with.insert(layout.stage(shard));
		else
			with.erase(layout.stage(shard));
		return layout.off_layout(id, stored, with);
	}
	struct Pulled {			// a shard's weights, or a stage's tables, pulled into its storage
		Name unit;		// whose ranges (whole_of)
		int32_t ranges = 0;
		std::vector<bool> written;	// by range, a bit each
		int32_t done = 0;		// ... how many are
		std::set<int32_t> writing;	// handed to the storage: at most those of lacked
		int places = 0;			// how many nodes' links up it takes on the link down, but as one more copy (WeightsExchange::say_wants)
		int32_t to_come() const { return ranges - done - (int32_t)writing.size(); }
		bool has(int32_t r) const { return r >= 0 && r < ranges && written[(size_t)r]; }
	};
	std::optional<Pulled> pulled;
	// The places on its link down that its shard's weights take (none: it holds them, or what it pulls is one more copy).
	// They come before the log it fills, and what is one more copy after (Lane::fill, WeightsExchange::wants). A place is
	// theirs while a range is to come for it, asked for at the moment or not (none is while the storage is behind): the log,
	// given one for that moment, would begin a step and drop what came of it a moment later, over and over
	bool pulls_its_shard() const { return pulled && shard >= 0 && pulled->unit == weights_name(shard, 0); }
	int its_shards_places() const { return pulls_its_shard() ? pulled->places : 0; }

	// the compute side has its shard's weights
	bool ready() const { return loaded == shard && shard >= 0; }
	// its shard's weights are to be loaded: its storage holds them, the compute side has others or none, and loads none
	bool to_load() const { return loading < 0 && shard >= 0 && loaded != shard && stored.count(shard) > 0; }
	// ... and are loaded, in a new load epoch
	void load(ComputeSide &cmp);
	// What its storage is to hold and does not is pulled into it, in the ranges the model's shape has of it
	// (Graph::ranges), one whole at a time: its shard's weights first, whatever else was being pulled (which begins
	// again later); then what the layout has its storage hold, which it pulls back once that is gone (a wipe), whether
	// it is on a shard or holds the coordinator's role: the rest of the shards in their order, then the tables, its
	// shard's stage's first: a shard's weights are in fewer storages than a stage's tables, and far smaller. All these
	// are only more copies: its steps have their rows of others meanwhile. Whether that began now
	bool pull();
	// the compute side's answer to a load; false: of an earlier load epoch, and nothing is other. Loaded, the shard
	// is `loaded`; failed, its storage does not hold the shard after all (it is pulled again)
	bool answered(uint32_t of_epoch, bool ok);
	// Of what it pulls, the ranges come and not yet written past which it asks for no new one: the one being written
	// and one more, so that one has come by the time one is written and the storage's writes go on without a gap.
	// More would not pull faster (where the storage writes slower than the link down brings, it is what the pull
	// waits for), only hold more; so it is the same for any device, and each node's own
	static constexpr int32_t unwritten_most = 2;
	// The ranges asked of one node at once: the one it gives and the next, so that its link up goes on from the one to the
	// other. With one, it waits from a range's last piece until the asker has written what came, asked for another and that
	// one is read
	static constexpr int32_t of_each = 2;
	// The ranges it pulls and lacks, `at_once` at a time: but one fewer for each come past unwritten_most. So past it a
	// range that comes leaves no room for a new one, and one written makes room again; none on its way is let go of.
	// On their way and waiting to be written, at_once + unwritten_most - 1 at most
	std::vector<Name> lacked(int at_once) const;
	// a range of what it pulls came: written into its storage
	void put(const Name &range, std::vector<char> &&bytes, NodeStorage &store);
	// ... is written: once all are, the storage holds the whole
	void written(const Name &range, NodeStorage &store);

	// ---- what it holds at most, as a node's budget counts it (Node::held_most)
	// Of what it pulls, the ranges on their way and those come and not yet written (lacked): of_each of as many nodes at
	// once as its link down takes (Link::givers_at_once), and unwritten_most - 1 more; each a range's bytes and what a
	// value held costs, whether its pieces gather them as they come (WeightsExchange::in) or they wait for the storage
	// (NodeStorage::range_write); and which are written, a bit a range of the largest whole it may pull
	static uint64_t held_most(const Terms &t);

private:
	const Layout &layout;
	const Terms &terms;	// the group's: a range's bytes, and how many bytes a shard's weights and a stage's tables are
	const int32_t id;
};

}	// namespace protocol
