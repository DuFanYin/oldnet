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
		std::set<int32_t> written, writing;
	};
	std::optional<Pulled> pulled;

	// the compute side has its shard's weights
	bool ready() const { return loaded == shard && shard >= 0; }
	// its shard's weights are to be loaded: its storage holds them, the compute side has others or none, and loads none
	bool to_load() const { return loading < 0 && shard >= 0 && loaded != shard && stored.count(shard) > 0; }
	// ... and are loaded, in a new load epoch
	void load(ComputeSide &cmp);
	// What its storage is to hold and does not is pulled into it, in the ranges the model's shape has of it
	// (Graph::ranges): its shard's weights first, whatever else was being pulled; then, one stage at a time, the tables
	// the layout has it hold. Whether that began now
	bool pull();
	// the compute side's answer to a load; false: of an earlier load epoch, and nothing is other. Loaded, the shard
	// is `loaded`; failed, its storage does not hold the shard after all (it is pulled again)
	bool answered(uint32_t of_epoch, bool ok);
	// the ranges it pulls and lacks, `at_once` at a time
	std::vector<Name> lacked(int at_once) const;
	// a range of what it pulls came: written into its storage
	void put(const Name &range, std::vector<char> &&bytes, NodeStorage &store);
	// ... is written: once all are, the storage holds the whole
	void written(const Name &range, NodeStorage &store);

private:
	const Layout &layout;
	const Terms &terms;	// the group's: a range's bytes, and how many bytes a shard's weights and a stage's tables are
	const int32_t id;
};

}	// namespace protocol
