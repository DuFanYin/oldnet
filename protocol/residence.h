// Where a node serves: the shard it is on, whether the compute side has that shard's weights, and the weights pulled
// into its storage, range by range, when its storage does not hold them. It knows nothing of the requests: what goes
// when weights are loaded (every KV cache) is let go of by who holds them, before load is called.
#pragma once
#include <cstdint>
#include <optional>
#include <set>
#include <vector>

#include "protocol/io.h"
#include "protocol/layout.h"
#include "protocol/names.h"
#include "protocol/settings.h"

namespace protocol {

class Residence {
public:
	Residence(const Layout &layout, const Terms &terms) : layout(layout), terms(terms) {}

	int32_t shard = -1;		// the shard it is on
	int32_t loaded = -1;		// the shard the compute side has loaded (-1: none)
	int32_t loading = -1;		// ... is loading
	uint32_t epoch = 0;		// the load epoch: the compute side's answers carry the one they were asked in
	std::set<int32_t> stored;	// the shards its storage holds
	struct Pulled {			// a shard's weights pulled into its storage
		int32_t q = -1;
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
	// its storage does not hold them: they are pulled into it first, in the ranges the model's shape has of them
	// (Terms::ranges). Whether that began now
	bool pull();
	// the compute side's answer to a load; false: of an earlier load epoch, and nothing is other. Loaded, the shard
	// is `loaded`; failed, its storage does not hold the shard after all (it is pulled again)
	bool answered(uint32_t of_epoch, bool ok);
	// the ranges it pulls and lacks, two at a time
	std::vector<Name> lacked() const;
	// a range of the shard it pulls came: written into its storage
	void put(const Name &range, std::vector<char> &&bytes, NodeStorage &store);
	// ... is written: once all are, the storage holds the shard
	void written(int q, int r, NodeStorage &store);

private:
	const Layout &layout;
	const Terms &terms;	// the group's: a range's bytes, and how many bytes the weights of a shard are
};

}	// namespace protocol
