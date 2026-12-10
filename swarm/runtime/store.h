// A node's storage, which outlives its process (a Duo's flash): <dir>/n<id>/ of the plan's run.
//   inc             the incarnation: 1 the first time the node starts, + 1 each start after
//   stores          the seats whose shares the storage holds (at first the layout's); the bytes
//                   themselves are all read from the plan's one model file
//   saves/<conv>_<seat>_<step>   the saves (M45); written whole or not at all (a file renamed into
//                   place). Their write time is not emulated.
#pragma once
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "swarm/core/core.h"

struct DiskStore : Store {
	DiskStore(const std::string &dir, int id, const std::set<int> &first_stores);
	uint32_t inc = 0;
	std::set<int> stores;
	std::vector<SaveHeld> held;	// the saves found at the start

	void set_stores(const std::set<int> &s);
	bool save_put(uint32_t conv, int seat, int32_t step, const std::vector<char> &data) override;
	bool save_get(uint32_t conv, int seat, int32_t step, std::vector<char> &data) override;
	void save_drop(uint32_t conv, int seat, int32_t step) override;

private:
	std::string dir;
	std::string save_path(uint32_t conv, int seat, int32_t step) const;
};
