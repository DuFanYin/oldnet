// What is kept of the others' word of the request a lane's run computes, from one settling to the next: how far each
// node's log of it is, who has the request itself, and how far each stage has made it. Brought up to the nodes of
// which what is heard is other; made with the run and let go of with it.
#pragma once
#include <algorithm>
#include <cstdint>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/exchange/candidates.h"
#include "protocol/exchange/far.h"

namespace protocol {

struct OfRun {
	explicit OfRun(const Layout &l) : far(l.G, l.N), made{ std::vector<int32_t>((size_t)l.G, EMPTY) } {}
	Far far;	// how far each node's log of the request is, as each is heard to say now (log_says)
	// The node heard last to say it has the request: the request itself is asked of it, by its word as it came,
	// with no walk through the nodes heard for those that say so (-1: none)
	int32_t request_said = -1;
	// the farthest log among its own stage's (NONE: none says, or it is on no shard): its own log is filled up to
	// it
	int32_t log_heard = NONE;
	// Used only where asks are kept: the farthest step known to be made on each stage, by what a node of it, or of
	// a later stage, has said its KV cache includes, over all that nodes said while the run lasts (each stage made
	// every step through it). What was made stays made, however long ago it was said and whatever became of that
	// node since.
	struct Made {
		std::vector<int32_t> said;	// by stage
		void says(const Layout &l, int32_t shard, int32_t step)	// a node on this shard has made this step
		{
			for (int g = shard < 0 ? -1 : l.stage(shard); g >= 0 && said[(size_t)g] < step; g--)
				said[(size_t)g] = step;
		}
		// ... or the step of the last token made, which every stage made (token; EMPTY: none but the prompt's,
		// had from the start, which say nothing)
		int32_t to(int stage, int32_t token) const { return stage < 0 ? EMPTY : std::max(said[(size_t)stage], token); }
	} made;

	// Updates for the nodes `heard`, whose evidence changed (the first time: for every node heard), and for the
	// node itself, on this shard, whose KV cache includes step `cache`.
	void hear(const Env &env, const Verifier &verify, const Evidence &ev, const RequestId &request, int32_t shard, int32_t cache, uint64_t now,
		  const std::vector<int32_t> &heard);

private:
	bool begun_ = false;
};

}	// namespace protocol
