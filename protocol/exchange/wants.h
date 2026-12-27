// The names by which this node asks for what it lacks, for each of its holdings: the weights its storage pulls, what
// its headers lack, and what a lane's run needs (needs), laid out as wants and cached from one settle to the next. Of
// whom each is asked is whom's; how, a window at a time, the fetch's.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "protocol/base/cached.h"
#include "protocol/base/env.h"
#include "protocol/base/names.h"
#include "protocol/evidence/evidence.h"
#include "protocol/evidence/placement.h"
#include "protocol/exchange/fetch.h"
#include "protocol/serving/headers.h"
#include "protocol/serving/jobs.h"
#include "protocol/serving/needs.h"
#include "protocol/serving/residence.h"
#include "protocol/serving/run.h"

namespace protocol {

// ---- the weights and the tables its storage pulls (Residence)
// A shard's weights, or a stage's tables, are pulled from as many nodes at once as answer and say their storage holds
// them (storing), up to what its downlink takes (Link::givers_at_once), two ranges from each (Residence::of_each). All
// of it is one more copy, except the first copy of its own shard's weights (first: Mates::first_copy): with a shard's
// nodes wiped together and one node left that holds its weights, the first puller has them in the time one copy takes,
// and then two nodes give to the rest. What is only one more copy begins no new range while something more pressing is
// on its way to the node (pressed: a log's values): its giver cannot put the one before the other on this node's
// downlink.
struct Ranges {
	std::vector<Want> wants;
	int places = 0;		// WeightsWanted::places, as these are asked
};
struct WeightsWanted {
	bool first = true, pressed = false;
	// How many places on its downlink its shard's weights take (0: it holds them, or what it pulls is one more
	// copy): that many nodes' uplinks. They come before the log it fills, and what is one more copy after. A place
	// stays theirs while a range is still to come for it, whether it is asked for at the moment or not (none is
	// asked while the storage is behind): otherwise the log, given the place for that moment, would begin a step
	// and drop what arrived of it a moment later, over and over.
	int places = 0;
	int its_shards_places(const Residence &res) const { return res.pulls_its_shard() ? places : 0; }
	// as its ranges are asked now
	void are(bool first_copy, bool is_pressed, int its_places) { first = first_copy, pressed = is_pressed, places = its_places; }
};
inline bool one_more_copy(const Residence &res, bool first) { return res.pulled && !(first && res.pulls_its_shard()); }
// asked: the ranges asked for already (Fetch::asked), which go on whatever presses
Ranges weights_wants(const Env &env, const Residence &res, const std::map<Name, Asked> &asked, bool first, bool pressed, int storing);

// ---- what the headers in its storage lack: the requests themselves and their tokens
// No step waits for these: a token a step waits for is asked for by the lane's run, where it is made.
//
// HeadersWanted caches what endpoint x said of a request (heard), x a node or the request's requester: whoever was last
// heard to say it has what a header lacks is asked for it, while it answers. Updated each time one speaks: that node
// may be gone while another says what it said.
constexpr int header_names_at_once = 32;	// as many names at once as one datagram asks for
struct HeadersWanted {
	struct More {
		int32_t x = -1;		// who says so
		RequestSaid said;
	};
	std::map<int32_t, More> more;	// by requester: who has what its header lacks
	void heard(const Headers &headers, int32_t x, const RequestSaid &s)
	{
		if (headers.lacks(s))
			more[s.request.requester] = More{ x, s };
	}
	void kept_up(const Headers &headers)	// entries for what a header lacks no more are dropped
	{
		std::erase_if(more, [&](const auto &m) { return !headers.lacks(m.second.said); });
	}
};
// The headers' wants: the request itself, then its tokens in order from the first, hinted at the node that says it has
// them (until another says so; not while that node does not answer). What the lane's run asks for is left out
// (run_asked: its Fetch::asked; nullptr: there is no run).
std::vector<Want> headers_wants(const Evidence &ev, const Headers &headers, const HeadersWanted &kept, const std::map<Name, Asked> *run_asked, uint64_t now);

// ---- what a lane's run needs
// The key the run's needs are laid out under: everything that they, and the names they are asked by, depend on.
struct WantsBy {
	NeedsBy needs;
	int32_t said = -1;		// while it has not the request: the node it asks for it (OfRun::request_said)
	uint64_t jobs = 0, placed = 0;	// Jobs::changes, Placement::changes
	// Residence::stored_changes: the stages whose tables its storage holds, whose rows it reads when asked
	// (Jobs::makes)
	uint64_t storage = 0;
	std::vector<Name> fill;	// what its stage's log lacks and it asks for (log_fill)
	bool operator==(const WantsBy &) const = default;
};
// Filling the log (spec: FillLog): a node of its stage says its log is put further (log_heard: through which step, by
// the node of the stage that says the most; NONE: none says) than this node's log holds what a step takes. Its log
// takes that from the stage's nodes (Lane::fill), as many cells at once as its downlink takes uplinks
// (Link::givers_at_once) less the places its shard's weights take there (WeightsWanted::places): both arrive by the one
// downlink, and the log can wait, because a step is filled and replayed sooner than it was made.
inline std::vector<Name> log_fill(const Env &env, const Lane &lane, int32_t log_heard, int weights_places)
{
	return lane.fill(log_heard, env.terms.link.givers_at_once() - weights_places);
}
// what the run's needs are laid out by, as things are (request_said: OfRun::request_said; fill: log_fill)
WantsBy wants_by(const Lane &lane, const Jobs &jobs, const Placement &placement, const Residence &res, int32_t request_said, const std::vector<Name> &fill);
// The run's needs in the order they are asked for: what it lacks to go on (needs), then what its log is filled with
// (fill), which holds nothing up
std::vector<Need> needs_of(const Lane &lane, const std::vector<Name> &fill);
// What the run wants as things are, nothing kept: each name once, where it is first said (request_said:
// OfRun::request_said)
std::vector<Want> wants(const Lane &lane, const Jobs &jobs, int32_t request_said, const std::vector<Need> &needs);
// routes: the names a need is asked by (not an all-reduce's: want_at). reads_value: whether that depends on n being
// held, or arriving.
std::vector<Want> routes(const Lane &lane, const Jobs &jobs, int32_t request_said, const Need &g);
bool reads_value(const Env &env, const Need &g, const Name &n);
// what is wanted at a place of an all-reduce (Reduce::size): a part, the sum, one of the sum's other slices
std::optional<Want> want_at(const Reduce &r, size_t place, HoldsUp up);

}	// namespace protocol
