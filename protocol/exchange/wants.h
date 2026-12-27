// The names by which this node asks for what it lacks, for each of its holdings: the weights its storage pulls, what
// its headers lack, and what a lane's run needs (needs), laid out as wants and cached from one settle to the next. Of
// whom each is asked is whom's; how, a window at a time, the fetch's.
#pragma once
#include <algorithm>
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
// them (Holders::storing), up to what its downlink takes (Link::givers_at_once), two ranges from each (Residence::of_each). All
// of it is one more copy, except the first copy of its own shard's weights (first: Mates::first_copy): with a shard's
// nodes wiped together and one node left that holds its weights, the first puller has them in the time one copy takes,
// and then two nodes give to the rest. What is only one more copy begins no new range while something more pressing is
// on its way to the node (pressed: a log's values): its giver cannot put the one before the other on this node's
// downlink.
struct Ranges {
	std::vector<Want> wants;
	// How many places on its downlink its shard's weights take (0: it holds them, or what it pulls is one more
	// copy): that many nodes' uplinks. They come before the log it fills, and what is one more copy after. A place
	// stays theirs while a range is still to come for it, whether it is asked for at the moment or not (none is
	// asked while the storage is behind): otherwise the log, given the place for that moment, would begin a step
	// and drop what arrived of it a moment later, over and over.
	int places = 0;
};
inline bool one_more_copy(const Residence &res, bool first) { return res.pulled() && !(first && res.pulls_its_shard()); }
// of how many nodes at once it pulls what `storing` of them say they store
inline int pulls_of(const Env &env, int storing) { return std::clamp(storing, 1, env.givers_at_once()); }
// in: what it asks for of them already goes on, whatever presses. givers: pulls_of
Ranges weights_wants(const Residence &res, const Fetch &in, int givers, bool first, bool pressed);

// ---- what the headers in its storage lack: the requests themselves and their tokens
// No step waits for these: a token a step waits for is asked for by the lane's run, where it is made.
constexpr int header_names_at_once = 32;	// as many names at once as one datagram asks for
struct HasMore {	// what an endpoint, a node or the request's requester, says it has of a request
	int32_t x = -1;		// who says so
	RequestSaid said;
};
// The headers' wants: the request itself, then its tokens in order from the first, hinted at the endpoint that says it has
// them (until another says so; not while that one does not answer). has: who does, by requester (HeadersWanted). What the
// lane's run asks for (run; nullptr: there is none) is left out.
std::vector<Want> headers_wants(const Evidence &ev, const Headers &headers, const std::map<int32_t, HasMore> &has, const Fetch *run, uint64_t now);

// ---- memory budget (Node::held_most): the most names asked for at once, of each holding
// The weights: weights_wants. The headers: headers_wants, with the request of each requester heard.
inline uint64_t weights_names_most(const Terms &t) { return (uint64_t)t.link.givers_at_once() * Residence::of_each; }
inline uint64_t headers_names_most(const Terms &t) { return header_names_at_once + (uint64_t)t.requesters_heard; }
// The lane's run (needs, wants), on the stage that asks the most; tokens: the most of a step.
//   An all-reduce: the other shards' parts (the handoff's: every shard's), its sum, the sum's other slices: 2 P at most.
//   The step it computes: the handoff before, and the head's, with the parts its shard gathers.
//   Its stage's own, of one step: the next step's are asked for once it has the sums of those of the step it computes.
//   Of each next step, the handoff before, its input and its rows.
//   What its jobs are made of: what the last stage hands on of a step, for each node that asks it for the head's part
//   (one of each shard, for its next steps: Give::made_most), and the tokens of a step's rows, for each that asks it
//   for rows; no more of either than a request has tokens.
//   The request itself; and what its log is filled with, as many values as its downlink takes uplinks.
uint64_t run_names_most(const Layout &layout, const Terms &t, int tokens);

// ---- what a lane's run needs
// What the names a run's needs are asked by are found from
struct RunNow {
	const Lane &lane;
	const Jobs &jobs;	// what the run makes for askers
	int32_t request_said;	// Holders::request_said
};
// The key the run's needs are laid out under: everything that they, and the names they are asked by, depend on.
struct WantsBy {
	NeedsBy needs;
	int32_t said = -1;		// while it has not the request: the node it asks for it (Holders::request_said)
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
// (Link::givers_at_once) less the places its shard's weights take there (Ranges::places): both arrive by the one
// downlink, and the log can wait, because a step is filled and replayed sooner than it was made.
inline std::vector<Name> log_fill(const Env &env, const Lane &lane, int32_t log_heard, int weights_places)
{
	return lane.fill(log_heard, env.givers_at_once() - weights_places);
}
// what the run's needs are laid out by, as things are (fill: log_fill)
WantsBy wants_by(const RunNow &run, const Placement &placement, const Residence &res, const std::vector<Name> &fill);
// The run's needs in the order they are asked for: what it lacks to go on (needs), then what its log is filled with
// (fill), which holds nothing up
std::vector<Need> needs_of(const Lane &lane, const std::vector<Name> &fill);
// What the run wants as things are, nothing kept: each name once, where it is first said
std::vector<Want> wants(const RunNow &run, const std::vector<Need> &needs);
// routes: the names a need is asked by (not an all-reduce's: want_at). reads_value: whether that depends on n being
// held, or arriving.
std::vector<Want> routes(const RunNow &run, const Need &g);
bool reads_value(const Env &env, const Need &g, const Name &n);
// what is wanted at a place of an all-reduce (Reduce::size): a part, the sum, one of the sum's other slices
std::optional<Want> want_at(const Reduce &r, size_t place, HoldsUp up);

// Cached: the names each need of the run is asked by, kept from one settle to the next. The names themselves are in the
// run's Fetch, one group per need. Which needs there are depends on the lane's own state and the node's (the key:
// WantsBy): when it changes they are laid out again. What a need is asked by depends also on which values are held and
// which are arriving: an all-reduce is repaired value by value (Reduce); any other need, one name or a few, is found anew
// when one of the values it reads changes.
class Wanted {
public:
	struct Routed {
		Need need;
		std::optional<Reduce> reduce;	// round: the all-reduce
	};
	const std::vector<Routed> &needs() const { return needs_; }
	// Sets in f what the run wants, only where it changed: then it is what wants() gives. anew: the needs, when which
	// there are may have changed (nullptr: they are as they were laid out); they are taken. since: what changed since the
	// last call.
	void kept_up(const RunNow &run, std::vector<Need> *anew, const Changes &since, Fetch &f);

private:
	std::vector<Routed> needs_;
	// The needs are laid out as `anew` says; an all-reduce there was stays as it is cached. Returns, by need, whether its
	// all-reduce was computed now.
	std::vector<char> laid_out(const Lane &lane, std::vector<Need> &anew);
};

}	// namespace protocol
