// What a request's client knows of the nodes and how it asks them (Polling and the view; docs/protocol.md): what it has
// of each node (NodeView), the dead ends it found in their records (RememberedDeadEnds), and when it polls each node and
// what its polls told (PollSchedule). Like a request's things on a node (node_request.h), each holds its own state,
// which only its methods write, reads what it is given and sends nothing; the client (client.h) calls them, sends and
// logs. Each reads only those before it here.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/common_checkpoint.h"
#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/relay.h"

struct ProtocolTest;	// what the protocol's tests set that no event sets as they need it (tests/protocol/harness.h)

namespace protocol {

// what node record r says of the request (nullptr: nothing)
const RequestStatus *said(const NodeRecord &r, uint32_t req_id);

struct ViewEntry {		// what the client has of a node
	NodeRecord rec;		// its newest record
	uint64_t t = 0;		// when that was taken (0: none yet)
	uint32_t poll = 0;	// the latest poll the node answered
};
class NodeView;

// What a period decides on (Polling): the newest records of the nodes that are there, by node, as the client has them
// (NodeView) when it takes the view (now). Whether a node is gone or quiet is answered as of then.
class View {
public:
	using Entries = std::map<int, const ViewEntry *>;

	View(const NodeView &nodes, uint64_t now) : nodes_(&nodes), now_(now) {}

	Entries::const_iterator begin() const { return entries.begin(); }
	Entries::const_iterator end() const { return entries.end(); }
	bool empty() const { return entries.empty(); }
	// what it has of node n (nullptr: n is not in it); of a node in it
	const ViewEntry *of(int n) const
	{
		auto f = entries.find(n);
		return f != entries.end() ? f->second : nullptr;
	}
	const ViewEntry &at(int n) const { return *entries.at(n); }
	const NodeView &nodes() const { return *nodes_; }
	uint64_t now() const { return now_; }
	// node n is gone, or quiet, as of the view (NodeView::gone, quiet)
	bool gone(int n) const;
	bool quiet(int n) const;

	void add(int n, const ViewEntry &e) { entries[n] = &e; }	// node n in it, with what the client has of it
	void without(int n) { entries.erase(n); }	// node n left out (Assignments::refresh)
	void clear() { entries.clear(); }

private:
	Entries entries;
	const NodeView *nodes_;
	uint64_t now_;
};

// What the client has of each node: its newest record (one told later in the node's life or in a later life replaces it,
// never an older one) and when it last heard of the node: directly, through others (its contact), or from the node's
// neighbours (ask_neighbours). A node is there while heard of within gone_ms.
class NodeView {
public:
	NodeView(const Layout &l, const Settings &s, uint32_t req_id);

	const ViewEntry &of(int n) const { return seen[n]; }
	int32_t shard_of(int n) const { return shard_of_[n]; }	// the shard it was last known on (at first: its home)
	const Contact &contact(int n) const { return contacts[n]; }	// what the client heard from it, and sent it (relay.h)
	uint64_t heard_by_neighbours(int n) const { return heard_by_neighbours_[n]; }	// the latest time a node said it heard from it (0: none)
	uint64_t since() const { return since_; }	// when the client started

	// the client starts at t: a node it never heard of is there for gone_ms from then
	void start(uint64_t t) { since_ = t; }
	// a message from node n: directly, or passed on by from.via; heard_you: it said it heard the client (HEARD)
	void heard_from(int n, uint64_t now, const ReturnPath &from, bool heard_you) { contacts[n].heard_from(now, from.straight(), heard_you, from.via); }
	void sent_to(int n, uint64_t now) { contacts[n].sent_to(now); }	// a message to it, directly
	// a question to n also goes through others now (Contact::relay_due: when it does, that is noted)
	bool relay_due(int n, uint64_t now) { return contacts[n].relay_due(set, now, since_, !gone(n, now)); }
	void answered(int n, uint32_t poll) { seen[n].poll = std::max(seen[n].poll, poll); }	// its record answers that poll
	// node n's record, in an answer to a question sent at `asked` (0: not known): what it says of its neighbours, and
	// the record itself when newer than the one the client has
	void record_in(int n, NodeRecord &&rec, uint64_t asked, uint64_t now);

	// not there: not heard of within gone_ms (Contact::there), by the client or by the node's neighbours
	// (ask_neighbours); one never heard of is there for gone_ms from the client's start
	bool gone(int n, uint64_t now) const;
	// quiet: there, and not heard of for two poll periods, by the client or by the node's neighbours: what its record
	// says is of an age the client cannot bound; neither relied on nor taken as gone
	bool quiet(int n, uint64_t now) const;
	// node x said it heard from node n within gone_ms (ask_neighbours: a question to n goes through those first)
	bool said_heard(int x, int n, uint64_t now) const;
	// the client hears n directly (Contact::hears)
	bool hears(int n, uint64_t now) const { return contacts[n].hears(set, now); }

	// Polling: the view, the newest record of each node that is there
	View view(uint64_t now) const;
	// the greatest attempt of the request the view tells of (0: none)
	uint64_t greatest_attempt(const View &v) const;
	// The holders: by step, the nodes in the view that hold a checkpoint of shard q, written or not
	std::map<int32_t, std::set<int>> holders_of(int q, const View &v) const;
	// The last stage's step in the attempt as this view tells it: by the tokens made in it that the client has (the
	// greatest: tok_top), the steps the last stage's nodes in it have done, and the step every node in it says it knows
	// (RequestStatus::top). The client keeps the greatest of the attempt (Client::last_step)
	int32_t last_step(const View &v, uint64_t attempt, int32_t tok_top) const;

private:
	friend struct ::ProtocolTest;
	void heard_of(int r, const NeighbourReport &h, uint64_t asked, uint64_t now);

	const Layout &lay;
	const Settings &set;
	const uint32_t req_id;
	std::vector<ViewEntry> seen;		// by node
	std::vector<int32_t> shard_of_;
	std::vector<Contact> contacts;
	std::vector<std::map<int, uint64_t>> hearers;	// by node: the nodes that said they heard from it, and when they
							// last did (ask_neighbours)
	std::vector<uint64_t> heard_by_neighbours_;	// by node: the latest of those times (0: none)
	uint64_t since_ = 0;
};

inline bool View::gone(int n) const { return nodes_->gone(n, now_); }
inline bool View::quiet(int n) const { return nodes_->quiet(n, now_); }

// The dead ends it found (The start; Tell the holders): a recomputation's start found at a dead end (starts), and a
// checkpoint a node it told the holders of found at one (found), each with the holders counted then: not counted again
// (the common checkpoint, Tell the holders, Recompute) until a holder not among them says it has it. And what it told
// each node of the holders (listed), the evidence the node's later record is read against.
class RememberedDeadEnds {
public:
	struct Listed {		// the holders of its shard's checkpoints the client told a node last
		uint32_t poll;	// the poll that told it
		uint64_t attempt;
		int shard;
		std::map<int32_t, std::set<int>> holders;	// by step
	};
	struct Found {		// a checkpoint found at a dead end for a node told its holders
		int shard;
		int32_t step;
		int node;
		size_t holders;	// how many it was told
	};

	explicit RememberedDeadEnds(uint32_t req_id) : req_id(req_id) {}

	// by step, by shard at a dead end there, the holders counted as having its checkpoint then
	const std::map<int32_t, std::map<int, std::set<int>>> &starts() const { return starts_; }
	// by shard and step, the holders told then
	const std::map<std::pair<int, int32_t>, std::set<int>> &found() const { return found_; }
	const std::map<int, Listed> &listed() const { return listed_; }	// by node

	// X(q, step) is a dead end it remembers, and none of `holders` is one it was not found at then
	bool remembered_dead(int q, int32_t step, const std::set<int> &holders) const;
	// a recomputation of the attempt (from common, the common checkpoint told since its start) is due for these shards: those
	// whose start is at a dead end, each with how many holders it counted then
	std::vector<std::pair<int, size_t>> dead_start(const std::vector<int> &shards, const View &v, uint64_t attempt, int32_t common);
	// the nodes told the holders whose records in the view now say they found none (in the attempt): the dead ends found
	std::vector<Found> dead_ends_seen(const View &v, uint64_t attempt);
	// poll `poll` of the attempt tells node n of shard q these holders, (step, node)
	void told(int n, uint32_t poll, uint64_t attempt, int q, const std::vector<std::pair<int32_t, int>> &holders);

private:
	const uint32_t req_id;
	std::map<int32_t, std::map<int, std::set<int>>> starts_;
	std::map<std::pair<int, int32_t>, std::set<int>> found_;
	std::map<int, Listed> listed_;
};

// When it polls each node (Polling): every poll period, a node gone every 2, 4, 8 ... periods up to backoff_max, every
// period again once anyone hears it, and in every poll while a pending decision rests on whether it is there (probe);
// when each of the latest polls went; and the lines its polls told (the common checkpoint, the level below).
class PollSchedule {
public:
	static constexpr uint32_t POLLS_KEPT = 64;

	PollSchedule(const Layout &l, const Settings &s);

	uint32_t poll_no() const { return poll_no_; }	// the latest poll's number (0: none yet)
	// when poll p went, while it is among the latest POLLS_KEPT (0: not known)
	uint64_t sent_at(uint32_t p) const { return p <= poll_no_ && poll_no_ - p < POLLS_KEPT ? polled[p % POLLS_KEPT] : 0; }
	// not there on evidence of a known age: gone, and polled (and asked of) in the latest poll, the one the client
	// decides on (Polling), without being heard of since. A node gone that the backoff did not poll in it may be back
	// (a cut or a switch down that ended after its last turn, while the others answered): a decision that would take it
	// as not there waits; a gone node a pending decision rests on is polled in every poll (probe). Gone as of view v
	bool absent(int n, const View &v) const { return v.gone(n) && last_probe[n] == poll_no_; }

	// the client starts: its first period at once
	void start(uint64_t now) { t_poll = now - ms_ns(set.poll_ms); }
	// a poll period is due now (then it begins)
	bool period_due(uint64_t now);
	// a poll goes now
	void next(uint64_t now);
	// the nodes this poll goes to, by node (the backoff); each is noted as polled in it
	std::vector<char> due(const NodeView &nodes, uint64_t now);
	// the pending decisions are looked at again: none rests on any node yet; one rests on node n
	void probes_cleared() { std::fill(probe_now.begin(), probe_now.end(), 0); }
	void probe(int n) { probe_now[n] = 1; }

	// The lines told: the greatest common checkpoint it has ever told, and the greatest level below: older checkpoints may
	// be gone, so it neither starts from (The start) nor tells one older (without keep_level_below: told)
	int32_t told() const { return told_; }
	int32_t told_below() const { return told_below_; }
	int32_t floor_told() const { return set.keep_level_below ? told_below_ : told_; }
	// the common checkpoint and the level below its polls tell from now on
	void telling(const CommonCheckpoint &c);
	// The common checkpoint told from now on in this attempt, the answers making `made`: it only rises, and none older than
	// the greatest level below ever told is told (without keep_level_below: the greatest ever told)
	int32_t common_to_tell(int32_t made, const CommonCheckpoint &c) const { return made > c.common() && made >= floor_told() ? made : c.common(); }
	// Tell the holders: those to tell node `self` of shard q, whose state, if any, is at lo - 1: of the steps from lo to
	// hi (Get's bound: the farther of the last stage's step and the common checkpoint) not dead ends it remembers, the
	// farthest held by another node and the next lower, 8 each, those that answered poll `latest` first
	std::vector<std::pair<int32_t, int>> holders_for(int q, int32_t lo, int32_t hi, int self, const View &v, uint32_t latest,
							 const RememberedDeadEnds &dead_ends) const;

private:
	const Layout &lay;
	const Settings &set;
	uint32_t poll_no_ = 0;
	std::array<uint64_t, POLLS_KEPT> polled{};	// when each of the latest POLLS_KEPT polls went, by number mod POLLS_KEPT
	uint64_t t_poll = 0;				// when the latest poll period began
	std::vector<uint32_t> poll_gap, poll_due;	// by node: the periods between its polls while it is gone, the
							// poll it is next polled in (backoff_max)
	std::vector<uint32_t> last_probe;		// by node: the latest poll it was polled (and asked of) in
	std::vector<char> probe_now;			// by node: a pending decision rests on whether it is there
	int32_t told_ = -1;
	int32_t told_below_ = -1;
};

}	// namespace protocol
