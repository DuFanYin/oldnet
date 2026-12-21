// What a request's coordinator knows of the nodes and how it asks them (Polling and the view; docs/protocol.md): what it has
// of each node (NodeView), and when it polls each node and whom its polls tell of (PollSchedule). Like a request's
// things on a node (request_delivery.h), each holds its own state, which only its methods write, reads what it is given and
// sends nothing; the coordinator (coordinator.h) calls them, sends and logs. Each reads only those before it here.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <set>
#include <utility>
#include <vector>

#include "protocol/layout.h"
#include "protocol/msg.h"
#include "protocol/relay.h"

namespace protocol {

// what node record r says of the request (nullptr: nothing)
const RequestStatus *status_in(const NodeRecord &r, uint32_t request_id);

struct ViewEntry {		// what the coordinator has of a node
	NodeRecord record;		// its newest record
	uint64_t t = 0;		// when that was taken (0: none yet)
	uint32_t poll = 0;	// the latest poll the node answered
};
class NodeView;

// What a period decides on (Polling): the newest records of the nodes that are alive, by node, as the coordinator has them
// (NodeView) when it takes the view (now). Whether a node has failed or is suspect is answered as of then.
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
	// node n has failed, is suspect, or owes an answer, as of the view (NodeView::failed, suspect, awaited)
	bool failed(int n) const;
	bool suspect(int n) const;
	bool awaited(int n) const;

	void add(int n, const ViewEntry &e) { entries[n] = &e; }	// node n in it, with what the coordinator has of it
	void without(int n) { entries.erase(n); }	// node n left out (Assignments::refresh)
	void clear() { entries.clear(); }

private:
	Entries entries;
	const NodeView *nodes_;
	uint64_t now_;
};

// What the coordinator has of each node: its newest record (one told later in the node's life or in a later life replaces it,
// never an older one), the shard it was last known on, what it heard from it and sent it, and whether it is alive: an
// explicit state the events change, as asking shows. Heard of (directly, through others, or by a neighbour that heard from
// it after the coordinator asked: ask_neighbours), alive; asked a question (a poll, an assignment, a pull of tokens: asked)
// and not heard of since for failure_timeout_ms, failed (judge, as each event begins). A node not asked is not failed: the
// coordinator asks each shard's representative, not every node (Coordinator::poll). Not heard of for two poll periods, a
// node alive is suspect: what its record says is of an age the coordinator cannot bound, and a decision that rests on it
// asks it first. A node never heard of is alive until asked; the coordinator's first poll asks every node.
class NodeView {
public:
	NodeView(const Layout &l, const Settings &s, uint32_t request_id);

	const ViewEntry &of(int n) const { return seen[n]; }
	int32_t shard_of(int n) const { return shard_of_[n]; }	// the shard it was last known on (at first: its home)
	const std::vector<int> &on(int32_t q) const { return on_[q]; }	// the nodes last known on shard q, by number
	// the nodes last known on the shards next to node n's (Layout::neighbour_shards): those that can hear it (relays_to)
	std::vector<int> near(int n) const;
	const Contact &contact(int n) const { return contacts[n]; }	// what the coordinator heard from it, and sent it (relay.h)
	uint64_t heard_by_neighbours(int n) const { return heard_by_neighbours_[n]; }	// the latest time a node said it heard from it (0: none)
	uint64_t since() const { return since_; }	// when the coordinator started
	uint32_t answered_latest() const { return latest_answer; }	// the latest poll any node answered (0: none)

	// the coordinator starts at t
	void start(uint64_t t) { since_ = t; }
	// a message from node n: directly, or passed on by from.via; heard_you: it said it heard the coordinator (heard_flag)
	void heard_from(int n, uint64_t now, const ReturnPath &from, bool heard_you)
	{
		contacts[n].heard_from(set, now, from.straight(), heard_you, from.via);
		heard(n);
	}
	// a message to it, directly, which n says back it heard (Contact::asked): what a coordinator sends a node is a question
	// (a poll, an assignment, a pull) or the answer to one
	void sent_to(int n, uint64_t now)
	{
		contacts[n].sent_to(now);
		contacts[n].asked(now);
	}
	// a question to n (a poll, an assignment, a pull): of one alive not asked since it was last heard of, the time to hear
	// of it begins
	void asked(int n, uint64_t now);
	// a question to n also goes through others now (Contact::relay_due: when it does, that is noted)
	bool relay_due(int n, uint64_t now) { return contacts[n].relay_due(set, now); }
	void answered(int n, uint32_t poll)	// its record answers that poll
	{
		seen[n].poll = std::max(seen[n].poll, poll);
		latest_answer = std::max(latest_answer, poll);
	}
	// node n's record, in an answer to a question sent at `asked` (0: not known): what it says of its neighbours, and
	// the record itself when newer than the one the coordinator has
	void record_in(int n, NodeRecord &&rec, uint64_t asked, uint64_t now);
	// an event begins at `now`: the nodes asked failure_timeout_ms before it and not heard of since have failed
	void judge(uint64_t now);
	// whether nodes are alive, as it changed since this was asked last (the node, failed): for the trace
	std::vector<std::pair<int, bool>> take_flips() { return std::exchange(flips, {}); }

	// failed: asked, and not heard of within failure_timeout_ms since (judge)
	bool failed(int n, uint64_t) const { return failed_[n]; }
	// suspect: alive, and not heard of for two poll periods, by the coordinator or by the node's neighbours: what its record
	// says is of an age the coordinator cannot bound; neither relied on nor taken as failed
	bool suspect(int n, uint64_t now) const;
	// awaited: asked, and not heard of since: the question is open. Whom to ask reads it (a representative that owes an
	// answer: Coordinator::representatives); a decision that rests on how old a record is reads suspect instead
	bool awaited(int n) const { return asked_at[n] != 0; }
	// node x was the last to say it heard from node n, within failure_timeout_ms (ask_neighbours: a question to n goes
	// through it first)
	bool said_heard(int x, int n, uint64_t now) const;
	// the coordinator hears n directly (Contact::hears)
	bool hears(int n, uint64_t now) const { return contacts[n].hears(set, now); }

	// Polling: the view, the newest record of each node that is alive (what it tells of the request: decisions.h)
	View view(uint64_t now) const;

private:
	void heard_of(int r, const NeighbourReport &h, uint64_t asked, uint64_t now);
	void heard(int n);	// heard of: alive, no question pending
	void heard_at(int n, uint64_t t);	// heard of as alive at t, before now: what it was asked since, from t

	const Layout &layout;
	const Settings &set;
	const uint32_t request_id;
	std::vector<ViewEntry> seen;		// by node
	std::vector<int32_t> shard_of_;
	std::vector<std::vector<int>> on_;	// by shard: the nodes last known on it, by number
	void known_on(int n, int32_t q);	// node n last known on shard q (shard_of_, on_)
	std::vector<Contact> contacts;
	std::vector<uint64_t> asked_at;	// by node: its first question since it was last heard of (0: none)
	std::set<std::pair<uint64_t, int>> due;	// (asked_at, node) of each with one
	std::vector<char> failed_;	// by node
	std::vector<std::pair<int, bool>> flips;	// since take_flips
	std::vector<uint64_t> heard_by_neighbours_;	// by node: the latest time a node said it heard from it (0: none)
	std::vector<int> reporter_;	// ... that node (-1: none)
	uint32_t latest_answer = 0;
	uint64_t since_ = 0;
};

inline bool View::failed(int n) const { return nodes_->failed(n, now_); }
inline bool View::suspect(int n) const { return nodes_->suspect(n, now_); }
inline bool View::awaited(int n) const { return nodes_->awaited(n); }

// When it polls each node (Polling): of those the coordinator wants polled, every poll period, a failed node every 2, 4, 8
// ... periods up to backoff_max, every period again once anyone hears it, and in every poll while a pending decision rests
// on whether it is alive (probe);
// when each of the latest polls went; and whom its polls tell a node of (Locations).
class PollSchedule {
public:
	static constexpr uint32_t polls_kept = 64;

	PollSchedule(const Layout &l, const Settings &s, uint32_t request_id);

	uint32_t poll_number() const { return poll_number_; }	// the latest poll's number (0: none yet)
	// when poll p went, while it is among the latest polls_kept (0: not known)
	uint64_t sent_at(uint32_t p) const { return p <= poll_number_ && poll_number_ - p < polls_kept ? polled[p % polls_kept] : 0; }
	// absent, failed on evidence of a known age: failed, and polled (and asked of) in the latest poll, the one the coordinator
	// decides on (Polling), without being heard of since. A failed node that the backoff did not poll in it may be back
	// (a cut or a switch down that ended after its last turn, while the others answered): a decision that would take it
	// as failed waits; a failed node a pending decision rests on is polled in every poll (probe). Failed as of view v
	bool absent(int n, const View &v) const { return v.failed(n) && last_probe[n] == poll_number_; }

	// the coordinator starts: its first period at once
	void start(uint64_t now) { t_poll = now - ms_ns(set.poll_ms); }
	// a poll period is due now (then it begins)
	bool period_due(uint64_t now);
	// a poll goes now
	void next(uint64_t now);
	// of the nodes wanted (by node), those this poll goes to (the backoff for those failed), and those a pending decision
	// rests on; each is noted as polled in it
	std::vector<char> due(const NodeView &nodes, const std::vector<char> &wanted, uint64_t now);
	// the pending decisions are looked at again: none rests on any node yet; one rests on node n
	void probes_cleared() { std::fill(probe_now.begin(), probe_now.end(), 0); }
	void probe(int n) { probe_now[n] = 1; }

	// Locations: those to tell a node of shard q with no KV cache of the attempt (each of them but itself, locations_most
	// at most: Coordinator::poll): the nodes in view v whose records say they hold q's checkpoint at `step` (the attempt's
	// start), written or not, other than `self`, those that answered poll `latest` first
	std::vector<int> checkpoint_locations(int q, int32_t step, int self, const View &v, uint32_t latest) const;

private:
	const Layout &layout;
	const Settings &set;
	const uint32_t request_id;
	uint32_t poll_number_ = 0;
	std::array<uint64_t, polls_kept> polled{};	// when each of the latest polls_kept polls went, by number mod polls_kept
	uint64_t t_poll = 0;				// when the latest poll period began
	std::vector<uint32_t> poll_gap, poll_due;	// by node: the periods between its polls while it has failed, the
							// poll it is next polled in (backoff_max)
	std::vector<uint32_t> last_probe;		// by node: the latest poll it was polled (and asked of) in
	std::vector<char> probe_now;			// by node: a pending decision rests on whether it is alive
};

}	// namespace protocol
