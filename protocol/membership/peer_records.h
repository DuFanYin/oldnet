// What this endpoint has heard from each other endpoint: its stamps and its echo, what it said of itself and of its
// lane, and the asks it has not answered. From that: which endpoints are fresh, unresponsive or timed out (spec:
// PeerRecords).
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <utility>
#include <vector>

#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

struct PeerRecord {
	uint64_t unanswered_since = 0;    // the earliest ask it has not answered, by stamp (0: none)
	uint64_t last_ask_stamp = 0;      // the latest ask to it, by stamp (0: never asked)
	uint32_t unanswered_repeats = 0;  // repeats of an unanswered ask: each doubles the retry interval
	// the first requester in its latest Datagram::request_reports (no_node: none yet)
	int32_t last_reported_requester = no_node;
	// the latest stamp of this endpoint that it echoed, on this endpoint's clock (0: none)
	uint64_t echo = 0;
	Stamp record_stamp;  // its own stamp on the datagram with that echo
	Stamp latest_stamp;  // the latest stamp heard from it, which is echoed back to it
	NodeRecord node_record;
	NamedLaneRecord lane;  // a node's lane; a requester's own request
	// when to check it next for a change by time alone (PeerRecords::take_time_changes; 0: not scheduled)
	uint64_t next_check_at = 0;
};

// What a datagram changed in what is known of its sender (PeerRecords::record_datagram), compared with what was
// believed (is_fresh) before it. A datagram that makes a node fresh again is a change, even if it says the same as
// before. It may report more than changed, never less.
struct RecordChange {
	bool is_newer = false;  // it replaced the record, and came with an echo
	// what it says of itself differs from what was believed: its shard, whether it is loaded, what its storage
	// holds
	bool node_changed = false;
	bool lane_changed = false;            // what it says of its lane differs: the request or the record
	bool responsiveness_changed = false;  // whether it is responsive changed
	bool has_restarted = false;           // it is in a later incarnation: the asks it kept are lost
	explicit operator bool() const { return is_newer; }
};

// What an endpoint says is believed only with an echo of this endpoint's stamp: it is then at most as old as the echo.
// - Fresh: the echo is within the failure timeout. What the endpoint said is believed.
// - Timed out: an ask to it went unanswered for the failure timeout. An endpoint has answered an ask once it echoes the
//   ask's stamp or a later one.
// - Unresponsive: an ask to it went unanswered for Timing::unresponsive_after. For now no value is asked of it.
//
// An unanswered ask is repeated with backoff, so the loss of a datagram or two makes no endpoint time out. An endpoint
// that is neither fresh nor timed out tells nothing either way: a value it may hold is not counted on, and not counted
// lost.
//
// What an endpoint says before it echoes anything is kept as a hint of whom to ask, until a datagram with an echo
// comes. It is never evidence.
class PeerRecords {
public:
	// nominal: the link the settings assume. nodes: their number; an endpoint numbered from there on is a
	// requester.
	PeerRecords(const Timing &timing, const Link &nominal, int32_t nodes);
	const Timing timing;
	const int32_t nodes;
	std::map<int32_t, PeerRecord> records_by_node;

	// ---- this endpoint's own incarnation and stamps
	Incarnation incarnation;  // a requester's stays 0
	uint64_t started_at = 0;  // when its process started, by its clock
	void start_process(uint64_t now, const Incarnation &own_incarnation);
	// The stamp for a datagram sent now: the clock's time, or one more than the last stamp if that is later. No two
	// are the same.
	Stamp take_stamp(uint64_t now);
	// The last stamp given. Whatever echoes a later one answers something sent after this call.
	uint64_t last_stamp() const { return last_stamp_; }
	// Clears a datagram's echo unless it is of this endpoint's incarnation: the stamp is then not of this process's
	// clock. Call move_past_echoed_incarnation first, which reads the echo.
	void clear_foreign_echo(Datagram &datagram) const;
	// Whether a datagram echoes a stamp of another process of this node, with this incarnation number or a higher
	// one. Then the storage was wiped and gave out a number again. The node takes the number after the echoed one,
	// and its storage must keep that for the next start.
	bool move_past_echoed_incarnation(const Datagram &datagram)
	{
		return datagram.echo.time != 0 && move_past_incarnation(datagram.echo.incarnation);
	}
	// The same for the incarnation in another node's roster entry for this node (Roster::conflicting_incarnation).
	bool move_past_incarnation(const Incarnation &other);

	// ---- what is known of an endpoint
	bool is_fresh(int32_t endpoint, uint64_t now) const;
	bool is_fresh(const PeerRecord &peer, uint64_t now) const { return is_within_timeout(peer.echo, now); }
	bool has_timed_out(int32_t endpoint, uint64_t now) const;
	bool is_unresponsive(int32_t endpoint, uint64_t now) const;
	// The link to an endpoint: the settings' one for all, until nodes measure their links. Every timing that
	// depends on the peer reads its link here.
	const Link &link_to(int32_t) const { return nominal_; }
	const PeerRecord *find_fresh(int32_t endpoint, uint64_t now) const;
	// Its record if it is fresh and not unresponsive: a value may be asked of it by what it said.
	const PeerRecord *find_fresh_and_responsive(int32_t endpoint, uint64_t now) const;
	// Whether it was heard, fresh or not, and is not unresponsive. A value it said it has may be asked of it.
	bool can_be_asked(int32_t endpoint, uint64_t now) const
	{
		return has_heard_from(endpoint) && !is_unresponsive(endpoint, now);
	}
	// What a node says of its lane for this request. not_started_record: it computes another request, or none.
	// nullptr: it is not fresh.
	const LaneRecord *find_fresh_lane_record(int32_t node, const RequestId &request, uint64_t now) const;
	// The incarnation a node was last heard in. What it said in an earlier one tells nothing of what it has now.
	Incarnation last_incarnation(int32_t node) const;
	// The node's record if it has answered something sent after the stamp `since` (0: anything), in the incarnation
	// it was last heard in. nullptr: not yet. The answer counts however old it is. So a caller that asks many nodes
	// one after another has all their answers in the end, even if they are never all fresh at once.
	const PeerRecord *find_answer_after(int32_t node, uint64_t since) const;
	// Whether it ever sent this endpoint a datagram.
	bool has_heard_from(int32_t endpoint) const;
	Stamp echo_to(int32_t endpoint) const;

	// ---- what is heard, and what time alone changes
	// Call before record_datagram(). Whether the datagram answers an ask by which its sender had timed out, in the
	// incarnation the sender had then. If so the network was cut, and the sender never stopped. Returns the last
	// stamp the sender had echoed before: until then the network was not cut (0: it had echoed none). nullopt: the
	// datagram shows no cut.
	std::optional<uint64_t> find_connected_until(const Datagram &datagram, uint64_t now) const;
	// Records a datagram heard at `now`. Call clear_foreign_echo() on it first. What it says replaces the sender's
	// record if its echo is later, or equal with a later stamp of the sender. The echo answers every ask up to its
	// stamp; an ask sent after that stamp stays unanswered.
	RecordChange record_datagram(const Datagram &datagram, uint64_t now);
	// The endpoints that may have become unresponsive, timed out or no longer fresh since the last call, by time
	// alone. With what record_datagram and void_timeouts report, these are all the changes of the three: a result
	// derived from them is recomputed for these endpoints and no others. It may return an endpoint that did not
	// change.
	std::vector<int32_t> take_time_changes(uint64_t now);
	// Voids the timeouts that a cut of the network may have caused: those nodes are as if never asked.
	// connected_until: the network was not cut until then (find_connected_until). A node that had timed out by then
	// was silent while others answered, and stays timed out. Returns the nodes whose timeout was voided.
	std::vector<int32_t> void_timeouts(uint64_t now, uint64_t connected_until);

	// ---- the asks
	// Records that the datagram with this stamp asks the endpoint for an answer. If none comes, the endpoint times
	// out, counted from its earliest unanswered ask.
	void record_ask(int32_t endpoint, uint64_t stamp);
	// The endpoints whose unanswered ask is due to be repeated, by id. The caller sends each a datagram that wants
	// an answer, and reports it with record_ask(). A timed-out endpoint is not among them: it is asked again only
	// when a value or the gossip rotation comes to it.
	std::vector<int32_t> due_retries(uint64_t now);
	// Whether the endpoint may be asked about itself now. It may if it was never asked; if its ask is unanswered
	// and the backoff interval is over (at most a failure timeout, so a timed-out node is still tried); or if it
	// answered, and a refresh interval has passed since it was asked.
	bool is_ask_due(int32_t endpoint, uint64_t now) const;
	// The next candidate to ask for a value, in rotation, whatever each said: the first after `last_asked` in the
	// candidates' order, wrapping around. If `last_asked` is no candidate, it starts at index `rotation_offset`
	// modulo their number. An unresponsive candidate is skipped until an ask to it is due (is_ask_due). no_node:
	// all were skipped.
	//
	// `last_asked` must be the node that this value was last asked of. The rotation belongs to the value: with one
	// shared by all values, a value might never come to the one node that holds it.
	int32_t next_candidate(const std::vector<int32_t> &candidates, uint64_t now, uint32_t rotation_offset,
		int32_t last_asked) const;

	// ---- the requesters
	// A requester is not asked whether it is there, as a node is: it speaks as long as it is. If the endpoint is
	// not fresh and has no unanswered ask, its timeout starts at `now`.
	void start_timeout(int32_t endpoint, uint64_t now);
	// Erases the requesters that have timed out, and returns them. Records are erased nowhere else.
	std::vector<int32_t> forget_timed_out_requesters(uint64_t now);

	// Memory per endpoint, for the budget: its record in the map, its place in checks_, and its place in retries_
	// or timed_out_. A node has one more bit per shard, for the weights it stores beyond the layout's. Counted for
	// every node, and for max_requesters requesters with one request each.
	static constexpr uint64_t bytes_per_endpoint = 212 + 8 + 2 * 48;
	static_assert(sizeof(PeerRecord) <= 212);
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &group_config)
	{
		const uint64_t weights = ((uint64_t)layout.S + 7) / 8;
		return (uint64_t)layout.N * (bytes_per_endpoint + weights) +
			(uint64_t)group_config.max_requesters * bytes_per_endpoint;
	}

private:
	const PeerRecord *find_record(int32_t endpoint) const;  // nullptr: there is none

	// `echo` may be a little past `now`: take_stamp() never gives the same stamp twice.
	bool is_within_timeout(uint64_t echo, uint64_t now) const
	{
		return echo != 0 && now <= echo + timing.failure_timeout;
	}
	// How long its earliest unanswered ask has waited (0: it has none).
	static uint64_t unanswered_time(const PeerRecord &peer, uint64_t now)
	{
		return peer.unanswered_since != 0 && now > peer.unanswered_since ? now - peer.unanswered_since : 0;
	}
	bool has_timed_out(const PeerRecord &peer, uint64_t now) const
	{
		return unanswered_time(peer, now) > timing.failure_timeout;
	}
	bool is_unresponsive(int32_t endpoint, const PeerRecord &peer, uint64_t now) const
	{
		return unanswered_time(peer, now) > timing.unresponsive_after(link_to(endpoint));
	}
	bool is_fresh_and_responsive(int32_t endpoint, const PeerRecord &peer, uint64_t now) const
	{
		return is_within_timeout(peer.echo, now) && !is_unresponsive(endpoint, peer, now);
	}

	uint64_t retry_interval_for(int32_t endpoint, const PeerRecord &peer) const;
	uint64_t next_retry_at(int32_t endpoint, const PeerRecord &peer) const
	{
		return peer.last_ask_stamp + retry_interval_for(endpoint, peer);
	}
	void record_answer(int32_t endpoint, PeerRecord &peer, uint64_t echo);
	void clear_ask(int32_t endpoint, const PeerRecord &peer);
	void stop_retrying(int32_t endpoint, const PeerRecord &peer);
	void schedule_check(int32_t endpoint, PeerRecord &peer);

	const Link nominal_;
	uint64_t last_stamp_ = 0;
	// The endpoints with an unanswered ask that have not timed out, by when to repeat it.
	std::set<std::pair<uint64_t, int32_t>> retries_;
	// The nodes that had timed out by the last take_time_changes(), by PeerRecord::unanswered_since.
	std::set<std::pair<uint64_t, int32_t>> timed_out_;
	// The endpoints by when to check them next (PeerRecord::next_check_at).
	std::set<std::pair<uint64_t, int32_t>> checks_;
	uint64_t last_checked_at_ = 0;  // when take_time_changes() was last called
};

}  // namespace protocol
