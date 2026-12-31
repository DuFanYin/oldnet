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

#include "protocol/base/memory.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// Whether an endpoint owes an answer, and whether the ask is repeated.
enum class AskState : uint8_t {
	answered,    // it owes none
	repeated,    // it owes one, and the ask is repeated with backoff (PeerRecords::update_due_retries)
	timed_out,   // a node that was found to have timed out: the ask is no longer repeated
	unrepeated,  // a requester that owes one and is not asked again: its timeout was started, or it has timed out
};

struct PeerRecord {
	// The ask that it owes an answer to. PeerRecords changes it in one place (set_ask), with the endpoint's place
	// among the retries or the timed-out nodes, which is found by these fields.
	struct Ask {
		Time unanswered_since;  // since when it owes an answer: an ask's stamp, or start_timeout() (no_time:
					// none)
		Time last_stamp;        // the stamp of the latest ask to it (no_time: none)
		// repeats of an unanswered ask since the endpoint was last heard: each doubles the retry interval
		uint32_t unanswered_repeats = 0;
		AskState state = AskState::answered;
	};
	Ask ask;
	// the latest stamp of this endpoint that it echoed, on this endpoint's clock (no_time: none)
	Time echo;
	Stamp record_stamp;   // its own stamp on the datagram with that echo
	Stamp latest_stamp;   // the latest stamp heard from it, which is echoed back to it
	Time latest_came_at;  // when the datagram with that stamp reached this endpoint, on its clock
	NodeRecord node_record;
	NamedLaneRecord lane;  // a node's lane; a requester's own request
	// the first requester in its latest Datagram::request_reports (no_node: none yet)
	int32_t last_reported_requester = no_node;
	// when to check it next for a change by time alone (PeerRecords::take_time_changes; no_time: not scheduled)
	Time next_check_at;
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
// - Unresponsive: an ask to it went unanswered for Timing::unresponsive_after. A value is asked of it only when an ask
//   is due again (is_ask_due).
//
// An unanswered ask is repeated with backoff, so the loss of a datagram or two makes no endpoint time out. The backoff
// grows only while nothing is heard of the endpoint: any datagram of it, whether it answers the ask or not, shows that
// it is there, and the ask is repeated a retry interval after the last one. The interval grows to a refresh interval at
// the most. So an endpoint that was silent is asked again within a refresh interval after it is back, and at once if it
// speaks first.
//
// What an endpoint says before it echoes anything is kept as a hint of whom to ask, until a datagram with an echo
// comes. It is never evidence.
class PeerRecords {
public:
	// nominal: the link taken for every endpoint. nodes: their number; an endpoint numbered from there on
	// is a requester.
	PeerRecords(const Timing &timing, const Link &nominal, int32_t nodes);
	const Timing &timing() const { return timing_; }
	int32_t node_count() const { return nodes_; }
	// What it has of each endpoint, by id. Only this class changes them.
	const std::map<int32_t, PeerRecord> &records() const { return records_by_node_; }
	const PeerRecord *find_record(int32_t endpoint) const;  // nullptr: it has none

	// ---- this endpoint's own incarnation and stamps
	const Incarnation &incarnation() const { return incarnation_; }  // a requester's stays 0
	Time started_at() const { return started_at_; }                  // when its process started, by its clock
	void start_process(Time now, const Incarnation &own_incarnation);
	// The stamp for a datagram sent now: the clock's time, or one more than the last stamp if that is later. No two
	// are the same.
	Stamp take_stamp(Time now);
	// The last stamp given. Whatever echoes a later one answers something sent after this call.
	Time last_stamp() const { return last_stamp_; }
	// Clears a datagram's echo unless it is of this endpoint's incarnation: the stamp is then not of this process's
	// clock. Call raise_incarnation_past_echo first, which reads the echo.
	void clear_foreign_echo(Datagram &datagram) const;
	// If the datagram echoes a stamp of another process of this node, with this incarnation number or a higher one,
	// the storage was wiped and gave out a number again: the node takes the number after the echoed one. Returns
	// whether it did. The storage must keep that number for the next start.
	bool raise_incarnation_past_echo(const Datagram &datagram)
	{
		return datagram.echo.time.is_set() && raise_incarnation_past(datagram.echo.incarnation);
	}
	// The same for the incarnation in another node's roster entry for this node (Roster::conflicting_incarnation).
	bool raise_incarnation_past(const Incarnation &other);

	// ---- what is known of an endpoint
	bool is_fresh(const PeerRecord &peer, Time now) const { return is_within_timeout(peer.echo, now); }
	bool has_timed_out(int32_t endpoint, Time now) const;
	bool is_unresponsive(int32_t endpoint, Time now) const;
	const PeerRecord *find_fresh(int32_t endpoint, Time now) const;
	// Its record if it is fresh and not unresponsive: a value may be asked of it by what it said.
	const PeerRecord *find_fresh_and_responsive(int32_t endpoint, Time now) const;
	// Whether it was heard, fresh or not, and is not unresponsive.
	bool can_be_asked(int32_t endpoint, Time now) const
	{
		return has_heard_from(endpoint) && !is_unresponsive(endpoint, now);
	}
	// What a node says of its lane for this request. not_started_record: it computes another request, or none.
	// nullptr: it is not fresh.
	const LaneRecord *find_fresh_lane_record(int32_t node, const RequestId &request, Time now) const;
	// The incarnation a node was last heard in. What it said in an earlier one tells nothing of what it has now.
	Incarnation last_incarnation(int32_t node) const;
	// The node's record if it has answered something sent after the stamp `since` (no_time: anything), in the
	// incarnation it was last heard in. nullptr: not yet. The answer counts however old it is.
	const PeerRecord *find_answer_after(int32_t node, Time since) const;
	// Whether the endpoint said this datagram before another of its datagrams that came already. What it says of
	// things that change is then no longer so: the word said later stands, not the one that came later.
	bool is_said_before_latest(const Datagram &datagram) const;
	// Whether the endpoint has said, a retry interval or more after this datagram, another one that came already.
	// What it asked for here and still lacked by then, it has asked for again.
	bool is_superseded(const Datagram &datagram) const;
	// Whether it ever sent this endpoint a datagram.
	bool has_heard_from(int32_t endpoint) const;
	// Says in a datagram to the endpoint the latest stamp heard from it, and until when what it sent has been read
	// (protocol::read_through).
	void put_echo(Datagram &datagram, int32_t endpoint, Time now) const;
	// How long the datagram read last had waited at this endpoint. What came after it waits as long: at a time t,
	// what came by t - reading_lag() has been read.
	void set_reading_lag(Duration waited) { reading_lag_ = waited; }
	Duration reading_lag() const { return reading_lag_; }

	// ---- what is heard, and what time alone changes
	// Call before record_datagram(). If the datagram answers an ask by which its sender had timed out, and the
	// sender is still in the incarnation it had then, the network was cut and the sender never stopped. Returns the
	// last stamp the sender had echoed before: until then the network was whole (no_time: it had echoed none).
	// nullopt: the datagram shows no cut.
	std::optional<Time> find_connected_until(const Datagram &datagram, Time now) const;
	// Records a datagram heard at `now`. Call clear_foreign_echo() on it first. What it says replaces the sender's
	// record if its echo is later, or equal with a later stamp of the sender. The echo answers every ask up to its
	// stamp; an ask sent after that stamp stays unanswered.
	RecordChange record_datagram(const Datagram &datagram, Time now);
	// The endpoints that may have become unresponsive, timed out or ceased to be fresh since the last call, by time
	// alone. With what record_datagram, void_timeouts and forget_timed_out_requesters report, these are all the
	// changes of the three, so what is derived from them is recomputed for these endpoints alone. It may return an
	// endpoint that did not change.
	std::vector<int32_t> take_time_changes(Time now);
	// Voids the timeouts that a cut of the network may have caused: those nodes are as if never asked.
	// connected_until: the network was not cut until then (find_connected_until). A node that had timed out by then
	// was silent while others answered, and stays timed out. Returns the nodes whose timeout was voided.
	std::vector<int32_t> void_timeouts(Time now, Time connected_until);

	// ---- the asks
	// Records that the datagram with this stamp asks the endpoint for an answer. If an earlier ask is unanswered,
	// the endpoint's timeout keeps running from that one.
	void record_ask(int32_t endpoint, Time stamp);
	// The endpoints whose unanswered ask is due to be repeated, by id. The caller sends each a datagram that wants
	// an answer, and reports it with record_ask(). A timed-out endpoint is not among them: it is asked again only
	// when a value or the gossip rotation comes to it. Stops the retries of those that have timed out.
	std::vector<int32_t> update_due_retries(Time now);
	// Whether an ask to the endpoint is due. It is if the endpoint was never asked; if an ask is unanswered and the
	// backoff interval is over (at most a refresh interval, so a timed-out node is still tried); or if it answered,
	// and a refresh interval has passed since it was asked.
	bool is_ask_due(int32_t endpoint, Time now) const;
	// Whether to ask the endpoint now for what it has not said since the stamp `since`: it was not asked after
	// that, or an ask to it is due.
	bool is_ask_due_since(int32_t endpoint, Time since, Time now) const
	{
		const PeerRecord *peer = find_record(endpoint);
		const bool was_asked = peer && peer->ask.last_stamp > since;
		return !was_asked || is_ask_due(endpoint, now);
	}
	// The next candidate to ask for a value, in rotation, whatever each said: the first after `last_asked` in the
	// candidates' order, wrapping around. If `last_asked` is no candidate, it starts at index `rotation_offset`
	// modulo their number. An unresponsive candidate is skipped until an ask to it is due (is_ask_due). no_node:
	// all were skipped.
	//
	// `last_asked` must be the node that this value was last asked of. The rotation belongs to the value: with one
	// shared by all values, a value might never come to the one node that holds it.
	int32_t next_candidate(
		const std::vector<int32_t> &candidates, Time now, uint32_t rotation_offset, int32_t last_asked) const;

	// ---- the requesters
	// A requester is not asked whether it is there: it speaks once per refresh interval as long as it is. If the
	// endpoint is not fresh and owes no answer, its timeout starts at `now`.
	void start_timeout(int32_t endpoint, Time now);
	// Erases the requesters that have timed out, and returns them. Records are erased nowhere else.
	std::vector<int32_t> forget_timed_out_requesters(Time now);

	// Memory budget: each endpoint's record, its place in checks_, and its place in retries_ or timed_out_. A
	// node's record also has a bit per shard, for the weights it stores beyond the layout's. Counted for every
	// node, and for max_requesters requesters with one request each.
	static uint64_t max_memory_bytes(const Layout &layout, const GroupConfig &group_config)
	{
		const uint64_t endpoint = tree_entry_bytes<decltype(records_by_node_)::value_type> +
			tree_entry_bytes<decltype(checks_)::value_type> +
			tree_entry_bytes<decltype(retries_)::value_type>;
		const uint64_t weights = allocated_bytes((static_cast<uint64_t>(layout.S) + 7) / 8);
		return static_cast<uint64_t>(layout.N) * (endpoint + weights) +
			static_cast<uint64_t>(group_config.max_requesters) * endpoint;
	}

private:
	const Timing timing_;
	const int32_t nodes_;
	Incarnation incarnation_;
	Time started_at_;
	Duration reading_lag_;
	// `echo` may be a little past `now`: take_stamp() never gives the same stamp twice.
	bool is_within_timeout(Time echo, Time now) const
	{
		return echo.is_set() && now <= echo + timing_.failure_timeout;
	}
	// How long it has owed an answer (0: it owes none).
	static Duration unanswered_time(const PeerRecord &peer, Time now)
	{
		return peer.ask.unanswered_since.is_set() && now > peer.ask.unanswered_since
			? now - peer.ask.unanswered_since
			: Duration{};
	}
	bool has_timed_out(const PeerRecord &peer, Time now) const
	{
		return unanswered_time(peer, now) > timing_.failure_timeout;
	}
	bool is_unresponsive(const PeerRecord &peer, Time now) const
	{
		return unanswered_time(peer, now) > timing_.unresponsive_after(nominal_);
	}
	bool is_fresh_and_responsive(const PeerRecord &peer, Time now) const
	{
		return is_within_timeout(peer.echo, now) && !is_unresponsive(peer, now);
	}

	Duration retry_interval_for(const PeerRecord &peer) const;
	Time next_retry_at(const PeerRecord &peer) const { return peer.ask.last_stamp + retry_interval_for(peer); }
	void record_answer(int32_t endpoint, PeerRecord &peer, Time echo);
	void restart_backoff(int32_t endpoint, PeerRecord &peer);
	void set_ask(int32_t endpoint, PeerRecord &peer, const PeerRecord::Ask &ask);
	void stop_retrying(int32_t endpoint, PeerRecord &peer);
	void schedule_check(int32_t endpoint, PeerRecord &peer);

	std::map<int32_t, PeerRecord> records_by_node_;
	const Link nominal_;
	Time last_stamp_;
	// The endpoints whose ask is repeated (AskState::repeated), by when to repeat it.
	std::set<std::pair<Time, int32_t>> retries_;
	// The nodes found to have timed out (AskState::timed_out), by PeerRecord::Ask::unanswered_since.
	std::set<std::pair<Time, int32_t>> timed_out_;
	// The endpoints by when to check them next (PeerRecord::next_check_at).
	std::set<std::pair<Time, int32_t>> checks_;
	Time last_checked_at_;  // when take_time_changes() was last called
};

}  // namespace protocol
