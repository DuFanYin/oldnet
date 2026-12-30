#include "protocol/membership/peer_records.h"

#include <algorithm>
#include <tuple>

#include "common/find_in.h"

namespace protocol {

PeerRecords::PeerRecords(const Timing &timing, const Link &nominal, int32_t nodes)
	: timing_(timing),
	  nodes_(nodes),
	  nominal_(nominal)
{
}

// ---- this endpoint's own incarnation and stamps

void PeerRecords::start_process(Time now, const Incarnation &own_incarnation)
{
	started_at_ = now;
	incarnation_ = own_incarnation;
}

Stamp PeerRecords::take_stamp(Time now)
{
	last_stamp_ = std::max(now, last_stamp_ + Duration::from_ns(1));
	return { .incarnation = incarnation_, .time = last_stamp_ };
}

void PeerRecords::clear_foreign_echo(Datagram &datagram) const
{
	if (datagram.echo.incarnation != incarnation_)
		datagram.echo = Stamp{};
}

bool PeerRecords::raise_incarnation_past(const Incarnation &other)
{
	if (other == incarnation_ || other.number < incarnation_.number)
		return false;
	incarnation_.number = other.number + 1;
	return true;
}

// ---- what is known of an endpoint

const PeerRecord *PeerRecords::find_record(int32_t endpoint) const
{
	return common::find_in(records_by_node_, endpoint);
}

bool PeerRecords::has_timed_out(int32_t endpoint, Time now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && has_timed_out(*peer, now);
}

bool PeerRecords::is_unresponsive(int32_t endpoint, Time now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_unresponsive(*peer, now);
}

const PeerRecord *PeerRecords::find_fresh(int32_t endpoint, Time now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_fresh(*peer, now) ? peer : nullptr;
}

const PeerRecord *PeerRecords::find_fresh_and_responsive(int32_t endpoint, Time now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_fresh_and_responsive(*peer, now) ? peer : nullptr;
}

const LaneRecord *PeerRecords::find_fresh_lane_record(int32_t node, const RequestId &request, Time now) const
{
	const PeerRecord *peer = find_fresh(node, now);
	if (!peer)
		return nullptr;
	return peer->lane.request == request ? &peer->lane.record : &not_started_record;
}

Incarnation PeerRecords::last_incarnation(int32_t node) const
{
	const PeerRecord *peer = find_record(node);
	return peer ? peer->latest_stamp.incarnation : Incarnation{};
}

const PeerRecord *PeerRecords::find_answer_after(int32_t node, Time since) const
{
	const PeerRecord *peer = find_record(node);
	return peer && peer->echo > since ? peer : nullptr;
}

bool PeerRecords::is_said_before_latest(const Datagram &datagram) const
{
	const PeerRecord *peer = find_record(datagram.sender);
	return peer && datagram.stamp < peer->latest_stamp;
}

bool PeerRecords::is_superseded(const Datagram &datagram) const
{
	const PeerRecord *peer = find_record(datagram.sender);
	const Stamp repeated_by{ .incarnation = datagram.stamp.incarnation,
		.time = datagram.stamp.time + timing_.retry_interval(nominal_) };
	return peer && repeated_by <= peer->latest_stamp;
}

bool PeerRecords::has_heard_from(int32_t endpoint) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && peer->latest_stamp.time.is_set();
}

void PeerRecords::put_echo(Datagram &datagram, int32_t endpoint, Time now) const
{
	const PeerRecord *peer = find_record(endpoint);
	if (!peer || !peer->latest_stamp.time.is_set())
		return;
	datagram.echo = peer->latest_stamp;
	const Time came_and_waited = peer->latest_came_at + reading_lag_;
	const uint64_t read_past_ms = now > came_and_waited ? (now - came_and_waited).ns() / common::ms_to_ns(1) : 0;
	datagram.read_past_echo_ms = static_cast<uint16_t>(std::min<uint64_t>(read_past_ms, max_read_past_echo_ms));
}

// ---- what is heard, and what time alone changes

std::optional<Time> PeerRecords::find_connected_until(const Datagram &datagram, Time now) const
{
	const PeerRecord *peer = find_record(datagram.sender);
	if (!peer || !has_timed_out(*peer, now))
		return std::nullopt;
	const bool answers_the_ask = datagram.echo.time >= peer->unanswered_since;
	const bool is_same_incarnation =
		peer->latest_stamp.time.is_set() && peer->latest_stamp.incarnation == datagram.stamp.incarnation;
	if (!answers_the_ask || !is_same_incarnation)
		return std::nullopt;
	return peer->echo;
}

RecordChange PeerRecords::record_datagram(const Datagram &datagram, Time now)
{
	const int32_t sender = datagram.sender;
	PeerRecord &peer = records_by_node_[sender];
	const bool was_fresh = is_within_timeout(peer.echo, now);
	const bool was_responsive = is_fresh_and_responsive(peer, now);

	RecordChange change;
	change.has_restarted = peer.latest_stamp.time.is_set() &&
		datagram.stamp.incarnation != peer.latest_stamp.incarnation && datagram.stamp > peer.latest_stamp;
	if (datagram.stamp > peer.latest_stamp) {
		peer.latest_stamp = datagram.stamp;
		peer.latest_came_at = std::max(now, no_time + reading_lag_) - reading_lag_;
		restart_backoff(sender, peer);
	}
	record_answer(sender, peer, datagram.echo.time);
	// The later word replaces the record: that of a later incarnation, then that with the later echo, then the one
	// said later. So within an incarnation one without an echo (no_time) replaces only another without an echo.
	const auto order = [](const Stamp &stamp, Time echo) {
		return std::tuple(stamp.incarnation, echo, stamp.time);
	};
	if (order(datagram.stamp, datagram.echo.time) > order(peer.record_stamp, peer.echo)) {
		change.is_newer = datagram.echo.time.is_set();
		change.node_changed = !was_fresh || peer.node_record != datagram.node_record;
		change.lane_changed = !was_fresh || peer.lane != datagram.lane;
		peer.echo = datagram.echo.time;
		peer.record_stamp = datagram.stamp;
		peer.node_record = datagram.node_record;
		peer.lane = datagram.lane;
		if (!datagram.request_reports.empty())
			peer.last_reported_requester = datagram.request_reports.front().request.requester;
	}
	change.responsiveness_changed = was_responsive != is_fresh_and_responsive(peer, now);
	schedule_check(sender, peer);
	return change;
}

// An ask sent after the echoed stamp is still unanswered.
void PeerRecords::record_answer(int32_t endpoint, PeerRecord &peer, Time echo)
{
	if (!peer.unanswered_since.is_set() || echo < peer.unanswered_since)
		return;
	clear_ask(endpoint, peer);
	peer.unanswered_repeats = 0;
	if (peer.last_ask_stamp > echo) {
		peer.unanswered_since = peer.last_ask_stamp;
		retries_.insert({ next_retry_at(peer), endpoint });
	} else {
		peer.unanswered_since = no_time;
	}
}

// The endpoint was heard. Its ask is due a retry interval after the last one again, as if none had been repeated: how
// long an ask waits follows from how long the endpoint has been silent, not from what it left unanswered before.
void PeerRecords::restart_backoff(int32_t endpoint, PeerRecord &peer)
{
	if (peer.unanswered_repeats == 0)
		return;
	const bool was_in_retries = retries_.erase({ next_retry_at(peer), endpoint }) > 0;
	peer.unanswered_repeats = 0;
	if (was_in_retries)
		retries_.insert({ next_retry_at(peer), endpoint });
}

std::vector<int32_t> PeerRecords::take_time_changes(Time now)
{
	std::vector<int32_t> endpoints;
	last_checked_at_ = now;
	while (!checks_.empty() && checks_.begin()->first <= now) {
		const int32_t endpoint = checks_.begin()->second;
		checks_.erase(checks_.begin());
		PeerRecord &peer = records_by_node_.at(endpoint);
		peer.next_check_at = no_time;
		schedule_check(endpoint, peer);
		if (endpoint < nodes_ && has_timed_out(peer, now))
			stop_retrying(endpoint, peer);
		endpoints.push_back(endpoint);
	}
	return endpoints;
}

std::vector<int32_t> PeerRecords::void_timeouts(Time now, Time connected_until)
{
	// Asks first sent before this had timed out by connected_until: those timeouts stay.
	const Time earliest_voidable_ask =
		std::max(connected_until, no_time + timing_.failure_timeout) - timing_.failure_timeout;
	std::set<int32_t> voided;
	for (auto timed_out = timed_out_.lower_bound({ earliest_voidable_ask, 0 }); timed_out != timed_out_.end();
		++timed_out)
		voided.insert(timed_out->second);
	// Also the nodes that timed out since the last take_time_changes(), which are not in timed_out_ yet.
	for (auto check = checks_.begin(); check != checks_.end() && check->first <= now; ++check) {
		const int32_t endpoint = check->second;
		if (endpoint < nodes_ && has_timed_out(endpoint, now) &&
			records_by_node_.at(endpoint).unanswered_since >= earliest_voidable_ask)
			voided.insert(endpoint);
	}
	for (int32_t node : voided) {
		PeerRecord &peer = records_by_node_.at(node);
		clear_ask(node, peer);
		peer.unanswered_since = no_time;
		peer.last_ask_stamp = no_time;
		peer.unanswered_repeats = 0;
		schedule_check(node, peer);
	}
	return { voided.begin(), voided.end() };
}

// Schedules the next time after last_checked_at_ at which the endpoint becomes unresponsive, timed out or no longer
// fresh, as its record stands, in place of the check scheduled before.
void PeerRecords::schedule_check(int32_t endpoint, PeerRecord &peer)
{
	struct Span {
		Time from;  // no_time: it does not run
		Duration length;
	};
	const Span spans[] = {
		{ .from = peer.echo, .length = timing_.failure_timeout },
		{ .from = peer.unanswered_since, .length = timing_.unresponsive_after(nominal_) },
		{ .from = peer.unanswered_since, .length = timing_.failure_timeout },
	};
	Time next;  // no_time: never
	for (const Span &span : spans) {
		const Time past = span.from + span.length + Duration::from_ns(1);  // the first moment after the span
		const bool is_ahead = span.from.is_set() && past > last_checked_at_;
		if (is_ahead && (!next.is_set() || past < next))
			next = past;
	}
	if (next == peer.next_check_at)
		return;
	if (peer.next_check_at.is_set())
		checks_.erase({ peer.next_check_at, endpoint });
	peer.next_check_at = next;
	if (next.is_set())
		checks_.insert({ next, endpoint });
}

// ---- the asks

void PeerRecords::record_ask(int32_t endpoint, Time stamp)
{
	PeerRecord &peer = records_by_node_[endpoint];
	const bool was_in_retries = retries_.erase({ next_retry_at(peer), endpoint }) > 0;
	peer.last_ask_stamp = stamp;
	if (peer.unanswered_since.is_set()) {
		peer.unanswered_repeats++;
		if (was_in_retries)
			retries_.insert({ next_retry_at(peer), endpoint });
		return;
	}
	peer.unanswered_since = stamp;
	peer.unanswered_repeats = 0;
	retries_.insert({ next_retry_at(peer), endpoint });
	schedule_check(endpoint, peer);
}

// From the latest ask to the next: Timing::retry_interval, doubled with each repeat since the endpoint was last heard,
// at most a refresh interval. So an endpoint that is back is asked within a refresh interval however long it was away,
// and until it has timed out it gets a few asks more than if the interval went on doubling.
Duration PeerRecords::retry_interval_for(const PeerRecord &peer) const
{
	// The bound of 20 only keeps the shift from overflowing.
	const uint32_t doublings = std::min<uint32_t>(peer.unanswered_repeats, 20);
	return std::min((uint64_t{ 1 } << doublings) * timing_.retry_interval(nominal_), timing_.refresh_interval);
}

// Takes the endpoint out of retries_ or timed_out_. Call before its ask fields change: its place there is found by
// them.
void PeerRecords::clear_ask(int32_t endpoint, const PeerRecord &peer)
{
	if (!retries_.erase({ next_retry_at(peer), endpoint }))
		timed_out_.erase({ peer.unanswered_since, endpoint });
}

// The endpoint has timed out: update_due_retries() does not return it.
void PeerRecords::stop_retrying(int32_t endpoint, const PeerRecord &peer)
{
	retries_.erase({ next_retry_at(peer), endpoint });
	if (endpoint < nodes_)
		timed_out_.insert({ peer.unanswered_since, endpoint });
}

std::vector<int32_t> PeerRecords::update_due_retries(Time now)
{
	std::set<int32_t> due;
	for (auto retry = retries_.begin(); retry != retries_.end() && retry->first <= now; ++retry)
		due.insert(retry->second);
	std::vector<int32_t> to_ask_again;
	for (int32_t endpoint : due) {
		const PeerRecord &peer = records_by_node_.at(endpoint);
		// take_time_changes() may have taken it out already, but takes out nodes alone, and a requester's own
		// process never calls it.
		if (has_timed_out(peer, now))
			stop_retrying(endpoint, peer);
		else
			to_ask_again.push_back(endpoint);
	}
	return to_ask_again;
}

bool PeerRecords::is_ask_due(int32_t endpoint, Time now) const
{
	const PeerRecord *peer = find_record(endpoint);
	if (!peer || !peer->last_ask_stamp.is_set())
		return true;
	return now >= (peer->unanswered_since.is_set() ? next_retry_at(*peer)
						       : peer->last_ask_stamp + timing_.refresh_interval);
}

int32_t PeerRecords::next_candidate(
	const std::vector<int32_t> &candidates, Time now, uint32_t rotation_offset, int32_t last_asked) const
{
	const size_t count = candidates.size();
	if (count == 0)
		return no_node;
	const auto last_position = std::find(candidates.begin(), candidates.end(), last_asked);
	const size_t first = last_position != candidates.end()
		? static_cast<size_t>(last_position - candidates.begin()) + 1
		: rotation_offset % count;
	for (size_t offset = 0; offset < count; offset++) {
		const int32_t node = candidates[(first + offset) % count];
		if (!is_unresponsive(node, now) || is_ask_due(node, now))
			return node;
	}
	return no_node;
}

// ---- the requesters

void PeerRecords::start_timeout(int32_t endpoint, Time now)
{
	PeerRecord &peer = records_by_node_[endpoint];
	if (peer.unanswered_since.is_set() || is_fresh(peer, now))
		return;
	peer.unanswered_since = now;
	schedule_check(endpoint, peer);
}

std::vector<int32_t> PeerRecords::forget_timed_out_requesters(Time now)
{
	std::vector<int32_t> forgotten;
	for (auto each = records_by_node_.lower_bound(nodes_); each != records_by_node_.end();) {
		const int32_t requester = each->first;
		start_timeout(requester, now);
		if (!has_timed_out(each->second, now)) {
			++each;
			continue;
		}
		retries_.erase({ next_retry_at(each->second), requester });
		checks_.erase({ each->second.next_check_at, requester });
		each = records_by_node_.erase(each);
		forgotten.push_back(requester);
	}
	return forgotten;
}

}  // namespace protocol
