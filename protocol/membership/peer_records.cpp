#include "protocol/membership/peer_records.h"

#include <algorithm>

namespace protocol {

PeerRecords::PeerRecords(const Timing &timing, const Link &nominal, int32_t nodes)
	: timing(timing),
	  nodes(nodes),
	  nominal_(nominal)
{
}

// ---- this endpoint's own incarnation and stamps

void PeerRecords::start_process(uint64_t now, const Incarnation &own_incarnation)
{
	started_at = now;
	incarnation = own_incarnation;
}

Stamp PeerRecords::take_stamp(uint64_t now)
{
	last_stamp_ = std::max(now, last_stamp_ + 1);
	return { .incarnation = incarnation, .time = last_stamp_ };
}

void PeerRecords::clear_foreign_echo(Datagram &datagram) const
{
	if (datagram.echo.incarnation != incarnation)
		datagram.echo = Stamp{};
}

bool PeerRecords::move_past_incarnation(const Incarnation &other)
{
	if (other == incarnation || other.number < incarnation.number)
		return false;
	incarnation.number = other.number + 1;
	return true;
}

// ---- what is known of an endpoint

const PeerRecord *PeerRecords::find_record(int32_t endpoint) const
{
	const auto found = records_by_node.find(endpoint);
	return found == records_by_node.end() ? nullptr : &found->second;
}

bool PeerRecords::is_fresh(int32_t endpoint, uint64_t now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_fresh(*peer, now);
}

bool PeerRecords::has_timed_out(int32_t endpoint, uint64_t now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && has_timed_out(*peer, now);
}

bool PeerRecords::is_unresponsive(int32_t endpoint, uint64_t now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_unresponsive(endpoint, *peer, now);
}

const PeerRecord *PeerRecords::find_fresh(int32_t endpoint, uint64_t now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_fresh(*peer, now) ? peer : nullptr;
}

const PeerRecord *PeerRecords::find_fresh_and_responsive(int32_t endpoint, uint64_t now) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && is_fresh_and_responsive(endpoint, *peer, now) ? peer : nullptr;
}

const LaneRecord *PeerRecords::find_fresh_lane_record(int32_t node, const RequestId &request, uint64_t now) const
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

const PeerRecord *PeerRecords::find_answer_after(int32_t node, uint64_t since) const
{
	const PeerRecord *peer = find_record(node);
	return peer && peer->echo > since && peer->record_stamp.incarnation == peer->latest_stamp.incarnation ? peer
													      : nullptr;
}

bool PeerRecords::has_heard_from(int32_t endpoint) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer && peer->latest_stamp.time != 0;
}

Stamp PeerRecords::echo_to(int32_t endpoint) const
{
	const PeerRecord *peer = find_record(endpoint);
	return peer ? peer->latest_stamp : Stamp{};
}

// ---- what is heard, and what time alone changes

std::optional<uint64_t> PeerRecords::find_connected_until(const Datagram &datagram, uint64_t now) const
{
	const PeerRecord *peer = find_record(datagram.sender);
	if (!peer || !has_timed_out(*peer, now))
		return std::nullopt;
	const bool answers_the_ask = datagram.echo.time >= peer->unanswered_since;
	const bool is_same_incarnation =
		peer->latest_stamp.time != 0 && peer->latest_stamp.incarnation == datagram.stamp.incarnation;
	if (!answers_the_ask || !is_same_incarnation)
		return std::nullopt;
	return peer->echo;
}

RecordChange PeerRecords::record_datagram(const Datagram &datagram, uint64_t now)
{
	const int32_t sender = datagram.sender;
	PeerRecord &peer = records_by_node[sender];
	const bool was_fresh = is_within_timeout(peer.echo, now);
	const bool was_responsive = is_fresh_and_responsive(sender, peer, now);

	RecordChange change;
	change.has_restarted = peer.latest_stamp.time != 0 &&
		datagram.stamp.incarnation != peer.latest_stamp.incarnation && datagram.stamp > peer.latest_stamp;
	peer.latest_stamp = std::max(peer.latest_stamp, datagram.stamp);
	record_answer(sender, peer, datagram.echo.time);
	// The later word replaces the record. One without an echo (0) replaces only another without an echo.
	if (std::pair(datagram.echo.time, datagram.stamp) > std::pair(peer.echo, peer.record_stamp)) {
		change.is_newer = datagram.echo.time != 0;
		change.node_changed = !was_fresh || peer.node_record != datagram.node_record;
		change.lane_changed = !was_fresh || peer.lane != datagram.lane;
		peer.echo = datagram.echo.time;
		peer.record_stamp = datagram.stamp;
		peer.node_record = datagram.node_record;
		peer.lane = datagram.lane;
		if (!datagram.request_reports.empty())
			peer.last_reported_requester = datagram.request_reports.front().request.requester;
	}
	change.responsiveness_changed = was_responsive != is_fresh_and_responsive(sender, peer, now);
	schedule_check(sender, peer);
	return change;
}

// An echo answers the asks up to its stamp. A later ask becomes the earliest unanswered one, and unanswered_repeats
// stays. Otherwise a node that always answers late would be asked at the shortest interval for ever, by every node that
// asks it.
void PeerRecords::record_answer(int32_t endpoint, PeerRecord &peer, uint64_t echo)
{
	if (peer.unanswered_since == 0 || echo < peer.unanswered_since)
		return;
	clear_ask(endpoint, peer);
	if (peer.last_ask_stamp > echo) {
		peer.unanswered_since = peer.last_ask_stamp;
		retries_.insert({ next_retry_at(endpoint, peer), endpoint });
	} else {
		peer.unanswered_since = 0;
		peer.unanswered_repeats = 0;
	}
}

std::vector<int32_t> PeerRecords::take_time_changes(uint64_t now)
{
	std::vector<int32_t> endpoints;
	last_checked_at_ = now;
	while (!checks_.empty() && checks_.begin()->first <= now) {
		const int32_t endpoint = checks_.begin()->second;
		checks_.erase(checks_.begin());
		const auto found = records_by_node.find(endpoint);
		// The check of a requester that was forgotten is still in the list.
		if (found == records_by_node.end())
			continue;
		PeerRecord &peer = found->second;
		peer.next_check_at = 0;
		schedule_check(endpoint, peer);
		if (endpoint < nodes && has_timed_out(peer, now))
			stop_retrying(endpoint, peer);
		endpoints.push_back(endpoint);
	}
	return endpoints;
}

std::vector<int32_t> PeerRecords::void_timeouts(uint64_t now, uint64_t connected_until)
{
	// Asks first sent before this had timed out by connected_until: those timeouts stay.
	const uint64_t earliest_voidable_ask =
		connected_until > timing.failure_timeout ? connected_until - timing.failure_timeout : 0;
	std::set<int32_t> voided;
	for (auto timed_out = timed_out_.lower_bound({ earliest_voidable_ask, 0 }); timed_out != timed_out_.end();
		++timed_out)
		voided.insert(timed_out->second);
	// Also the nodes that timed out since the last take_time_changes(), which are not in timed_out_ yet.
	for (auto check = checks_.begin(); check != checks_.end() && check->first <= now; ++check) {
		const int32_t endpoint = check->second;
		if (endpoint < nodes && has_timed_out(endpoint, now) &&
			records_by_node.at(endpoint).unanswered_since >= earliest_voidable_ask)
			voided.insert(endpoint);
	}
	for (int32_t node : voided) {
		PeerRecord &peer = records_by_node.at(node);
		clear_ask(node, peer);
		peer.unanswered_since = 0;
		peer.last_ask_stamp = 0;
		peer.unanswered_repeats = 0;
	}
	return { voided.begin(), voided.end() };
}

// Schedules the next time after last_checked_at_ at which the endpoint becomes unresponsive, timed out or no longer
// fresh, as its record stands. An earlier check already scheduled is kept: it schedules the next one.
void PeerRecords::schedule_check(int32_t endpoint, PeerRecord &peer)
{
	struct Span {
		uint64_t from;  // 0: it does not run
		uint64_t length;
	};
	const Span spans[] = {
		{ .from = peer.echo, .length = timing.failure_timeout },
		{ .from = peer.unanswered_since, .length = timing.unresponsive_after(link_to(endpoint)) },
		{ .from = peer.unanswered_since, .length = timing.failure_timeout },
	};
	uint64_t next = 0;  // 0: never
	for (const Span &span : spans) {
		const uint64_t past = span.from + span.length + 1;  // the first moment after the span
		if (span.from != 0 && past > last_checked_at_ && (next == 0 || past < next))
			next = past;
	}
	const bool is_scheduled = peer.next_check_at != 0;
	if (next == 0 || (is_scheduled && peer.next_check_at <= next))
		return;
	if (is_scheduled)
		checks_.erase({ peer.next_check_at, endpoint });
	peer.next_check_at = next;
	checks_.insert({ next, endpoint });
}

// ---- the asks

void PeerRecords::record_ask(int32_t endpoint, uint64_t stamp)
{
	PeerRecord &peer = records_by_node[endpoint];
	const bool was_in_retries = retries_.erase({ next_retry_at(endpoint, peer), endpoint }) > 0;
	peer.last_ask_stamp = stamp;
	// If an earlier ask is unanswered, the timeout keeps running from that one.
	if (peer.unanswered_since != 0) {
		peer.unanswered_repeats++;
		if (was_in_retries)
			retries_.insert({ next_retry_at(endpoint, peer), endpoint });
		return;
	}
	peer.unanswered_since = stamp;
	peer.unanswered_repeats = 0;
	retries_.insert({ next_retry_at(endpoint, peer), endpoint });
	schedule_check(endpoint, peer);
}

// From the latest ask to the next: Timing::retry_interval, doubled with each repeat, at most a failure timeout.
uint64_t PeerRecords::retry_interval_for(int32_t endpoint, const PeerRecord &peer) const
{
	const uint32_t doublings = std::min<uint32_t>(peer.unanswered_repeats, 20);
	return std::min(timing.retry_interval(link_to(endpoint)) << doublings, timing.failure_timeout);
}

// Takes the endpoint out of retries_ or timed_out_. Call before its ask fields change: its place there is found by
// them.
void PeerRecords::clear_ask(int32_t endpoint, const PeerRecord &peer)
{
	if (!retries_.erase({ next_retry_at(endpoint, peer), endpoint }))
		timed_out_.erase({ peer.unanswered_since, endpoint });
}

// The endpoint has timed out: its ask is no longer repeated.
void PeerRecords::stop_retrying(int32_t endpoint, const PeerRecord &peer)
{
	retries_.erase({ next_retry_at(endpoint, peer), endpoint });
	if (endpoint < nodes)
		timed_out_.insert({ peer.unanswered_since, endpoint });
}

std::vector<int32_t> PeerRecords::due_retries(uint64_t now)
{
	std::set<int32_t> due;
	for (auto retry = retries_.begin(); retry != retries_.end() && retry->first <= now; ++retry)
		due.insert(retry->second);
	std::vector<int32_t> to_ask_again;
	for (int32_t endpoint : due) {
		const PeerRecord &peer = records_by_node.at(endpoint);
		// A requester, as a rule: take_time_changes() has already taken a timed-out node out of retries_.
		if (has_timed_out(peer, now))
			stop_retrying(endpoint, peer);
		else
			to_ask_again.push_back(endpoint);
	}
	return to_ask_again;
}

bool PeerRecords::is_ask_due(int32_t endpoint, uint64_t now) const
{
	const PeerRecord *peer = find_record(endpoint);
	if (!peer || peer->last_ask_stamp == 0)
		return true;
	return now >= (peer->unanswered_since != 0 ? next_retry_at(endpoint, *peer)
						   : peer->last_ask_stamp + timing.refresh_interval);
}

int32_t PeerRecords::next_candidate(
	const std::vector<int32_t> &candidates, uint64_t now, uint32_t rotation_offset, int32_t last_asked) const
{
	const size_t count = candidates.size();
	if (count == 0)
		return no_node;
	const auto last_position = std::find(candidates.begin(), candidates.end(), last_asked);
	const size_t first = last_position != candidates.end() ? (size_t)(last_position - candidates.begin()) + 1
							       : rotation_offset % count;
	for (size_t offset = 0; offset < count; offset++) {
		const int32_t node = candidates[(first + offset) % count];
		if (!is_unresponsive(node, now) || is_ask_due(node, now))
			return node;
	}
	return no_node;
}

// ---- the requesters

void PeerRecords::start_timeout(int32_t endpoint, uint64_t now)
{
	PeerRecord &peer = records_by_node[endpoint];
	if (peer.unanswered_since != 0 || is_fresh(peer, now))
		return;
	peer.unanswered_since = now;
	schedule_check(endpoint, peer);
}

std::vector<int32_t> PeerRecords::forget_timed_out_requesters(uint64_t now)
{
	std::vector<int32_t> forgotten;
	for (auto each = records_by_node.lower_bound(nodes); each != records_by_node.end();) {
		const int32_t requester = each->first;
		start_timeout(requester, now);
		if (!has_timed_out(each->second, now)) {
			++each;
			continue;
		}
		retries_.erase({ next_retry_at(requester, each->second), requester });
		each = records_by_node.erase(each);
		forgotten.push_back(requester);
	}
	return forgotten;
}

}  // namespace protocol
