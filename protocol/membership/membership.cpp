#include "protocol/membership/membership.h"

#include <iterator>
#include <numeric>
#include <optional>
#include <utility>

namespace protocol {

// From one gossip partner to the next. It is coprime to the number of other nodes, so that as many picks in a row visit
// each of them once. It follows from the node's id, so that the nodes do not all go round in step.
static uint32_t gossip_stride(int32_t id, int32_t nodes)
{
	if (nodes < 3)
		return 1;
	const uint32_t others = static_cast<uint32_t>(nodes) - 1;
	uint32_t stride = 1 +
		static_cast<uint32_t>(
			(static_cast<uint64_t>(static_cast<uint32_t>(id)) * 0x9e3779b97f4a7c15ull) >> 32) %
			others;
	while (std::gcd(stride, others) != 1)
		stride = stride % others + 1;
	return stride;
}

Membership::Membership(const Env &env, std::vector<int32_t> &changed)
	: peer_records_(env.timing, env.config.link, env.layout.N),
	  liveness_(env.timing, env.config.link, env.layout.N),
	  placement_(env.graph),
	  roster_(env, placement_),
	  env_(env),
	  changed_nodes_(changed),
	  gossip_stride_(gossip_stride(env.id, env.layout.N))
{
}

bool Membership::raise_incarnation_past_roster()
{
	const std::optional<Incarnation> &other = roster_.conflicting_incarnation();
	return other && peer_records_.raise_incarnation_past(*other);
}

// ---- what comes in

// The echo is read before it is cleared: the one that is cleared is the very echo that shows a wiped storage. What is
// compared with the sender's earlier word is read before the datagram replaces it, and what is compared with its latest
// word after.
RecordedDatagram Membership::record_datagram(Datagram &datagram, Time now)
{
	RecordedDatagram recorded;
	recorded.has_raised_incarnation = peer_records_.raise_incarnation_past_echo(datagram);
	peer_records_.clear_foreign_echo(datagram);
	const int32_t sender = datagram.sender;
	const bool is_node = env_.layout.is_node(sender);
	const auto computed_request = [&] {
		const PeerRecord *peer = is_node ? peer_records_.find_record(sender) : nullptr;
		return peer ? peer->lane.request : RequestId{};
	};
	recorded.is_latest_word = !peer_records_.is_said_before_latest(datagram);
	const RequestId computed_before = computed_request();
	if (may_keep_record_of(sender))
		recorded.owes_datagram = record_and_note_changes(datagram, now);
	if (computed_before && computed_request() != computed_before)
		recorded.left_request = computed_before;
	recorded.is_superseded = peer_records_.is_superseded(datagram);
	return recorded;
}

bool Membership::record_and_note_changes(const Datagram &datagram, Time now)
{
	const int32_t sender = datagram.sender;
	const bool is_node = env_.layout.is_node(sender);
	// Set if this datagram shows that the network was cut: the network was whole until that time. Must be read
	// before the datagram is recorded, which clears the ask it answers.
	const std::optional<Time> connected_until =
		is_node ? peer_records_.find_connected_until(datagram, now) : std::nullopt;
	const RecordChange change = peer_records_.record_datagram(datagram, now);
	liveness_.record_datagram(datagram, now);
	const bool owes_datagram = roster_.record_datagram(datagram, peer_records_.incarnation(), now);
	const bool has_changed =
		change.node_changed || change.lane_changed || change.responsiveness_changed || change.has_restarted;
	if (is_node && has_changed)
		changed_nodes_.push_back(sender);
	// The network was cut, so the other nodes that timed out meanwhile may be present too.
	if (connected_until)
		for (int32_t node : peer_records_.void_timeouts(now, *connected_until))
			changed_nodes_.push_back(node);
	return owes_datagram;
}

// Every node is recorded, and at most max_requesters requesters. One more is ignored until another is forgotten.
bool Membership::may_keep_record_of(int32_t endpoint) const
{
	if (env_.layout.is_node(endpoint) || peer_records_.records().count(endpoint))
		return true;
	const auto first_requester = peer_records_.records().lower_bound(env_.layout.N);
	return std::distance(first_requester, peer_records_.records().end()) < env_.config.max_requesters;
}

// A forgotten requester has no record left for PeerRecords::take_time_changes to report, so it is noted here.
void Membership::forget_timed_out_requesters(Time now)
{
	for (int32_t requester : peer_records_.forget_timed_out_requesters(now))
		changed_nodes_.push_back(requester);
}

// ---- what goes out

std::vector<RosterEntry> Membership::entries_to_send(int32_t to, size_t room, Time now)
{
	const bool is_responsive = peer_records_.find_fresh_and_responsive(to, now) != nullptr;
	return roster_.entries_to_send(to, room, now, is_responsive);
}

Time Membership::stamp_and_record(int32_t to, Datagram &datagram, Time now)
{
	datagram.stamp = peer_records_.take_stamp(now);
	if (datagram.wants_answer)
		peer_records_.record_ask(to, datagram.stamp.time);
	if (!datagram.roster_entries.empty())
		roster_.record_sent(to, datagram.stamp.time, now);
	return datagram.stamp.time;
}

// ---- gossip

int32_t Membership::take_gossip_partner(Time now, bool starts_interval)
{
	if (env_.layout.N < 2)
		return no_node;
	const bool is_overdue = gossip_partner_ != no_node && now - partner_asked_at_ >= env_.retry_interval();
	if (!starts_interval && !is_overdue)
		return no_node;
	const uint64_t others = static_cast<uint64_t>(env_.layout.N) - 1;
	const uint64_t steps = static_cast<uint64_t>(gossip_count_++) * gossip_stride_ % others;
	// `steps` is less than N - 1, so this is never the node itself.
	gossip_partner_ = common::narrow<int32_t>(
		(static_cast<uint64_t>(env_.id) + 1 + steps) % static_cast<uint64_t>(env_.layout.N));
	partner_asked_at_ = now;
	return gossip_partner_;
}

bool Membership::finish_gossip(const Datagram &datagram)
{
	if (gossip_partner_ == no_node || datagram.sender != gossip_partner_)
		return false;
	if (datagram.liveness_ages.empty() || datagram.echo.time < gossip_ask_stamp_)
		return false;
	gossip_partner_ = no_node;
	return true;
}

// ---- what changed

std::vector<int32_t> Membership::take_changed_nodes(Time now)
{
	std::vector<int32_t> taken = std::exchange(changed_nodes_, {});
	for (int32_t endpoint : peer_records_.take_time_changes(now))
		taken.push_back(endpoint);
	for (int32_t node : liveness_.take_changes(now)) {
		if (node == env_.id)
			continue;
		placement_.set_failed(node, liveness_.was_reported_failed(node));
		taken.push_back(node);
	}
	return taken;
}

int32_t Membership::find_liveness_mismatch(Time now) const
{
	// While it hears no one it judges no one, and the placement stays as it was.
	if (!liveness_.is_connected(now))
		return no_node;
	for (int32_t node = 0; node < env_.layout.N; node++)
		if (node != env_.id && placement_.is_failed(node) != liveness_.is_failed(node, now))
			return node;
	return no_node;
}

}  // namespace protocol
