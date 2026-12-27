#include "protocol/membership/membership.h"

#include <iterator>
#include <numeric>
#include <optional>
#include <utility>

namespace protocol {

// The distance from one gossip partner to the next. It is coprime to the number of other nodes, so that as many gossip
// intervals visit each of them once. It differs from node to node, which makes the pairs as good as random: news
// reaches all N nodes within a few times log N intervals. With one stride for all it would take about the square root
// of N.
static uint32_t gossip_stride(int32_t id, int32_t nodes)
{
	if (nodes < 3)
		return 1;
	const uint32_t others = (uint32_t)nodes - 1;
	uint32_t stride = 1 + (uint32_t)(((uint64_t)(uint32_t)id * 0x9e3779b97f4a7c15ull) >> 32) % others;
	while (std::gcd(stride, others) != 1)
		stride = stride % others + 1;
	return stride;
}

Membership::Membership(const Env &env, std::vector<int32_t> &changed)
	: peer_records(env.timing, env.config.link, env.layout.N),
	  liveness(env.timing, env.config.link, env.layout.N),
	  placement(env.graph),
	  roster(env, placement),
	  env_(env),
	  changed_nodes_(changed),
	  gossip_stride_(gossip_stride(env.id, env.layout.N))
{
}

bool Membership::move_past_roster_incarnation()
{
	const std::optional<Incarnation> &other = roster.conflicting_incarnation();
	return other && peer_records.move_past_incarnation(*other);
}

// ---- what comes in

bool Membership::record_datagram(const Datagram &datagram, uint64_t now)
{
	const int32_t sender = datagram.sender;
	if (!may_keep_record_of(sender))
		return false;
	const bool is_node = env_.layout.is_node(sender);
	// Set if this datagram shows that the network was cut: the network was whole until that time. Must be read
	// before the datagram is recorded, which clears the ask it answers.
	const std::optional<uint64_t> connected_until =
		is_node ? peer_records.find_connected_until(datagram, now) : std::nullopt;
	const RecordChange change = peer_records.record_datagram(datagram, now);
	liveness.record_datagram(datagram, now);
	const bool owes_datagram = roster.record_datagram(datagram, peer_records.incarnation, now);
	if (is_node &&
		(change.node_changed || change.lane_changed || change.responsiveness_changed || change.has_restarted))
		changed_nodes_.push_back(sender);
	// A node that had timed out answers in the same incarnation, so the network was cut. Other nodes that timed out
	// meanwhile may be present too: they are treated as never asked. A node that had timed out before the cut stays
	// so.
	if (connected_until)
		for (int32_t node : peer_records.void_timeouts(now, *connected_until))
			changed_nodes_.push_back(node);
	return owes_datagram;
}

// Every node is recorded, and at most max_requesters requesters. One more is ignored until another is forgotten.
bool Membership::may_keep_record_of(int32_t endpoint) const
{
	if (env_.layout.is_node(endpoint) || peer_records.records_by_node.count(endpoint))
		return true;
	const auto first_requester = peer_records.records_by_node.lower_bound(env_.layout.N);
	return std::distance(first_requester, peer_records.records_by_node.end()) < env_.config.max_requesters;
}

// A requester is forgotten two failure timeouts after its last word at the earliest: it stops being fresh after one,
// and has one more to speak again (PeerRecords::start_timeout). Its record is erased, so PeerRecords::take_time_changes
// no longer reports it: it is noted as changed here.
void Membership::forget_timed_out_requesters(uint64_t now)
{
	for (int32_t requester : peer_records.forget_timed_out_requesters(now))
		changed_nodes_.push_back(requester);
}

// ---- what goes out

std::vector<RosterEntry> Membership::entries_to_send(int32_t to, size_t room, uint64_t now)
{
	const bool is_responsive = peer_records.find_fresh_and_responsive(to, now) != nullptr;
	return roster.entries_to_send(to, room, now, is_responsive);
}

uint64_t Membership::stamp_and_record(int32_t to, Datagram &datagram, uint64_t now)
{
	datagram.stamp = peer_records.take_stamp(now);
	if (datagram.wants_answer)
		peer_records.record_ask(to, datagram.stamp.time);
	if (!datagram.roster_entries.empty())
		roster.record_sent(to, datagram.stamp.time, now);
	return datagram.stamp.time;
}

// ---- gossip

int32_t Membership::take_gossip_partner(uint64_t now, bool starts_interval)
{
	if (env_.layout.N < 2)
		return no_node;
	const bool is_overdue = gossip_partner_ != no_node && now - partner_asked_at_ >= env_.retry_interval();
	if (!starts_interval && !is_overdue)
		return no_node;
	const uint64_t others = (uint64_t)env_.layout.N - 1;
	const uint64_t steps = (uint64_t)gossip_count_++ * gossip_stride_ % others;
	gossip_partner_ = (int32_t)(((uint64_t)env_.id + 1 + steps) % (uint64_t)env_.layout.N);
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

std::vector<int32_t> Membership::take_changed_nodes(uint64_t now)
{
	std::vector<int32_t> taken = std::exchange(changed_nodes_, {});
	for (int32_t endpoint : peer_records.take_time_changes(now))
		taken.push_back(endpoint);
	for (int32_t node : liveness.take_changes(now)) {
		if (node == env_.id)
			continue;
		placement.set_failed(node, liveness.was_reported_failed(node));
		taken.push_back(node);
	}
	return taken;
}

int32_t Membership::find_liveness_mismatch(uint64_t now) const
{
	// While it hears no one it judges no one, and the placement stays as it was.
	if (!liveness.is_connected(now))
		return no_node;
	for (int32_t node = 0; node < env_.layout.N; node++)
		if (node != env_.id && placement.is_failed(node) != liveness.is_failed(node, now))
			return node;
	return no_node;
}

}  // namespace protocol
