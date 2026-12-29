#include "protocol/membership/liveness.h"

namespace protocol {

Liveness::Liveness(const Timing &timing, const Link &nominal, int32_t nodes)
	: failure_timeout_(timing.failure_timeout),
	  isolated_after_(timing.refresh_interval + timing.unresponsive_after(nominal)),
	  nodes_(nodes),
	  last_known_alive_(nodes),
	  reported_failed_(nodes)
{
	// fails_at() as it stands before anything is heard.
	for (int32_t node = 0; node < nodes_; node++)
		expiries_.insert({ no_time + failure_timeout_, node });
}

void Liveness::record_datagram(const Datagram &datagram, Time now)
{
	if (!datagram.echo.time.is_set())
		return;
	if (!is_connected(now))
		connected_since_ = now;
	last_echo_at_ = now;
	if (datagram.sender >= nodes_)
		return;
	record_alive(datagram.sender, datagram.echo.time);
	for (size_t index = 0; index < datagram.liveness_ages.size(); index++) {
		if (datagram.liveness_ages[index] == age_unknown)
			continue;
		const Duration age = datagram.liveness_ages[index] * age_unit;
		if (no_time + age < datagram.echo.time)
			record_alive(
				datagram.first_age_node + common::narrow<int32_t>(index), datagram.echo.time - age);
	}
}

void Liveness::record_alive(int32_t node, Time alive_at)
{
	if (node >= nodes_ || alive_at <= last_known_alive_[node])
		return;
	last_known_alive_[node] = alive_at;
	if (reported_failed_[node])
		revived_.push_back(node);
}

std::vector<int32_t> Liveness::take_changes(Time now)
{
	std::vector<int32_t> changed;
	if (!is_connected(now))
		return changed;
	// This node hears others, for the first time or after a silence: no node is failed until a timeout from then.
	if (connected_since_at_last_check_ != connected_since_) {
		connected_since_at_last_check_ = connected_since_;
		for (int32_t node : std::exchange(failed_, {})) {
			mark_alive(node);
			changed.push_back(node);
		}
	}
	for (int32_t node : std::exchange(revived_, {}))
		if (reported_failed_[node] && !is_failed(node, now)) {
			failed_.erase(node);
			mark_alive(node);
			changed.push_back(node);
		}
	while (!expiries_.empty() && expiries_.begin()->first <= now) {
		const int32_t node = expiries_.begin()->second;
		expiries_.erase(expiries_.begin());
		// Its deadline has moved since it was queued: it was known alive later, or this node was cut off.
		if (fails_at(node) > now) {
			expiries_.insert({ fails_at(node), node });
			continue;
		}
		mark_failed(node);
		changed.push_back(node);
	}
	return changed;
}

void Liveness::mark_alive(int32_t node)
{
	reported_failed_[node] = 0;
	expiries_.insert({ fails_at(node), node });
}

void Liveness::mark_failed(int32_t node)
{
	reported_failed_[node] = 1;
	failed_.insert(node);
}

std::vector<uint8_t> Liveness::make_liveness_ages(int32_t first_node, int32_t own_id, Time now) const
{
	std::vector<uint8_t> ages;
	for (int32_t node = first_node; node < nodes_ && ages.size() < max_age_nodes; node++) {
		const Time alive = node == own_id ? now : last_known_alive(node);
		const uint64_t units = ((now - std::min(now, alive)).ns() + age_unit.ns() - 1) / age_unit.ns();
		ages.push_back(!alive.is_set() ? age_unknown
					       : common::narrow<uint8_t>(std::min<uint64_t>(units, age_unknown)));
	}
	return ages;
}

}  // namespace protocol
