// The coordinator's role on a node (protocol/role.h), where it meets the node: its polls go out as datagrams, what it
// decides of a lane is joined into what the lane is told, and a request it admits has a run.
#include <algorithm>
#include <format>

#include "protocol/node.h"

namespace protocol {

// What the coordinator tells an endpoint of the others, with what every datagram carries (first: the lane said first;
// -1: a requester's own, else in turn): the nodes not on their home, and those that hold what they made on a shard
// they left, a few at a time. A node and a requester alike: either asks them for what it lacks
Datagram Node::tells(int32_t x, int first)
{
	std::vector<Guest> gs = role_->guests_for(x, now), hs = role_->holders_for(x, now);
	for (const Lane &l : lanes_)	// a requester's: the lane its request is in
		if (first < 0 && l.told.request().requester == x)
			first = l.k;
	Datagram d = head_to(x, first, datagram_bytes - 8 * (gs.size() + hs.size()));
	d.guests = std::move(gs);
	d.holders = std::move(hs);
	return d;
}

void Node::poll(int32_t x)
{
	Datagram d = tells(x, -1);
	d.asking = true;
	send(x, std::move(d));
}

void Node::coordinate()
{
	role_->polls_due(now, [&](int32_t x) { poll(x); });
}

std::vector<Believed> Node::believed(const Lane &l) const
{
	std::vector<Believed> out;
	out.push_back(Believed{ id, &self_, &l.rec });
	for (const auto &[x, e] : peers.ev.seen)
		if (const LaneRecord *r = layout.is_node(x) && x != id && peers.ev.fresh(x, now) ? fresh_record(x, l) : nullptr)
			out.push_back(Believed{ x, &e.self, r });
	return out;
}

// its decisions, each period: of each lane's request, as if it were alone; of the nodes, whatever the requests (Assign);
// and whether the requesters of those in the lanes are there. A request it does not have yet is left as it is
void Node::decide()
{
	for (Lane &l : lanes_) {
		if (l.run && l.run->req)
			decide_on(l);
		if (const int32_t x = l.told.request().requester; l.told.live() && !peers.ev.fresh(x, now)) {
			if (!peers.ev.heard_of(x))
				peers.ev.judge_from(x, now);
			else if (peers.ev.ask_due(x, now))
				poll(x);
		}
	}
	if (peers.ev.settled(id, now) && role_->feasible(now))
		role_->assign(now);
}

// Advance, the low watermark; once every node is heard or absent, Recompute
void Node::decide_on(Lane &l)
{
	if (const auto c = v.advance(switches.checkpoint_copies); c && *c > told.completed) {
		net.log(std::format("node {}: request {}: checkpoint {} completed", id, told.request().str(), *c));
		told.completed = *c;
	Told told = l.told;
	const Role::Decided d = role_->decide_on(told, l.run->steps, l.terms.retention_steps, believed(l), peers.ev.settled_on(l.k, id, now), now);
	counts_.checkpoints_completed += d.checkpoints_completed;
	counts_.recomputations += d.recomputations;
	tell(l, told);
}

bool Node::admit()
{
	std::vector<const Told *> lanes;
	for (const Lane &l : lanes_)
		lanes.push_back(&l.told);
	std::optional<Role::Admitted> in;
	if (!role_->admit(lanes, now, in))
		return false;
	if (in) {
		Lane &l = lanes_[(size_t)in->lane];
		tell(l, in->told);
		put(l, request_name(in->told.request()), std::move(in->request));
		counts_.admissions++;
	}
	return true;
}

}	// namespace protocol
