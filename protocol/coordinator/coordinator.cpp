#include <algorithm>
#include <cstdlib>
#include <format>

#include "protocol/coordinator/coordinator.h"

namespace protocol {

Coordinator::Coordinator(int32_t id, const Layout &layout, const Evidence &ev, NodeNetwork &net, uint64_t now)
	: id(id), layout(layout), ev(ev), net(net), poll_at((uint32_t)id), poll_time(now)
{
	tell_all();
}

void Coordinator::tell_all()
{
	for (int32_t x = 0; x < layout.N; x++)
		if (x != id)
			poll_now.insert(x);
}

const Told *Coordinator::waiting(int32_t x, const std::vector<const Told *> &lanes, uint64_t now) const
{
	const auto e = ev.seen.find(x);
	const Told *t = e == ev.seen.end() || e->second.said.empty() || ev.absent(x, now) ? nullptr : &e->second.said.front().told;
	if (!t || t->request().requester != x || t->done)
		return nullptr;
	return std::any_of(lanes.begin(), lanes.end(), [&](const Told *l) { return l->admission.epoch != 0 && l->request() == t->request(); }) ? nullptr : t;
}

// A lane is free that no request was in or whose request is done; with none, one whose requester is absent (the request
// is of no use to anyone, and is left to go on until another needs its lane). -1: none is
int Coordinator::free_lane(const std::vector<const Told *> &lanes, uint64_t now) const
{
	auto free = std::find_if(lanes.begin(), lanes.end(), [&](const Told *l) { return !l->live(); });
	if (free == lanes.end())
		free = std::find_if(lanes.begin(), lanes.end(), [&](const Told *l) { return ev.absent(l->request().requester, now); });
	return free == lanes.end() ? -1 : (int)(free - lanes.begin());
}

// One at a time, of the requesters that wait each in its turn, and only while a lane is free. The request itself comes in
// before it is admitted: from its admission on the coordinator has what it decides of
bool Coordinator::take_in(const std::vector<const Told *> &lanes, uint64_t now)
{
	const bool free = free_lane(lanes, now) >= 0;
	if (intake) {
		const Told *t = waiting(intake->request.requester, lanes, now);
		if (free && t && t->request() == intake->request)
			return false;
		intake.reset();
		return true;
	}
	if (!free)
		return false;
	int32_t next = -1;	// the first after the last one's, else the first
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
		if (waiting(it->first, lanes, now) && (next < 0 || (next <= turn && it->first > turn)))
			next = it->first;
	if (next < 0)
		return false;
	turn = next;
	intake.emplace().request = waiting(next, lanes, now)->request();
	return true;
}

// It admits once it has heard every node, of every lane, or takes it as absent: no node it believes was told of a later
// admission than it was; and what the requester said last, as evidence, is that it waits
std::optional<Coordinator::Admitted> Coordinator::admit(const std::vector<const Told *> &lanes, uint64_t now)
{
	if (take_in(lanes, now) || !intake)	// (what it took in before may wait no more by now)
		return std::nullopt;
	const RequestId request = intake->request;
	const std::vector<char> *whole = intake->values.get(request_name(request));
	if (!whole || !ev.fresh_said(request.requester, 0, now))
		return std::nullopt;
	uint32_t epoch = 0;
	for (size_t k = 0; k < lanes.size(); k++) {
		if (!ev.settled_on((int)k, id, now))
			return std::nullopt;
		epoch = std::max(epoch, lanes[k]->admission.epoch);
	}
	Admitted a;
	a.lane = free_lane(lanes, now);
	a.told.admission = Admission{ epoch + 1, request };
	a.told.collected = waiting(request.requester, lanes, now)->collected;
	a.request = *whole;
	intake.reset();
	net.log(std::format("node {}: request {} into lane {} (epoch {})", id, request.str(), a.lane, epoch + 1));
	tell_all();
	poll_now.insert(request.requester);
	return a;
}

void Coordinator::find_over(const std::vector<const Told *> &lanes, uint64_t now)
{
	over.clear();
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
		if (const Heard *h = ev.fresh_said(it->first, 0, now); h && h->told.done) {
			const RequestId r = h->told.request();
			if (std::none_of(lanes.begin(), lanes.end(), [&](const Told *l) { return l->live() && l->request() == r; }) &&
			    ev.settled_over(r, (int)lanes.size(), id, now))
				over.insert(r);
		}
}

Datagram Coordinator::tells(Sender &sender, int32_t x, int first, uint64_t now, size_t most) const
{
	for (size_t k = 0; k < sender.lanes.size(); k++)	// a requester's: the lane its request is in
		if (first < 0 && sender.lanes[k].told->request().requester == x)
			first = (int)k;
	Datagram d = sender.head(x, first, most);
	if (const Heard *h = layout.is_node(x) ? nullptr : ev.fresh_said(x, 0, now))
		d.over = over.count(h->told.request()) > 0;
	return d;
}

void Coordinator::poll(Sender &sender, int32_t x, uint64_t now) const
{
	Datagram d = tells(sender, x, -1, now);
	d.asking = true;
	sender.send(x, std::move(d));
}

}	// namespace protocol
