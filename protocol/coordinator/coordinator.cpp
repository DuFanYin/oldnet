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

const Told *Coordinator::waiting(int32_t x, const Told &lane, uint64_t now) const
{
	const auto e = ev.seen.find(x);
	const Told *t = e == ev.seen.end() || ev.absent(x, now) ? nullptr : &e->second.said.told;
	if (!t || t->request().requester != x || t->done)
		return nullptr;
	return lane.admission.epoch != 0 && lane.request() == t->request() ? nullptr : t;
}

// The lane is free with no request in it, or one done; or one whose requester is absent (the request
// is of no use to anyone, and is left to go on until another needs the lane)
bool Coordinator::free(const Told &lane, uint64_t now) const { return !lane.live() || ev.absent(lane.request().requester, now); }

// One at a time, of the requesters that wait each in its turn, and only while the lane is free. The request itself comes in
// before it is admitted: from its admission on the coordinator has what it decides of
bool Coordinator::take_in(const Told &lane, uint64_t now)
{
	const bool free = this->free(lane, now);
	if (intake) {
		const Told *t = waiting(intake->request.requester, lane, now);
		if (free && t && t->request() == intake->request)
			return false;
		intake.reset();
		return true;
	}
	if (!free)
		return false;
	int32_t next = -1;	// the first after the last one's, else the first
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
		if (waiting(it->first, lane, now) && (next < 0 || (next <= turn && it->first > turn)))
			next = it->first;
	if (next < 0)
		return false;
	turn = next;
	intake.emplace().request = waiting(next, lane, now)->request();
	return true;
}

// It admits once it has heard every node, or takes it as absent: no node it believes was told of a later
// admission than it was; and what the requester said last, as evidence, is that it waits
std::optional<Coordinator::Admitted> Coordinator::admit(const Told &lane, uint64_t now)
{
	if (take_in(lane, now) || !intake)	// (what it took in before may wait no more by now)
		return std::nullopt;
	const RequestId request = intake->request;
	const std::vector<char> *whole = intake->values.get(request_name(request));
	if (!whole || !ev.fresh(request.requester, now) || !ev.settled_on(id, now))
		return std::nullopt;
	Admitted a;
	a.told.admission = Admission{ lane.admission.epoch + 1, request };
	a.told.collected = waiting(request.requester, lane, now)->collected;
	a.request = *whole;
	intake.reset();
	net.log(std::format("node {}: request {} into lane 0 (epoch {})", id, request.str(), a.told.admission.epoch));
	tell_all();
	poll_now.insert(request.requester);
	return a;
}

void Coordinator::find_over(const Told &lane, uint64_t now)
{
	over.clear();
	for (auto it = ev.seen.lower_bound(layout.N); it != ev.seen.end(); ++it)
		if (const Entry *e = ev.fresh_entry(it->first, now); e && e->said.told.done) {
			const RequestId r = e->said.told.request();
			if (!(lane.live() && lane.request() == r) && ev.settled_over(r, id, now))
				over.insert(r);
		}
}

Datagram Coordinator::tells(Sender &sender, int32_t x, uint64_t now, size_t most) const
{
	Datagram d = sender.head(x, most);
	if (const Entry *e = layout.is_node(x) ? nullptr : ev.fresh_entry(x, now))
		d.over = over.count(e->said.told.request()) > 0;
	return d;
}

void Coordinator::poll(Sender &sender, int32_t x, uint64_t now) const
{
	Datagram d = tells(sender, x, now);
	d.asking = true;
	sender.send(x, std::move(d));
}

}	// namespace protocol
