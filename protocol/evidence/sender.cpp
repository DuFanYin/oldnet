#include "protocol/evidence/sender.h"

#include <algorithm>
#include <utility>

namespace protocol {

Datagram Sender::head(int32_t to, int first, size_t most)
{
	Datagram d;
	d.from = id;
	d.echo = ev.echo_for(to);
	d.self = self;
	d.roster = roster.digest();
	if (wishes)
		if (auto w = wishes->find(to); w != wishes->end())
			d.wish = w->second;
	size_t size = header_size(d);
	auto add = [&](size_t k) {
		Section s{ (uint8_t)k, *lanes[k].told, *lanes[k].rec };
		if (!d.sections.empty() && size + section_size(s) > most)
			return false;
		size += section_size(s);
		d.sections.push_back(std::move(s));
		return true;
	};
	if (first >= 0)
		add((size_t)first);
	const uint32_t C = (uint32_t)lanes.size(), turn = lane_turn++;
	for (uint32_t i = 0; i < C; i++)
		if (const uint32_t k = (turn + i) % C; (int)k != first && !add(k))
			break;
	d.entries = roster.tell(to, most > size ? most - size : 0, now, ev.answering_entry(to, now) != nullptr);
	return d;
}

uint64_t Sender::send(int32_t to, Datagram &&d)
{
	stamped = std::max(now, stamped + 1);
	d.stamp = Stamp{ ev.life, stamped };
	if (d.asking)
		ev.asking(to, stamped);
	if (!d.entries.empty())
		roster.told(to, stamped, now);
	std::vector<char> b = encode(d, group);
	datagrams_out++;
	bytes_out += b.size();
	up.sent(b.size(), now);
	net.send(to, std::move(b));
	return stamped;
}

void Sender::send_bulk(int32_t to, const Piece &piece)
{
	std::vector<char> b = encode_bulk(piece, group);
	datagrams_out++;
	bytes_out += b.size();
	up.sent(b.size(), now);
	net.send(to, std::move(b));
}

}	// namespace protocol
