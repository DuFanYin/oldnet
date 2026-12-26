#include "protocol/evidence/sender.h"

#include <algorithm>
#include <utility>

namespace protocol {

Datagram Sender::head(int32_t to, size_t most)
{
	Datagram d;
	d.from = id;
	d.echo = ev.echo_for(to);
	d.self = self;
	d.section = Section{ request, rec };
	says(to, d);
	d.roster = roster.digest();
	const size_t size = header_size(d);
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

void Sender::send_piece(int32_t to, const Piece &piece)
{
	std::vector<char> b = encode_piece(piece, id, group);
	datagrams_out++;
	bytes_out += b.size();
	up.sent(b.size(), now);
	net.send(to, std::move(b));
}

}	// namespace protocol
