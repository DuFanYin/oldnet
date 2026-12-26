#include "protocol/evidence/sender.h"

#include <algorithm>
#include <utility>

namespace protocol {

Datagram Sender::head(int32_t to, size_t most, bool speaks)
{
	Datagram d;
	d.from = id;
	d.echo = ev.echo_for(to);
	d.self = self;
	d.section = Section{ request, rec };
	if (speaks)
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

uint64_t Sender::send_piece(int32_t to, Piece &&piece)
{
	Datagram d = head(to, header_most, false);
	d.piece = std::move(piece);
	return send(to, std::move(d));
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
