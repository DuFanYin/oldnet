// Tests of the one datagram (protocol/datagram.h): what it carries comes back as it went, a datagram cut short or with
// bytes to spare is none, one with a whole piece fits the smallest MTU; the pieces an ask asks for; the request as a
// value; and what a node is told of a lane, joined (protocol/names.h, Told).
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/datagram.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 641, 7 };

Datagram full()
{
	Datagram d;
	d.from = 37;
	d.stamp = Stamp{ Life{ 3, 0xdeadbeef }, 123456789012ULL };
	d.echo = Stamp{ Life{ 2, 0x01234567 }, 98765432101ULL };
	d.self = Self{ 300, true, false, true, 5, 4000000 };
	Section s;
	s.lane = 1;
	s.told = Told{ Admission{ 4, r1 }, true, 12, 8, 16, Attempt{ 3, 8 }, 10 };
	LaneRecord &r = s.rec;
	r.attempt = Attempt{ 3, 8 };
	r.cache = 11;
	r.since = 9;
	r.step = 12;
	r.round = 41;
	r.handed = true;
	r.tokens = 4;
	r.prompt = true;
	r.stored = { { 300, 8 }, { 301, 8 } };
	r.made = { Made{ 299, 8, 9 } };
	Section other;	// a lane no request was in
	other.lane = 0;
	d.sections = { s, other };
	d.wish = 17;
	d.guests = { Guest{ 640, 3 }, Guest{ 2, 319 } };
	d.holders = { Guest{ 37, 299 } };
	d.asking = true;
	d.asks = { Ask{ part_name(r1, 300, 41, 12), 896, 65536 }, Ask{ slice_name(sum_name(r1, 18, 7, 12), 15), 0, 0 },
		   Ask{ snapshot_name(r1, 300, 8, 2), 1792, 0 }, Ask{ handed_name(r1, 2, 12), 0, 262144, true } };
	return d;
}

}	// namespace

TEST(datagram_round_trip)
{
	Datagram d = full(), back;
	CHECK(decode(encode(d), back) && back == d);
	// a piece: its bytes after the head
	d.asks.clear();
	d.piece = piece_at(part_name(r1, 300, 41, 12), std::vector<char>(5000, 'x'), 4480);
	CHECK(d.piece->bytes.size() == 520 && d.piece->total == 5000);
	CHECK(decode(encode(d), back) && back == d);
	// a record's checkpoints: steps of different shards, more than a byte's bits of shards
	std::vector<std::pair<int32_t, int32_t>> &stored = d.sections[0].rec.stored;
	stored = { { 3, 40 }, { 300, 40 }, { 301, 40 }, { 300, 8 }, { 305, 24 } };
	for (int32_t q = 310; q < 320; q++)
		stored.emplace_back(q, 23);
	CHECK(decode(encode(d, group), group, back) && back == d);
	// with a lane whose record tells of the most checkpoints it may (stored_most: of each step, every shard its
	// storage holds) and of the most it made before (made_most), a whole piece fits a datagram; what its header takes
	// is as reckoned
	d.guests.clear();
	d.holders.clear();
	d.sections.resize(1);
	d.sections[0].rec.made.assign(made_most, Made{ 299, 8, 9 });
	stored.clear();
	RequestTerms terms;	// 16 steps in flight and a checkpoint every 16: 4 + 1 steps stored, of 6 shards each
	terms.steps_in_flight = terms.checkpoint_every = 16;
	for (int c = stored_steps_most(layout, terms); c > 0; c--)
		for (int32_t q = 300; q <= 300 + layout.store; q++)
			stored.emplace_back(q, 8 * c);
	CHECK(stored.size() == stored_most(layout, terms) && stored.size() == 30);
	d.piece = piece_at(part_name(r1, 300, 41, 12), std::vector<char>(5000, 'x'), 0);
	CHECK(d.piece->bytes.size() == piece_bytes && encode(d).size() <= datagram_bytes);
	CHECK(decode(encode(d, group), group, back) && back == d);
	Datagram head = d;
	head.piece.reset();
	CHECK(header_size(head) <= header_most && header_size(head) == encode(d).size() - piece_bytes);
	// ... whatever the terms: checkpoints a step apart with many steps in flight, a record tells of as many as fit
	const RequestTerms close{ 16, 32, 1 };
	CHECK(stored_steps_most(layout, close) == 18 && stored_bytes_of((size_t)layout.store + 1, 18) <= stored_room);
	stored.clear();
	for (int c = stored_steps_most(layout, close); c > 0; c--)
		for (int32_t q = 300; q <= 300 + layout.store; q++)
			stored.emplace_back(q, c);
	head = d;
	head.piece.reset();
	CHECK(stored.size() == stored_most(layout, close) && header_size(head) <= header_most && encode(d, group).size() <= datagram_bytes);
	CHECK(decode(encode(d, group), group, back) && back == d);
	const Datagram f = full();
	CHECK(header_size(f) == encode(f).size() + name_bytes + 12);	// room for a piece's header
	// two shards; a count, a step and its bits; what it made before a KV cache it let go of
	CHECK(section_size(f.sections[0]) == section_size(f.sections[1]) + 2 * 4 + 1 + 4 + 1 + 12);
}

// A run's parity: the xor of its pieces, on the line what a piece is; any one of the run is the parity less the others,
// the value's last piece, shorter than the others, too
TEST(datagram_parity)
{
	const Name n = part_name(r1, 300, 41, 12);
	const uint32_t P = piece_bytes;
	std::vector<char> bytes(3 * P + 100);
	for (size_t k = 0; k < bytes.size(); k++)
		bytes[k] = (char)(k * 31 + k / 7);
	auto less = [&](uint32_t k) {	// the value as it came without piece k
		std::vector<char> b = bytes;
		std::fill(b.begin() + k * P, b.begin() + std::min<size_t>(b.size(), (k + 1) * P), 0);
		return b;
	};
	const Piece whole = parity_at(n, bytes, 0, 4);
	CHECK(whole.parity == 4 && whole.off == 0 && whole.total == bytes.size() && whole.bytes.size() == P && parity_fits(whole));
	for (uint32_t k = 0; k < 4; k++)
		CHECK(restored(whole, less(k), k) == piece_at(n, bytes, k * P).bytes, std::to_string(k));
	// on the line: as it went, and no more bytes than the run's first piece
	Datagram d = full(), back;
	d.asks.clear();
	Datagram plain = d;
	d.piece = whole;
	plain.piece = piece_at(n, bytes, 0);
	CHECK(decode(encode(d, group), group, back) && back == d && back.piece->parity == 4);
	CHECK(encode(d, group).size() == encode(plain, group).size());
	// a run in the middle; one that ends with the short piece; of the short piece alone
	const Piece middle = parity_at(n, bytes, P, 2), end = parity_at(n, bytes, 2 * P, 2), last = parity_at(n, bytes, 3 * P, 1);
	CHECK(parity_fits(middle) && restored(middle, less(1), 1) == piece_at(n, bytes, P).bytes && restored(middle, less(2), 2) == piece_at(n, bytes, 2 * P).bytes);
	CHECK(parity_fits(end) && end.bytes.size() == P && restored(end, less(3), 3) == piece_at(n, bytes, 3 * P).bytes);
	CHECK(parity_fits(last) && last.bytes == piece_at(n, bytes, 3 * P).bytes && restored(last, less(3), 3) == last.bytes);
	// of one piece: the piece
	const Piece one = parity_at(n, std::vector<char>{ 1, 2, 3, 4 }, 0, 1);
	CHECK(one.parity == 1 && one.bytes == (std::vector<char>{ 1, 2, 3, 4 }) && parity_fits(one));
	// no run of the value it says: past its pieces, from no piece's offset, not of the first piece's bytes; a piece is none
	Piece bad = whole;
	bad.parity = 5;
	CHECK(!parity_fits(bad));
	bad = middle;
	bad.off = P + 1;
	CHECK(!parity_fits(bad));
	bad = middle;
	bad.bytes.resize(100);
	CHECK(!parity_fits(bad));
	CHECK(!parity_fits(plain.piece.value()));
}

TEST(datagram_not_one)
{
	Datagram d = full(), back;
	std::vector<char> b = encode(d);
	for (size_t n : { (size_t)0, (size_t)1, b.size() / 2, b.size() - 1 }) {
		std::vector<char> cut(b.begin(), b.begin() + (long)n);
		CHECK(!decode(cut, back));
	}
	std::vector<char> more = b;
	more.push_back(0);
	CHECK(!decode(more, back));
	std::vector<char> other = b;
	other[0] = (char)(b[0] + 1);	// another version
	CHECK(!decode(other, back));
	// a piece whose bytes are not as many as it says, or past its value's end
	d.asks.clear();
	d.piece = Piece{ part_name(r1, 1, 0, 0), 896, 1000, std::vector<char>(200, 'y') };
	b = encode(d);
	CHECK(!decode(b, back));
	d.piece->bytes.resize(104);
	CHECK(decode(encode(d), back) && back == d);
	b = encode(d);
	b.pop_back();
	CHECK(!decode(b, back));
}

// the pieces an ask asks for: from its offset (a piece's), its length or the window, to the value's end
TEST(datagram_pieces_asked)
{
	const uint32_t P = piece_bytes;
	CHECK(pieces_asked(Ask{ request_name(r1), 0, 0 }, 3 * P, 2 * P) == (std::vector<uint32_t>{ 0, P }));
	CHECK(pieces_asked(Ask{ request_name(r1), P + 5, 0 }, 3 * P + 7, 8 * P) == (std::vector<uint32_t>{ P, 2 * P, 3 * P }));
	CHECK(pieces_asked(Ask{ request_name(r1), 0, 1 }, 3 * P, 8 * P) == (std::vector<uint32_t>{ 0 }));
	CHECK(pieces_asked(Ask{ request_name(r1), 9 * P, 0 }, 3 * P, P) == (std::vector<uint32_t>{ 0 }));	// past the end: from its start
	CHECK(pieces_asked(Ask{ request_name(r1), 0, 0 }, 0, P) == (std::vector<uint32_t>{ 0 }));		// an empty value: one piece
	const std::vector<Piece> ps = pieces_asked(Ask{ token_name(r1, 3), 0, 0 }, std::vector<char>{ 1, 2, 3, 4 }, P);
	CHECK(ps.size() == 1 && ps[0].total == 4 && ps[0].bytes == (std::vector<char>{ 1, 2, 3, 4 }) && ps[0].name == token_name(r1, 3));
	// how many pieces a value is, and its last one's bytes: of any size a value may be
	CHECK(pieces_of(0) == 1 && pieces_of(1) == 1 && pieces_of(P) == 1 && pieces_of(P + 1) == 2);
	CHECK(pieces_of(UINT32_MAX) == (uint32_t)((UINT32_MAX + (uint64_t)P - 1) / P) && pieces_of(UINT32_MAX) > 4000000);
	CHECK(piece_len(0, 0) == 0 && piece_len(P + 1, 0) == P && piece_len(P + 1, P) == 1 && piece_len(P, 2 * P) == 0);
}

TEST(datagram_request)
{
	const Request r{ r1, 32, 8, { 1, 2, 3, 151643 } };
	Request back;
	const std::vector<char> b = encode_request(r);
	CHECK(b.size() == 20 + 16 && decode_request(b, back) && back == r);
	CHECK(!decode_request(std::vector<char>(b.begin(), b.end() - 1), back) && !decode_request({}, back));
	CHECK(part_name(r1, 3, 41, 12).str() == "A(3,41,12)" && slice_name(sum_name(r1, 1, 254, 4), 2).str() == "S(1,254,4)/2" &&
	      token_name(r1, 5).str() == "Y(5)" && snapshot_name(r1, 3, 8, 2).str() == "X(3,8,2)");
}

// a lane as it is told, a lattice: of two admissions the later whole (a later epoch; of one epoch, the greater request),
// in whatever order they come; of one, each field the greater, and a later attempt's watermark its own
TEST(told_join)
{
	const RequestId r2{ 642, 1 };
	Told a{ Admission{ 3, r2 }, true, 9, 8, 8, Attempt{ 2, 8 }, 12 }, b{ Admission{ 4, r1 }, false, 1, EMPTY, EMPTY, Attempt{}, EMPTY };
	CHECK(!Told{}.live() && !a.live() && b.live());
	Told ab = a, ba = b;
	ab.join(b);
	ba.join(a);
	CHECK(ab == b && ba == b);
	Told c = b;
	c.admission.request = r2;	// two coordinators, one epoch: the greater request
	ab.join(c);
	c.join(b);
	CHECK(ab == c && c.request() == r2);
	Told d = b, e = b;
	d.collected = 5;
	d.attempt = Attempt{ 1, EMPTY };
	d.watermark = 7;
	d.completing = 18;
	e.done = true;
	e.completed = 2;
	e.completing = 2;
	e.attempt = Attempt{ 2, 2 };
	e.watermark = 3;
	Told de = d, ed = e;
	de.join(e);
	ed.join(d);
	CHECK(de == ed && de.done && de.collected == 5 && de.completed == 2 && de.attempt == (Attempt{ 2, 2 }) && de.watermark == 3);
	CHECK(de.completing == 18);	// the checkpoint being completed: the later one named
}
	for (int k = 0; k < 13; k++) {
		else if (k == 10)
		else if (k == 11)
			t.allreduce_slices = false;	// the two optimizations every node judges alike
		else
			t.checkpoint_copies = false;
