// Tests of the one datagram (protocol/transport/datagram.h): what it carries comes back as it went, a datagram cut short or with
// bytes to spare is none, one with a whole piece fits the smallest MTU; the pieces an ask asks for; the request as a
// value; and what a node is told of its lane, joined (protocol/base/names.h, Told).
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "protocol/transport/datagram.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 641, 7 };

OffLayout besides(uint32_t lacks, const std::vector<int32_t> &shards, uint32_t no_tables = 0)
{
	OffLayout o{ lacks, no_tables, {} };
	for (int32_t q : shards)
		o.hold_besides(q);
	return o;
}

Datagram full()
{
	Datagram d;
	d.from = 37;
	d.stamp = Stamp{ Life{ 3, 0xdeadbeef }, 123456789012ULL };
	d.echo = Stamp{ Life{ 2, 0x01234567 }, 98765432101ULL };
	d.self = Self{ 300, true, false, true, 5, 4000000, besides(5, { 301, 7 }, 2) };	// (its storage not as the layout has it)
	Section &s = d.section;
	s.told = Told{ Admission{ 4, r1 }, true, 12 };
	LaneRecord &r = s.rec;
	r.cache = 11;
	r.log_to = LogTo{ 14, 9 };
	r.step = 12;
	r.round = 41;
	r.handed = true;
	r.tokens = 4;
	r.prompt = true;
	d.requests = { RequestSaid{ r1, 4, false, 12 }, RequestSaid{ { 699, 7 }, 0, true, 0 }, RequestSaid{ { 650, 2 }, 5, false, 0 } };
	d.top = 6;
	d.roster = 0x0123456789abcdefull;
	d.entries = { Listing{ 640, Life{ 3, 77 }, 9, 3, {}, {} }, Listing{ 2, Life{ 0, 5 }, 0, -1, besides(5, { 12, 300 }, 1), { 299, 300 } } };
	d.over = true;
	d.asking = true;
	d.asks = { Ask{ part_name(r1, 300, 41, 12), 896, 65536 }, Ask{ slice_name(sum_name(r1, 18, 7, 12), 15), 0, 0 },
		   Ask{ token_name(r1, 8), 1792, 0 }, Ask{ handed_name(r1, 2, 12), 0, 262144, true, Class::bulk },
		   Ask{ weights_name(3, 7), 0, (1u << 29) - 1, false, Class::spare } };
	return d;
}

const Layout layout = block_layout(20, 16, 641, 5);
const uint32_t group = group_identity(layout, Terms{}, Timing{});

}	// namespace

TEST(datagram_round_trip)
{
	Datagram d = full(), back;
	CHECK(decode(encode(d, group), group, back) && back == d);
	// what its storage holds of two stages' tables, one stage's gone: read as it was said, stage by stage
	Layout two = block_layout(2, 1, 5, 2);
	two.table_stages = { 0, 1 };
	Datagram t = d;
	t.self.storage = two.off_layout(4, { 0, 1 }, { 0 });
	CHECK(decode(encode(t, group), group, back) && back == t && two.holds_tables(4, back.self.storage, 0) && !two.holds_tables(4, back.self.storage, 1));
	CHECK(header_size(t) == encode(t, group).size() + name_bytes + 12);
	d.asking = false;	// (that it asks and that it tells entries of the roster are said in one byte)
	CHECK(decode(encode(d, group), group, back) && back == d);
	// what it answers of the values it was asked for: one not held, one held behind so many bytes, one next to leave, one
	// not held whose ask it keeps, one it reads; a byte for their count, and each its name and four bytes
	Datagram s = d;
	s.answers = { Answer{ part_name(r1, 300, 41, 12) }, Answer{ slice_name(sum_name(r1, 18, 7, 12), 15), true, 123456 }, Answer{ handed_name(r1, 2, 12), true, 0 },
		      Answer{ part_name(r1, 300, 41, 13), false, 0, false, true }, Answer{ handed_name(r1, 2, 13), true, 0, true } };
	CHECK(decode(encode(s, group), group, back) && back == s && back.answers[1].ahead == 123456 && !back.answers[0].held && back.answers[2].held &&
	      !back.answers[2].reading && back.answers[3].kept && back.answers[4].reading);
	CHECK(header_size(s) == header_size(d) + 1 + 5 * answer_bytes && header_size(s) == encode(s, group).size() + name_bytes + 12);
	// a piece: its bytes after the head
	d.asks.clear();
	d.piece = piece_at(part_name(r1, 300, 41, 12), std::vector<char>(5000, 'x'), 4480);
	CHECK(d.piece->bytes.size() == 520 && d.piece->total == 5000);
	CHECK(decode(encode(d, group), group, back) && back == d);
	// a whole piece fits a datagram; what its header takes is as reckoned
	d.entries.clear();
	d.self.storage = OffLayout{};
	d.piece = piece_at(part_name(r1, 300, 41, 12), std::vector<char>(5000, 'x'), 0);
	CHECK(d.piece->bytes.size() == piece_bytes && encode(d, group).size() <= datagram_bytes);
	CHECK(decode(encode(d, group), group, back) && back == d);
	Datagram head = d;
	head.piece.reset();
	CHECK(header_size(head) <= header_most && header_size(head) == encode(d, group).size() - piece_bytes);
	// ... and whatever its storage holds besides the layout's, every shard there may be, and lacks of its tables
	d.self.storage = besides(31, { 0, shards_most - 1 }, 3);
	CHECK(storage_bytes(d.self.storage) == off_layout_bytes + tables_lacked_bytes + shards_most / 8);
	head = d;
	head.piece.reset();
	CHECK(header_size(head) <= header_most && encode(d, group).size() <= datagram_bytes);
	CHECK(decode(encode(d, group), group, back) && back == d);
	// how long ago each node was alive: as many nodes as a datagram tells of at most, beside the most its header takes; an
	// ask that begins a meeting; and a column of none, or of more than that, is no datagram
	d.piece.reset();
	d.meeting = true;
	d.ago_from = 896;
	d.ago.assign(ago_most, 3);
	d.ago.back() = ago_unknown;
	CHECK(encode(d, group).size() <= datagram_bytes && decode(encode(d, group), group, back) && back == d);
	d.ago.push_back(0);
	CHECK(!decode(encode(d, group), group, back));
	d.ago.pop_back();
	d.requests.push_back(RequestSaid{ { 651, 1 }, 6, false, 0 });	// (nor is one of more requests than three)
	CHECK(!decode(encode(d, group), group, back));
	const Datagram f = full();
	CHECK(header_size(f) == encode(f, group).size() + name_bytes + 12);	// room for a piece's header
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
	std::vector<char> b = encode(d, group);
	for (size_t n : { (size_t)0, (size_t)1, b.size() / 2, b.size() - 1 }) {
		std::vector<char> cut(b.begin(), b.begin() + (long)n);
		CHECK(!decode(cut, group, back));
	}
	std::vector<char> more = b;
	more.push_back(0);
	CHECK(!decode(more, group, back));
	std::vector<char> other = b;
	other[0] = (char)(b[0] + 1);	// of another group
	CHECK(!decode(other, group, back));
	// an entry of a node that says it left more shards than an entry says
	Datagram far = d;
	far.entries = { Listing{ 3, Life{ 1, 5 }, 4, 0, {}, {} } };
	for (int32_t q = 1; q <= (int32_t)left_most; q++)
		far.entries[0].left.push_back(q);
	CHECK(decode(encode(far, group), group, back) && back == far);
	far.entries[0].left.push_back((int32_t)left_most + 1);
	CHECK(!decode(encode(far, group), group, back));
	// an entry that says what no node says: the shard it is on past them all; flags it has no word of; a storage said to
	// lack what it lacks not; shards it stores besides or left not each once, ascending, or past them all. (The entry is
	// found by its life, which nothing else in the datagram has)
	far.entries = { Listing{ 3, Life{ 0xa5a5a5a5, 0x5a5a5a5a }, 4, 2, besides(1, { 20, 30 }, 1), { 7, 9 } } };
	const std::vector<char> good = encode(far, group);
	CHECK(decode(good, group, back) && back == far);
	const uint32_t life[2] = { 0xa5a5a5a5, 0x5a5a5a5a };
	const char *mark = reinterpret_cast<const char *>(life);
	const size_t at = (size_t)(std::search(good.begin(), good.end(), mark, mark + 8) - good.begin()) - 4;	// (the node's id before)
	CHECK(at + 38 <= good.size());
	const auto broken = [&](size_t off, auto value) {	// (node 4 bytes, life 8, count 4, shard 2, flags 1, lacks 4, tables 4, two shards 2 + 4, two left 1 + 4)
		std::vector<char> b = good;
		std::memcpy(b.data() + at + off, &value, sizeof(value));
		return !decode(b, group, back);
	};
	CHECK(broken(16, (int16_t)-2) && broken(16, (int16_t)shards_most) && !broken(16, (int16_t)(shards_most - 1)));
	CHECK(broken(18, (uint8_t)7));
	CHECK(broken(19, (uint32_t)0) && broken(23, (uint32_t)0));
	CHECK(broken(29, (uint16_t)30) && broken(31, (uint16_t)20) && broken(31, (uint16_t)shards_most));
	CHECK(broken(34, (uint16_t)9) && broken(36, (uint16_t)7) && broken(36, (uint16_t)shards_most) && !broken(36, (uint16_t)8));
	// a piece whose bytes are not as many as it says, or past its value's end
	d.asks.clear();
	d.piece = Piece{ part_name(r1, 1, 0, 0), 896, 1000, std::vector<char>(200, 'y') };
	b = encode(d, group);
	CHECK(!decode(b, group, back));
	d.piece->bytes.resize(104);
	CHECK(decode(encode(d, group), group, back) && back == d);
	b = encode(d, group);
	b.pop_back();
	CHECK(!decode(b, group, back));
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
	      token_name(r1, 5).str() == "Y(5)" && weights_name(3, 8).str() == "W(3,8)");
}

// the lane as it is told, a lattice: of two admissions the later whole (a later epoch; of one epoch, the greater request),
// in whatever order they come; of one, each field the greater
TEST(told_join)
{
	const RequestId r2{ 642, 1 };
	Told a{ Admission{ 3, r2 }, true, 9 }, b{ Admission{ 4, r1 }, false, 1 };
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
	e.done = true;
	Told de = d, ed = e;
	de.join(e);
	ed.join(d);
	CHECK(de == ed && de.done && de.collected == 5);
}

// the group's identity: other where any of what its nodes must agree on is, the same where what differs is a node's own
TEST(datagram_group)
{
	const Terms terms;
	const Timing times;
	Datagram d = full(), back;
	CHECK(group == group_identity(block_layout(20, 16, 641, 5), terms, times));
	std::set<uint32_t> others{ group };
	auto other = [&](const Layout &l, const Terms &t, const Timing &m) {
		const uint32_t g = group_identity(l, t, m);
		CHECK(others.insert(g).second && !decode(encode(d, group), g, back) && decode(encode(d, g), g, back) && back == d);
	};
	other(block_layout(20, 16, 642, 5), terms, times);	// a node more
	other(block_layout(20, 16, 641, 4), terms, times);	// what the storages hold
	other(block_layout(16, 20, 641, 5), terms, times);
	Layout tables = layout;
	tables.table_stages = { 0, 7 };
	other(tables, terms, times);
	for (int k = 0; k < 7; k++) {
		Terms t = terms;
		int *of[] = { &t.n_ctx, &t.order_asked, &t.requesters_heard };
		if (k < 3)
			*of[k] += 1;
		else if (k == 3)
			t.range_bytes *= 2;
		else if (k == 4)
			t.link.trip_ns += 1;
		else if (k == 5)
			t.link.up_mbit = 20.5;
		else
			t.allreduce_slices = false;	// the optimization every node judges alike
		other(layout, t, times);
	}
	// the model's shape on the layout: with a stage each and nothing on any; then an all-reduce on one, its bytes, a
	// handoff's, the rows' history, a shard's weights, what it hands on
	for (int k = 0; k < 8; k++) {
		Terms t = terms;
		t.model = ModelShape(layout.G);
		ModelShape::Stage &s = t.model.stages[3];
		if (k >= 1 && k <= 3)
			s.allreduces.push_back(AllreduceBytes{ k == 2 ? 8u : 0u, k == 3 ? 8u : 0u });
		else if (k == 4)
			s.handoff.added = 8;
		else if (k == 5)
			s.rows_history = 2;
		else if (k == 6)
			s.shard_bytes = 1;
		else if (k == 7)
			s.handed_bytes = 8;
		other(layout, t, times);
	}
	Timing m = times;
	m.poll += 1;
	other(layout, terms, m);
	m = times;
	m.timeout += 1;
	other(layout, terms, m);
	// how often a node is ticked is its own
	m = times;
	m.tick += 1;
	CHECK(group_identity(layout, terms, m) == group);
}

// A piece of a value no step waits for alone in its datagram: the group's other identity, the name, where the
// piece is of how many bytes, and its bytes, a whole piece's within a datagram. Neither kind of datagram is read as the
// other, nor one of another group, nor one cut short of its header or with bytes past its value's end
TEST(datagram_of_a_piece_alone)
{
	const Name sum = sum_name(r1, 18, 7, 12);
	const std::vector<char> value(5000, 'x');
	Piece back;
	for (const Piece &p : { piece_at(sum, value, 0), piece_at(sum, value, 4480), parity_at(sum, value, 0, 4), piece_at(weights_name(3, 9), std::vector<char>{}, 0) }) {
		const std::vector<char> b = encode_bulk(p, group);
		CHECK(b.size() == bulk_head_bytes + p.bytes.size() && b.size() <= datagram_bytes);
		CHECK(decode_bulk(b, group, back) && back == p && begins_bulk(b, group));
		Datagram d;
		CHECK(!decode(b, group, d) && !decode_bulk(b, group + 1, back));
	}
	Datagram d = full();
	CHECK(!decode_bulk(encode(d, group), group, back) && !begins_bulk(encode(d, group), group) && !begins_bulk({}, group));
	std::vector<char> b = encode_bulk(piece_at(sum, value, 4480), group);
	for (size_t n : { (size_t)0, (size_t)3, bulk_head_bytes - 1 }) {
		std::vector<char> cut(b.begin(), b.begin() + (long)n);
		CHECK(!decode_bulk(cut, group, back));
	}
	b.push_back(0);	// (the value's last piece, and a byte more)
	CHECK(!decode_bulk(b, group, back));
}
