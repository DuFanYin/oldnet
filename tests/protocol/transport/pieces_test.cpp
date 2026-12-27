// Tests of a value in pieces (protocol/transport/pieces.h): the pieces an ask covers, the parity of a group, and
// PieceAssembly: pieces in any order and repeated, a parity before or after its pieces, what to ask for next, and a
// value that changes its size. The value has five pieces, the last one short.
#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include "protocol/transport/pieces.h"
#include "tests/check.h"

using namespace protocol;

namespace {

using Put = PieceAssembly::AddResult;
using Gap = PieceAssembly::Gap;
using Gaps = std::vector<Gap>;

const RequestId r1{ 9, 1 };
const ValueName name = token_name(r1, 3);

std::vector<char> value_of(uint32_t total)
{
	std::vector<char> bytes(total);
	for (uint32_t k = 0; k < total; k++)
		bytes[k] = (char)(k * 7 + k / piece_bytes + 1);
	return bytes;
}

const std::vector<char> value = value_of(4 * piece_bytes + 100);

Piece piece(uint32_t k) { return make_piece(name, value, k * piece_bytes); }
Piece parity(uint32_t first, uint32_t count) { return make_parity(name, value, first * piece_bytes, count); }

Gaps gaps(const PieceAssembly &assembly, uint32_t window) { return assembly.find_missing(window).gaps; }

}  // namespace

// An ask covers the pieces from its offset on, for its length or the window, up to the value's end
TEST(pieces_covered_by_an_ask)
{
	CHECK(asked_piece_offsets(Ask{ request_name(r1), 0, 0 }, 3 * piece_bytes, 2 * piece_bytes) ==
		(std::vector<uint32_t>{ 0, piece_bytes }));
	CHECK(asked_piece_offsets(Ask{ request_name(r1), piece_bytes + 5, 0 }, 3 * piece_bytes + 7, 8 * piece_bytes) ==
		(std::vector<uint32_t>{ piece_bytes, 2 * piece_bytes, 3 * piece_bytes }));
	CHECK(asked_piece_offsets(Ask{ request_name(r1), 0, 1 }, 3 * piece_bytes, 8 * piece_bytes) ==
		(std::vector<uint32_t>{ 0 }));
	// past the end: from the start
	CHECK(asked_piece_offsets(Ask{ request_name(r1), 9 * piece_bytes, 0 }, 3 * piece_bytes, piece_bytes) ==
		(std::vector<uint32_t>{ 0 }));
	// an empty value has one piece
	CHECK(asked_piece_offsets(Ask{ request_name(r1), 0, 0 }, 0, piece_bytes) == (std::vector<uint32_t>{ 0 }));
	const std::vector<Piece> pieces =
		asked_pieces(Ask{ token_name(r1, 3), 0, 0 }, std::vector<char>{ 1, 2, 3, 4 }, piece_bytes);
	CHECK(pieces.size() == 1);
	CHECK(pieces[0].total_bytes == 4);
	CHECK(pieces[0].bytes == (std::vector<char>{ 1, 2, 3, 4 }));
	CHECK(pieces[0].name == token_name(r1, 3));
}

// A parity is the xor of its pieces, and any one of them is the parity xor the others, also the value's shorter last
// piece
TEST(pieces_a_parity_rebuilds_any_piece_of_its_group)
{
	const ValueName name = partial_sum_name(r1, 300, 41, 12);
	std::vector<char> bytes(3 * piece_bytes + 100);
	for (size_t k = 0; k < bytes.size(); k++)
		bytes[k] = (char)(k * 31 + k / 7);
	auto value_without = [&](uint32_t index) {  // the value without this piece
		std::vector<char> without_piece = bytes;
		std::fill(without_piece.begin() + index * piece_bytes,
			without_piece.begin() + std::min<size_t>(without_piece.size(), (index + 1) * piece_bytes), 0);
		return without_piece;
	};
	const Piece whole = make_parity(name, bytes, 0, 4);
	CHECK(whole.parity_count == 4);
	CHECK(whole.offset == 0);
	CHECK(whole.total_bytes == bytes.size());
	CHECK(whole.bytes.size() == piece_bytes);
	CHECK(is_valid_parity(whole));
	for (uint32_t k = 0; k < 4; k++)
		CHECK(rebuild_piece(whole, value_without(k), k) == make_piece(name, bytes, k * piece_bytes).bytes,
			std::to_string(k));
	// a group in the middle; one that ends with the short piece; the short piece alone
	const Piece middle = make_parity(name, bytes, piece_bytes, 2),
		    end = make_parity(name, bytes, 2 * piece_bytes, 2),
		    last = make_parity(name, bytes, 3 * piece_bytes, 1);
	CHECK(is_valid_parity(middle) &&
		rebuild_piece(middle, value_without(1), 1) == make_piece(name, bytes, piece_bytes).bytes &&
		rebuild_piece(middle, value_without(2), 2) == make_piece(name, bytes, 2 * piece_bytes).bytes);
	CHECK(is_valid_parity(end) && end.bytes.size() == piece_bytes &&
		rebuild_piece(end, value_without(3), 3) == make_piece(name, bytes, 3 * piece_bytes).bytes);
	CHECK(is_valid_parity(last) && last.bytes == make_piece(name, bytes, 3 * piece_bytes).bytes &&
		rebuild_piece(last, value_without(3), 3) == last.bytes);
	// the parity of one piece is that piece
	const Piece one = make_parity(name, std::vector<char>{ 1, 2, 3, 4 }, 0, 1);
	CHECK(one.parity_count == 1 && one.bytes == (std::vector<char>{ 1, 2, 3, 4 }) && is_valid_parity(one));
	// not valid: it covers more pieces than there are; its offset is no piece's; it is not as long as the first
	// piece; it is a plain piece
	Piece malformed = whole;
	malformed.parity_count = 5;
	CHECK(!is_valid_parity(malformed));
	malformed = middle;
	malformed.offset = piece_bytes + 1;
	CHECK(!is_valid_parity(malformed));
	malformed = middle;
	malformed.bytes.resize(100);
	CHECK(!is_valid_parity(malformed));
	CHECK(!is_valid_parity(make_piece(name, bytes, 0)));
}

// The pieces make the value in any order, and a repeated piece changes nothing
TEST(pieces_make_the_value_in_any_order)
{
	for (const std::vector<uint32_t> &order :
		std::vector<std::vector<uint32_t>>{ { 0, 1, 2, 3, 4 }, { 4, 3, 2, 1, 0 }, { 2, 4, 0, 3, 1 } }) {
		PieceAssembly assembly;
		uint32_t missing = 5;
		for (uint32_t index : order) {
			CHECK(assembly.add_piece(piece(index)) == Put::stored);
			CHECK(assembly.missing_count == --missing);
			CHECK(assembly.add_piece(piece(index)) == Put::nothing);
			CHECK(assembly.missing_count == missing);
		}
		CHECK(assembly.bytes == value);
	}
	// an empty value has one piece, which is empty
	PieceAssembly empty;
	CHECK(empty.add_piece(make_piece(name, {}, 0)) == Put::stored);
	CHECK(empty.missing_count == 0);
	CHECK(empty.bytes.empty());
}

// A parity that comes when one of its pieces is missing rebuilds that piece. When none is missing it does nothing
TEST(pieces_a_parity_rebuilds_the_only_missing_piece)
{
	for (uint32_t lost : { 1u, 4u }) {  // 4: the value's last piece, shorter than the parity
		PieceAssembly assembly;
		for (uint32_t k = 0; k < 5; k++)
			if (k != lost)
				CHECK(assembly.add_piece(piece(k)) == Put::stored);
		CHECK(assembly.add_piece(parity(1, 4)) == Put::stored);
		CHECK(assembly.missing_count == 0);
		CHECK(assembly.bytes == value);
		CHECK(!assembly.kept_parity);
		CHECK(assembly.add_piece(parity(1, 4)) == Put::nothing);
		CHECK(assembly.add_piece(piece(lost)) == Put::nothing);
	}
}

// A parity that comes when more than one of its pieces is missing is kept. Once only one is missing, that one is
// rebuilt
TEST(pieces_a_parity_is_kept_until_one_piece_is_missing)
{
	PieceAssembly assembly;
	CHECK(assembly.add_piece(piece(0)) == Put::stored);
	CHECK(assembly.find_missing_in_parity_group().empty());
	CHECK(assembly.add_piece(parity(1, 3)) == Put::parity_kept);
	CHECK(assembly.missing_count == 4);
	CHECK(assembly.find_missing_in_parity_group() == (Gaps{ { piece_bytes, 3 * piece_bytes } }));
	CHECK(assembly.add_piece(piece(2)) == Put::stored);
	CHECK(assembly.missing_count == 3);
	CHECK(assembly.find_missing_in_parity_group() ==
		(Gaps{ { piece_bytes, piece_bytes }, { 3 * piece_bytes, piece_bytes } }));
	CHECK(assembly.add_piece(piece(4)) == Put::stored);  // not of its group: the parity is still kept
	CHECK(assembly.missing_count == 2);
	CHECK(assembly.add_piece(piece(3)) == Put::stored);
	CHECK(assembly.missing_count == 0);
	CHECK(assembly.bytes == value);
	CHECK(!assembly.kept_parity);
	CHECK(assembly.find_missing_in_parity_group().empty());
}

// Of two parities that could not be used yet, the later one is kept
TEST(pieces_the_later_parity_is_kept)
{
	PieceAssembly assembly;
	CHECK(assembly.add_piece(parity(0, 2)) == Put::parity_kept);
	CHECK(assembly.add_piece(parity(2, 3)) == Put::parity_kept);
	CHECK(assembly.add_piece(piece(0)) == Put::stored);
	CHECK(assembly.missing_count == 4);
	CHECK(assembly.add_piece(piece(2)) == Put::stored);
	CHECK(assembly.add_piece(piece(3)) == Put::stored);  // and with it the last piece, from the kept parity
	CHECK(assembly.missing_count == 1);
	CHECK(gaps(assembly, 5 * piece_bytes) == (Gaps{ { piece_bytes, piece_bytes } }));
	// a parity of one piece is that piece
	CHECK(assembly.add_piece(parity(1, 1)) == Put::stored);
	CHECK(assembly.bytes == value);
}

// A piece rebuilt from one parity may leave only one missing in the kept parity's group: that one is rebuilt too
TEST(pieces_a_rebuilt_piece_completes_the_kept_parity)
{
	PieceAssembly assembly;
	CHECK(assembly.add_piece(parity(0, 3)) == Put::parity_kept);  // of pieces 0, 1, 2
	CHECK(assembly.add_piece(piece(0)) == Put::stored);
	CHECK(assembly.add_piece(piece(3)) == Put::stored);
	CHECK(assembly.add_piece(parity(2, 2)) == Put::stored);  // of pieces 2, 3: rebuilds 2, and then 1
	CHECK(assembly.missing_count == 1);
	CHECK(assembly.add_piece(piece(4)) == Put::stored);
	CHECK(assembly.bytes == value);
}

// What to ask for next: the missing pieces within a window from the first missing one, in at most sixteen gaps
TEST(pieces_still_missing_are_found_within_a_window)
{
	PieceAssembly assembly;
	CHECK(gaps(assembly, 2 * piece_bytes).empty());  // nothing has arrived: the whole window is asked for
	CHECK(assembly.find_missing(2 * piece_bytes).first_offset == 0);
	CHECK(assembly.add_piece(piece(0)) == Put::stored);
	CHECK(assembly.add_piece(piece(3)) == Put::stored);
	CHECK(gaps(assembly, 2 * piece_bytes) == (Gaps{ { piece_bytes, 2 * piece_bytes } }));
	CHECK(assembly.find_missing(2 * piece_bytes).first_offset == piece_bytes);
	CHECK(gaps(assembly, 1) == (Gaps{ { piece_bytes, piece_bytes } }));  // a window ends with the piece it ends in
	CHECK(gaps(assembly, 4 * piece_bytes) ==
		(Gaps{ { piece_bytes, 2 * piece_bytes }, { 4 * piece_bytes, piece_bytes } }));
	CHECK(gaps(assembly, 100 * piece_bytes) == gaps(assembly, 4 * piece_bytes));
	for (uint32_t k : { 1u, 2u, 4u })
		CHECK(assembly.add_piece(piece(k)) == Put::stored);
	CHECK(gaps(assembly, 2 * piece_bytes).empty());  // none is missing

	const std::vector<char> large_value = value_of(40 * piece_bytes);
	PieceAssembly every_other;
	for (uint32_t k = 1; k < 40; k += 2)
		CHECK(every_other.add_piece(make_piece(name, large_value, k * piece_bytes)) == Put::stored);
	const Gaps found = gaps(every_other, 40 * piece_bytes);
	CHECK(found.size() == 16);
	CHECK(found.front() == (Gap{ 0, piece_bytes }));
	CHECK(found.back() == (Gap{ 30 * piece_bytes, piece_bytes }));
}

// Whether the first half of a window has arrived, whatever arrived of the second. Never true of the value's last
// window, because nothing follows it
TEST(pieces_tell_when_half_a_window_has_arrived)
{
	const std::vector<char> large_value = value_of(20 * piece_bytes);
	PieceAssembly assembly;
	const auto add = [&](uint32_t k) {
		CHECK(assembly.add_piece(make_piece(name, large_value, k * piece_bytes)) == Put::stored);
	};
	add(0);
	add(1);
	add(4);
	CHECK(assembly.has_first_half_of_window(0, 4 * piece_bytes));
	CHECK(!assembly.has_first_half_of_window(0, 6 * piece_bytes));
	CHECK(!assembly.has_first_half_of_window(0, 5 * piece_bytes));  // of an odd number, the larger half
	add(2);
	CHECK(assembly.has_first_half_of_window(0, 6 * piece_bytes));
	CHECK(assembly.has_first_half_of_window(0, 5 * piece_bytes));
	CHECK(!assembly.has_first_half_of_window(3 * piece_bytes, 4 * piece_bytes));
	add(3);
	CHECK(assembly.has_first_half_of_window(3 * piece_bytes, 4 * piece_bytes));
	for (uint32_t k = 5; k < 20; k++)
		add(k);
	CHECK(assembly.has_first_half_of_window(12 * piece_bytes, 7 * piece_bytes));
	CHECK(!assembly.has_first_half_of_window(12 * piece_bytes, 8 * piece_bytes));  // the last window
	CHECK(!assembly.has_first_half_of_window(30 * piece_bytes, 4 * piece_bytes));  // past the end
}

// A piece of another total size starts the value over: the pieces before it are dropped, and the kept parity with them
TEST(pieces_of_another_total_size_start_the_value_over)
{
	PieceAssembly assembly;
	CHECK(assembly.add_piece(piece(0)) == Put::stored);
	CHECK(assembly.add_piece(parity(1, 3)) == Put::parity_kept);
	const std::vector<char> shorter = value_of(2 * piece_bytes);
	CHECK(assembly.add_piece(make_piece(name, shorter, piece_bytes)) == Put::stored);
	CHECK(assembly.total_bytes == 2 * piece_bytes);
	CHECK(assembly.missing_count == 1);
	CHECK(!assembly.kept_parity);
	CHECK(assembly.add_piece(make_piece(name, shorter, 0)) == Put::stored);
	CHECK(assembly.bytes == shorter);
}

// A piece is valid at a piece boundary, within the value, and as long as the piece there
TEST(pieces_that_are_malformed_are_rejected)
{
	CHECK(PieceAssembly::is_valid(piece(0)));
	CHECK(PieceAssembly::is_valid(piece(4)));
	CHECK(PieceAssembly::is_valid(parity(1, 4)));
	CHECK(PieceAssembly::is_valid(make_piece(name, {}, 0)));
	Piece off_boundary = piece(1);
	off_boundary.offset += 1;
	CHECK(!PieceAssembly::is_valid(off_boundary));
	Piece past_end = piece(4);
	past_end.offset = 5 * piece_bytes;
	CHECK(!PieceAssembly::is_valid(past_end));
	Piece cut_short = piece(1);
	cut_short.bytes.pop_back();
	CHECK(!PieceAssembly::is_valid(cut_short));
	Piece too_many_pieces = parity(1, 4);
	too_many_pieces.parity_count = 5;  // it would cover a piece past the last
	CHECK(!PieceAssembly::is_valid(too_many_pieces));
}
