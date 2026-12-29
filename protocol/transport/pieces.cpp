#include "protocol/transport/pieces.h"

#include <algorithm>

#include "common/expect.h"

namespace protocol {

// ---- the pieces of a value

std::vector<uint32_t> asked_piece_offsets(const Ask &ask, uint32_t total, uint32_t window)
{
	std::vector<uint32_t> offsets;
	uint32_t offset = ask.offset - ask.offset % piece_bytes;
	if (total > 0 && offset >= total)
		offset = 0;
	const uint32_t end = common::narrow<uint32_t>(
		std::min<uint64_t>(total, static_cast<uint64_t>(offset) + (ask.length ? ask.length : window)));
	do {
		offsets.push_back(offset);
		offset += std::min(piece_bytes, total - offset);
	} while (offset < end);
	return offsets;
}

std::vector<Piece> asked_pieces(const Ask &ask, const std::vector<char> &bytes, uint32_t window)
{
	std::vector<Piece> pieces;
	for (uint32_t offset : asked_piece_offsets(ask, common::narrow<uint32_t>(bytes.size()), window))
		pieces.push_back(make_piece(ask.name, bytes, offset));
	return pieces;
}

Piece make_piece(const ValueName &name, const std::vector<char> &bytes, uint32_t offset)
{
	const uint32_t total = common::narrow<uint32_t>(bytes.size());
	const auto begin = bytes.begin() + std::min(offset, total);
	return { .name = name,
		.offset = offset,
		.total_bytes = total,
		.bytes = std::vector<char>(begin, begin + piece_length(total, offset)) };
}

// Xors into `sum` the piece at `offset` of a value of `total` bytes.
static void xor_piece(std::vector<char> &sum, const std::vector<char> &bytes, uint32_t total, uint32_t offset)
{
	char *to = sum.data();
	const char *from = bytes.data() + offset;
	const uint32_t length = piece_length(total, offset);
	for (uint32_t k = 0; k < length; k++)
		to[k] ^= from[k];
}

Piece make_parity(const ValueName &name, const std::vector<char> &bytes, uint32_t offset, uint32_t count)
{
	const uint32_t total = common::narrow<uint32_t>(bytes.size());
	common::expect(count >= 1 && offset % piece_bytes == 0 &&
		static_cast<uint64_t>(offset) + (count - 1) * piece_bytes < total);
	Piece parity{ .name = name,
		.offset = offset,
		.total_bytes = total,
		.bytes = std::vector<char>(piece_length(total, offset)),
		.parity_count = common::narrow<uint8_t>(count) };
	for (uint32_t k = 0; k < count; k++)
		xor_piece(parity.bytes, bytes, total, offset + k * piece_bytes);
	return parity;
}

bool is_valid_parity(const Piece &parity)
{
	const bool is_at_boundary = parity.offset % piece_bytes == 0;
	const bool is_within_value =
		parity.offset / piece_bytes + parity.parity_count <= count_pieces(parity.total_bytes);
	return parity.parity_count > 0 && is_at_boundary && is_within_value &&
		parity.bytes.size() == piece_length(parity.total_bytes, parity.offset);
}

std::vector<char> rebuild_piece(const Piece &parity, const std::vector<char> &bytes, uint32_t index)
{
	std::vector<char> piece = parity.bytes;
	const uint32_t first = parity.offset / piece_bytes;
	for (uint32_t other = first; other < first + parity.parity_count; other++)
		if (other != index)
			xor_piece(piece, bytes, parity.total_bytes, other * piece_bytes);
	piece.resize(piece_length(parity.total_bytes, index * piece_bytes));
	return piece;
}

// ---- what arrives

bool PieceAssembly::is_valid(const Piece &piece)
{
	const bool is_at_boundary = piece.offset % piece_bytes == 0;
	const bool is_past_end = piece.total_bytes > 0 && piece.offset >= piece.total_bytes;
	if (!is_at_boundary || is_past_end)
		return false;
	return piece.parity_count ? is_valid_parity(piece)
				  : piece.bytes.size() == piece_length(piece.total_bytes, piece.offset);
}

PieceAssembly::PieceAssembly(uint32_t total_bytes)
	: total_bytes_(total_bytes),
	  bytes_(total_bytes),
	  arrived_(count_pieces(total_bytes)),
	  missing_count_(count_pieces(total_bytes))
{
}

PieceAssembly::AddResult PieceAssembly::add_piece(const Piece &piece)
{
	common::expect(is_valid(piece));
	if (arrived_.empty() || total_bytes_ != piece.total_bytes) {
		*this = PieceAssembly(piece.total_bytes);
	}
	if (piece.parity_count)
		return add_parity(piece);
	const uint32_t index = piece.offset / piece_bytes;
	if (arrived_[index])
		return AddResult::nothing;
	put_piece(index, piece.bytes);
	apply_kept_parity();
	return AddResult::added;
}

PieceAssembly::AddResult PieceAssembly::add_parity(const Piece &parity)
{
	const MissingInGroup missing = missing_in_group(parity);
	if (missing.count == 0)
		return AddResult::nothing;
	if (missing.count > 1) {
		kept_parity_ = parity;
		return AddResult::parity_kept;
	}
	put_piece(missing.last, rebuild_piece(parity, bytes_, missing.last));
	apply_kept_parity();
	return AddResult::added;
}

void PieceAssembly::put_piece(uint32_t index, const std::vector<char> &piece)
{
	std::copy(piece.begin(), piece.end(), bytes_.begin() + static_cast<ptrdiff_t>(index) * piece_bytes);
	arrived_[index] = true;
	missing_count_--;
}

void PieceAssembly::apply_kept_parity()
{
	if (!kept_parity_)
		return;
	const MissingInGroup missing = missing_in_group(*kept_parity_);
	if (missing.count > 1)
		return;
	const Piece parity = std::move(*kept_parity_);
	kept_parity_.reset();
	if (missing.count == 1)
		put_piece(missing.last, rebuild_piece(parity, bytes_, missing.last));
}

PieceAssembly::MissingInGroup PieceAssembly::missing_in_group(const Piece &parity) const
{
	MissingInGroup missing;
	const uint32_t first = parity.offset / piece_bytes;
	for (uint32_t index = first; index < first + parity.parity_count; index++)
		if (!arrived_[index]) {
			missing.count++;
			missing.last = index;
		}
	return missing;
}

// ---- what is still to be asked for

// Adds one more missing piece, past those in the ranges so far: it extends the last range or begins a new one.
static void append_missing_piece(std::vector<ByteRange> &ranges, size_t index)
{
	const size_t offset = index * piece_bytes;
	if (!ranges.empty() && ranges.back().offset + ranges.back().size == offset)
		ranges.back().size += piece_bytes;
	else
		ranges.push_back({ .offset = offset, .size = piece_bytes });
}

PieceAssembly::MissingPieces PieceAssembly::find_missing(uint32_t window) const
{
	const size_t first = static_cast<size_t>(std::find(arrived_.begin(), arrived_.end(), false) - arrived_.begin());
	MissingPieces found{ .first_offset = common::narrow<uint32_t>(first) * piece_bytes, .ranges = {} };
	const size_t end = std::min(
		arrived_.size(), (static_cast<size_t>(found.first_offset) + window + piece_bytes - 1) / piece_bytes);
	for (size_t index = first; index < end; index++) {
		if (!arrived_[index])
			append_missing_piece(found.ranges, index);
		else if (found.ranges.size() == max_missing_ranges)
			break;  // the last range allowed has ended
	}
	return found;
}

std::vector<ByteRange> PieceAssembly::find_missing_in_parity_group() const
{
	std::vector<ByteRange> missing_pieces;
	if (!kept_parity_)
		return missing_pieces;
	const size_t first = kept_parity_->offset / piece_bytes;
	for (size_t index = first; index < first + kept_parity_->parity_count; index++)
		if (!arrived_[index])
			append_missing_piece(missing_pieces, index);
	return missing_pieces;
}

bool PieceAssembly::has_first_half_of_window(uint32_t offset, uint32_t length) const
{
	const uint32_t pieces = common::narrow<uint32_t>(arrived_.size());
	const uint32_t first = std::min(pieces, offset / piece_bytes);
	const uint32_t end = common::narrow<uint32_t>(
		std::min<uint64_t>(pieces, (static_cast<uint64_t>(offset) + length + piece_bytes - 1) / piece_bytes));
	if (end >= pieces)
		return false;  // the value's last window, or one past its end
	const uint32_t half = (end - std::min(first, end) + 1) / 2;
	return std::all_of(arrived_.begin() + first, arrived_.begin() + first + half,
		[](bool has_arrived) { return has_arrived; });
}

}  // namespace protocol
