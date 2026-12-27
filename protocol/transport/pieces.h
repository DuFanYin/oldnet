// A value in pieces: how it is cut, how the parity of a group of consecutive pieces is made, and how the pieces are put
// together again as they arrive (PieceAssembly).
#pragma once
#include <cstdint>
#include <optional>
#include <vector>

#include "protocol/transport/datagram.h"

namespace protocol {

// The offsets of the pieces an ask covers in a value of `total` bytes, at least one. They begin at the ask's offset,
// rounded down to a piece boundary, and cover its length (0: `window` bytes). An offset past the value's end counts as
// 0.
std::vector<uint32_t> asked_piece_offsets(const Ask &ask, uint32_t total, uint32_t window);
std::vector<Piece> asked_pieces(const Ask &ask, const std::vector<char> &bytes, uint32_t window);
Piece make_piece(const ValueName &name, const std::vector<char> &bytes, uint32_t offset);
// The parity of `count` pieces from `offset` on. Requires that offset is a piece boundary and that all of them are
// within the value.
Piece make_parity(const ValueName &name, const std::vector<char> &bytes, uint32_t offset, uint32_t count);
// Whether a parity is well-formed: it begins at a piece boundary, every piece it covers is within the value, and it is
// as long as the first of them.
bool is_valid_parity(const Piece &parity);
// Rebuilds a piece of a parity's group from the parity and the others. index: the piece's index in the value. bytes:
// what has arrived of the value, zeros elsewhere. The result is right only if no other piece of the group is missing.
std::vector<char> rebuild_piece(const Piece &parity, const std::vector<char> &bytes, uint32_t index);

// Puts together one value that arrives in pieces. It does not know what the bytes are or who was asked for them.
struct PieceAssembly {
	uint32_t total_bytes = 0;
	std::vector<char> bytes;
	std::vector<bool> arrived;  // by piece index
	uint32_t missing_count = 0;
	// The latest parity that arrived while more than one piece of its group was missing. Once only one is missing,
	// that one is rebuilt from it.
	std::optional<Piece> kept_parity;

	// Whether a piece is well-formed: at a piece boundary, within the value, and as long as the piece there. For a
	// parity: is_valid_parity.
	static bool is_valid(const Piece &piece);

	// What add_piece did. nothing: the piece was there already, or no piece of the parity's group is missing.
	// parity_kept: more than one piece of the parity's group is missing. stored: a piece was stored, and with it
	// any piece that a parity could then rebuild.
	enum class AddResult : uint8_t { nothing, parity_kept, stored };
	// Requires is_valid(piece). If the piece's total_bytes differs from the assembly's, the assembly starts over:
	// the piece belongs to what is asked for now.
	AddResult add_piece(const Piece &piece);

	// Consecutive missing pieces: where the first begins, and the bytes of all of them, each counted as a full
	// piece.
	struct Gap {
		uint32_t offset = 0;
		uint32_t length = 0;
		bool operator==(const Gap &) const = default;
	};
	// What to ask for next: the missing pieces within `window` bytes from the first of them, in at most 16 gaps.
	// Pieces that arrived after a lost one are not asked for again.
	struct MissingPieces {
		uint32_t first_offset = 0;  // where the first missing piece begins
		// none: no piece has arrived yet (then the whole window is asked for), or none is missing
		std::vector<Gap> gaps;
	};
	MissingPieces find_missing(uint32_t window) const;
	// The missing pieces of kept_parity's group (none: no parity is kept).
	std::vector<Gap> find_missing_in_parity_group() const;
	// Whether the first half of the window (offset, length) has arrived: it is then time to ask for the next one.
	// False for the value's last window, because nothing follows it. False also for a window past the end, which
	// happens when the value started over with a smaller size.
	bool has_first_half_of_window(uint32_t offset, uint32_t length) const;

private:
	struct MissingInGroup {
		uint32_t count = 0;
		uint32_t last = 0;  // index of the last one missing (if count > 0)
	};
	MissingInGroup missing_in_group(const Piece &parity) const;
	AddResult add_parity(const Piece &parity);
	void store_piece(uint32_t index, const std::vector<char> &piece);
	void apply_kept_parity();
};

}  // namespace protocol
