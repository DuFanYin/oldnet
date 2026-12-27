// Reassembly of bytes that arrive in pieces: which pieces have arrived, and one parity kept until all but one piece of
// its run has arrived. It knows nothing of what the bytes are or of whom they are asked: whoever takes pieces of
// something has one.
#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "protocol/transport/datagram.h"

namespace protocol {

struct Assembly {
	uint32_t total = 0;
	std::vector<char> bytes;
	std::vector<bool> have;
	uint32_t missing = 0;
	// The latest parity that arrived with more than one piece of its run missing (some may still be in flight):
	// once all but one have arrived, that one is rebuilt from it.
	std::optional<Piece> parity;

	// Whether a piece is well-formed: at a piece boundary, within the value, and of a piece's length there (a
	// parity: parity_fits).
	static bool fits(const Piece &p)
	{
		return p.off % piece_bytes == 0 && !(p.total > 0 && p.off >= p.total) && (p.parity ? parity_fits(p) : p.bytes.size() == piece_len(p.total, p.off));
	}
	bool whole() const { return !have.empty() && missing == 0; }

	// What to ask next: within `window` bytes from the first missing piece (off: its offset), the runs of missing
	// pieces as (offset, length), 16 at most. Pieces that arrived after a lost one are not asked for again. Empty
	// when no piece has arrived yet (the window is then asked whole) or none is missing.
	std::vector<std::pair<uint32_t, uint32_t>> gaps(uint32_t window, uint32_t &off) const
	{
		std::vector<std::pair<uint32_t, uint32_t>> out;
		size_t k = (size_t)(std::find(have.begin(), have.end(), false) - have.begin());
		off = (uint32_t)k * piece_bytes;
		const size_t end = std::min(have.size(), ((size_t)off + window + piece_bytes - 1) / piece_bytes);
		while (k < end && out.size() < 16) {
			size_t e = k;
			while (e < end && !have[e])
				e++;
			out.emplace_back((uint32_t)k * piece_bytes, (uint32_t)(e - k) * piece_bytes);
			for (k = e; k < end && have[k]; k++) {
			}
		}
		return out;
	}
	// The missing pieces of the kept parity's run, as (offset, length) runs (empty: no parity kept).
	std::vector<std::pair<uint32_t, uint32_t>> parity_gaps() const
	{
		std::vector<std::pair<uint32_t, uint32_t>> out;
		if (!parity)
			return out;
		for (size_t k = parity->off / piece_bytes, end = k + parity->parity; k < end; k++)
			if (!have[k]) {
				if (!out.empty() && out.back().first + out.back().second == k * piece_bytes)
					out.back().second += piece_bytes;
				else
					out.emplace_back((uint32_t)k * piece_bytes, piece_bytes);
			}
		return out;
	}
	// Whether the first half of the window asked, (off, len), has arrived: the rest and as much again is then asked
	// at once, and what is in flight is not sent again. last_once: false for the value's last window, which is not
	// asked again at the half. A window past the end (asked before the value restarted shorter) is clamped to
	// nothing.
	bool half_come(uint32_t off, uint32_t len, bool last_once) const
	{
		const uint32_t pieces = (uint32_t)have.size(), from = std::min(pieces, off / piece_bytes);
		const uint32_t to = std::min<uint32_t>(pieces, (uint32_t)(((uint64_t)off + len + piece_bytes - 1) / piece_bytes));
		return !(last_once && to >= pieces) &&
		       std::all_of(have.begin() + from, have.begin() + std::max(from, from + (to - std::min(from, to) + 1) / 2), [](bool h) { return h; });
	}

	// What put() did with a well-formed piece. nothing: it was already there, or it is a parity of a run with none
	// missing. parity_kept: a parity of a run with more than one missing. placed: a piece stored, and with it any
	// piece the kept parity could then rebuild.
	enum class Put : uint8_t { nothing, parity_kept, placed };
	// Requires fits(p). A piece whose `total` differs from the assembly's restarts it: the piece is of what is
	// asked now.
	Put put(const Piece &p)
	{
		const uint32_t pieces = pieces_of(p.total);
		if (have.empty() || total != p.total)
			*this = Assembly{ p.total, std::vector<char>(p.total), std::vector<bool>(pieces), pieces, std::nullopt };
		// how many pieces of a parity's run are missing; k: the last of them
		auto missing_of = [&](const Piece &of, uint32_t &k) {
			uint32_t m = 0;
			for (uint32_t i = of.off / piece_bytes, end = i + of.parity; i < end; i++)
				if (!have[i]) {
					m++;
					k = i;
				}
			return m;
		};
		uint32_t k = p.off / piece_bytes;
		std::vector<char> made;
		const std::vector<char> *from = &p.bytes;
		if (p.parity) {
			const uint32_t m = missing_of(p, k);
			if (m == 0)
				return Put::nothing;
			if (m > 1) {
				parity = p;
				return Put::parity_kept;
			}
			made = restored(p, bytes, k);
			from = &made;
		} else if (have[k])
			return Put::nothing;
		// store the piece; if the kept parity's run then lacks exactly one piece, rebuild that one and store it
		// too
		for (;;) {
			std::copy(from->begin(), from->end(), bytes.begin() + (size_t)k * piece_bytes);
			have[k] = true;
			missing--;
			if (!parity || missing_of(*parity, k) > 1)
				break;
			const Piece kept = std::move(*parity);
			parity.reset();
			if (have[k])	// none of its run is missing
				break;
			made = restored(kept, bytes, k);
			from = &made;
		}
		return Put::placed;
	}
};

}	// namespace protocol
