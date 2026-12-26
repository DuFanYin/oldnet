// Bytes that come in pieces, put together: which pieces are there, and a parity kept until all but one of its run came.
// It knows nothing of what the bytes are, nor of whom they are asked: whoever takes pieces of something has one.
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
	// a parity that came with more than one of its pieces missing (some may be on their way still), the latest: once
	// all but one of them came, that one is made of it
	std::optional<Piece> parity;

	// a piece is one of bytes in pieces: at a piece's place, of a piece's length (a parity: of a run that fits)
	static bool fits(const Piece &p)
	{
		return p.off % piece_bytes == 0 && !(p.total > 0 && p.off >= p.total) && (p.parity ? parity_fits(p) : p.bytes.size() == piece_len(p.total, p.off));
	}
	bool whole() const { return !have.empty() && missing == 0; }

	// What is asked next of it, a window's bytes from the first piece missing (off: where that is): of the window, the
	// pieces missing only, each run of them (those that came after a lost one stay), 16 runs at most. None of it
	// here yet, or nothing missing in the window: none (the window is asked whole)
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
	// the pieces missing of the run of the parity kept, each run of them (none kept: none)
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
	// the window asked (off, len) came half: the rest and as much again is asked at once, what is on its way is not
	// given again. (last_once: the last window of the bytes is asked on at no half. A window past the bytes' end, asked
	// of bytes that then began anew shorter: none of it is to come)
	bool half_come(uint32_t off, uint32_t len, bool last_once) const
	{
		const uint32_t pieces = (uint32_t)have.size(), from = std::min(pieces, off / piece_bytes);
		const uint32_t to = std::min<uint32_t>(pieces, (uint32_t)(((uint64_t)off + len + piece_bytes - 1) / piece_bytes));
		return !(last_once && to >= pieces) &&
		       std::all_of(have.begin() + from, have.begin() + std::max(from, from + (to - std::min(from, to) + 1) / 2), [](bool h) { return h; });
	}

	// What a piece that fits brought: nothing (held already; a parity of a run none of which is missing); a parity
	// kept, more than one of its run missing; or a piece put in its place, and with it what the parity kept made
	enum class Put : uint8_t { nothing, parity_kept, placed };
	// (bytes of another length than the piece says begin anew: the piece is of what is asked now)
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
		for (;;) {	// the piece; and with it, what the parity kept is all but one of: that one too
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
