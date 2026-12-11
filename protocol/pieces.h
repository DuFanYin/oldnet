// A message larger than a datagram may be, multicast: it goes in pieces (MsgHeader::part), each a datagram of its
// own with the message's header, and the receiver puts them together. A piece lost loses the message, as a lost
// datagram does: whoever needs it pulls it by name. Pieces of a message other than the last are of one size.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

#include "protocol/wire.h"

// m alone if its data is at most max bytes; else its pieces of max bytes, the last of the rest (none: more than
// 65535 pieces)
std::vector<Msg> pieces_of(Msg &&m, size_t max);

struct Pieces {
	// a message's pieces wait this long for the rest: longer than a megabyte takes on the slowest link run
	// (10 Mbit: 0.8 s), far longer than a partial sum is waited for before it is pulled (partial_timeout_ms)
	static constexpr uint64_t KEEP_NS = 1000000000;
	static constexpr size_t BUDGET = 16u << 20;	// bytes of pieces waiting, at most: the oldest message's go first

	// a piece; the message when it was its last missing one (part 0: the message as it is)
	std::optional<Msg> add(uint64_t now, Msg &&piece);
	size_t bytes() const { return held; }
	size_t messages() const { return waiting.size(); }

	uint64_t whole = 0, given_up = 0, wrong = 0;	// messages put together; waited for in vain; pieces that do not fit

private:
	using Key = std::tuple<int32_t, uint16_t, uint32_t, uint64_t, uint32_t, int32_t, uint16_t>;	// src, type,
						// request, attempt, step, to, flags
	struct Waiting {
		MsgHeader h;				// the first piece's
		std::vector<std::vector<char>> got;	// by index (empty: not yet)
		int missing = 0;
		size_t bytes = 0;
		uint64_t since = 0;
	};
	std::map<Key, Waiting> waiting;
	size_t held = 0;

	void drop(std::map<Key, Waiting>::iterator it);
};
