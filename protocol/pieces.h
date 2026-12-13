// A value larger than a datagram goes in pieces (MsgHeader::part), each a datagram of one IP packet with the
// value's header, pushed and pulled alike; the receiver puts them together. A piece lost loses that piece
// alone: whoever needs the value pulls the pieces it lacks (R4). Pieces of a value other than the last are of
// one size, Settings::datagram_max, the same on every node; and a value's name decides its bits, so the pieces
// of one value from several nodes make it alike. A checkpoint goes in pieces too; its pieces are put together of
// one node's copy (checkpoints.cpp).
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/msg.h"

// m alone if its data is at most max bytes; else its pieces of max bytes, the last of the rest (none: more than
// 65535 pieces). With w (WANT_THESE): those of its pieces that w wants.
std::vector<Msg> pieces_of(Msg &&m, size_t max, const Want *w = nullptr);
// how many pieces a value of `bytes` goes in
inline size_t pieces_in(size_t bytes, size_t max)
{
	return bytes <= max ? 1 : (bytes + max - 1) / max;
}

// a value coming in pieces, as far as they came
struct Coming {
	std::vector<std::vector<char>> got;	// by index (empty: not yet; a piece is never empty)
	int missing = 0;
	size_t bytes = 0;
	uint64_t last = 0;			// when a piece of it last came
	uint64_t until = 0;			// a piece said the rest would have left its sender's link up by then
	std::map<int, int> from;		// the nodes its pieces came from (they have it): the highest index of
						// those that came from each
	enum Took {
		NEW,		// a piece it lacked
		WHOLE,		// ... its last missing one: whole() is the value's data
		AGAIN,		// one it had
		WRONG,		// one that does not fit: of another count, beyond it, or not of max bytes but the last
	};
	// a piece (part != 0) of a value in pieces of max bytes, from node src
	Took add(uint64_t now, int src, const Msg &piece, size_t max);
	std::vector<char> whole() const;
	// A missing piece is lost when every node its pieces came from has passed it (a piece after it came from each):
	// a node sends a value's pieces in order (all of them, or those it was asked for: all that were missing, or
	// all that were lost, so a piece missing still before one of them was among them), and one node's datagrams to
	// another keep their order on the way; a node that has not passed it may still send it. The other missing
	// pieces may be on their way still: they are taken for lost only once nothing came for a while (R4).
	int passed() const;	// the pieces before this index every node has passed (-1: none came)
	bool lost(int i) const { return i >= 0 && i < passed() && got[i].empty(); }
	int lost() const;	// how many
	// its missing pieces (only those lost, when lost_only), wanted (WANT_THESE)
	Want want(const Name &n, bool lost_only = false) const;
};
