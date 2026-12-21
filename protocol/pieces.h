// A value larger than a datagram goes in pieces (MsgHeader::part), each a datagram of one IP packet with the
// value's header, pushed and pulled alike; the receiver puts them together. A piece lost loses that piece
// alone: whoever needs the value pulls the pieces it lacks (Pull), unless its parity came (parity_bytes: after the pieces,
// where a value in pieces goes from one node alone), which puts any one piece missing together. A value of one
// datagram has no parity (docs/protocol.md, Parity): sent again, it would be saved only from a loss independent of the
// first's, and it would double what a node takes in; its loss shows by what its sender sends after it. Pieces of a
// value other than the last are of one size, Link::piece_max, the same on every node; and a value's name decides
// its bits, so the pieces of one value from several nodes make it alike. A checkpoint goes in pieces too; its pieces
// are put together of one node's copy (node_kv_cache.cpp).
#pragma once
#include <algorithm>
#include <cstdint>
#include <deque>
#include <utility>
#include <vector>

#include <memory>

#include "protocol/msg.h"

namespace protocol {

// A value's bytes, shared and not changed once made: kept by the node's store, and by the link up while datagrams of them
// wait to go (Uplink), so that what waits to be sent costs no copy
using Bytes = std::shared_ptr<const std::vector<char>>;
inline Bytes bytes_of(std::vector<char> &&d)
{
	return std::make_shared<const std::vector<char>>(std::move(d));
}

// the pieces of a message of header h and `data` (more than max bytes; none: at most max, or more than 65535 pieces),
// of max bytes, the last of the rest; with w (PullMode::these), those of its pieces that w wants. Only the bytes of
// those taken are copied (a checkpoint or a KV cache given a window at a time is not copied whole for each)
std::vector<Msg> pieces_of(const MsgHeader &h, const std::vector<char> &data, size_t max, const PullItem *w = nullptr);
// The index of a value's parity piece (MsgHeader::part's low half; a value has at most 0xffff pieces, the last
// 0xfffe).
constexpr uint32_t parity_index = 0xffff;
// The parity of a value of `data` in pieces of max bytes (more than one): the bytes of one more piece (index
// parity_index), its pieces' bytes XORed, each padded with zeros to max, then the last piece's size (two bytes,
// little-endian): max + 2 bytes. With it, every piece but one puts the one missing together (IncomingValue::add), the
// last piece with its size. A value of one datagram has none.
std::vector<char> parity_bytes(const std::vector<char> &data, size_t max);
// how many pieces a value of `bytes` goes in
inline size_t pieces_in(size_t bytes, size_t max)
{
	return bytes <= max ? 1 : (bytes + max - 1) / max;
}

// A value's datagrams, its pieces and its parity, described, not made: what a NodeNetwork sends as they are
// (NodeNetwork::pieces_to; the runtime, its bytes read in place) or makes (msgs). The header each copies (its part
// set: 0 for a value of one datagram, else count << 16 | index; the first piece of a value in pieces says in_turn_flag when
// in_turn), the value's bytes (alive while the run is), and which of its datagrams: those of index first to last - 1
// (a value of one datagram: index 0, the value whole), of them those w wants when given, then, of a value in pieces,
// its parity when with_parity (`parity`, parity_bytes'; a value of one datagram has none).
struct PieceRun {
	MsgHeader h{};
	Bytes data;
	size_t max = 1;
	int first = 0, last = 0x10000;
	const PullItem *w = nullptr;
	bool in_turn = false;
	uint64_t in_turn_ms = 0;
	bool with_parity = false;
	Bytes parity;

	// all of a value of header h and bytes d, in pieces of max bytes
	static PieceRun of(const MsgHeader &h, Bytes d, size_t max)
	{
		PieceRun r;
		r.h = h;
		r.data = std::move(d);
		r.max = std::max<size_t>(max, 1);
		return r;
	}
	// the datagrams the value goes in (pieces_of's): 1 when it fits one, 0 when more than 0xffff pieces
	int count() const
	{
		const size_t n = pieces_in(data->size(), max);
		return n > 0xffff ? 0 : (int)n;
	}
	// each datagram of the run, in order: f(its header, its bytes, how many)
	template <class F> void each(F &&f) const
	{
		const int n = count();
		if (n == 0)
			return;
		if (n == 1) {
			MsgHeader g = h;
			g.part = 0;
			if (first <= 0 && last > 0)
				f(g, data->data(), data->size());
			return;
		}
		for (int i = std::max(first, w ? (int)w->first : 0); i < std::min(last, n); i++) {
			if (w && !w->wants(i))
				continue;
			MsgHeader g = h;
			g.part = (uint32_t)n << 16 | (uint32_t)i;
			if (i == 0 && in_turn) {
				ValueHeader v = value_header(g);
				v.in_turn_ms = (int64_t)std::min<uint64_t>(in_turn_ms, INT32_MAX);
				encode(g, v);
			}
			const size_t a = (size_t)i * max;
			f(g, data->data() + a, std::min(data->size() - a, max));
		}
		if (with_parity) {
			MsgHeader g = h;
			g.part = (uint32_t)n << 16 | parity_index;
			f(g, parity->data(), parity->size());
		}
	}
	// the run's datagrams, made
	std::vector<Msg> msgs() const;
};

// A value coming in pieces, as far as they came: its bytes in one buffer from its first piece on, each piece copied
// into its place as it comes (piece i at i x max: every piece but the last is of max bytes), and which came (a bit
// each); whole, the buffer is the value
struct IncomingValue {
	int count = 0;				// its pieces (0: none came, nor was it begun: burst)
	std::vector<uint64_t> have;		// by index, a bit: it came (or was put together)
	std::vector<char> buf;			// count x max bytes (made at its first piece)
	size_t last_bytes = 0;			// the last piece's, once it is here
	bool has(int i) const { return have[(size_t)i >> 6] >> (i & 63) & 1; }
	std::vector<char> parity;		// its parity (parity_bytes), once it came while pieces were missing
	int remaining = 0;
	size_t bytes = 0;
	uint64_t last = 0;			// when a piece of it last came
	uint64_t until = 0;			// a piece said all of it would have left its sender's link up by then
	std::vector<std::pair<int, int>> from;	// the nodes its pieces came from (they have it; one or two), by node: the
						// highest index of those that came from each (its parity: the count, as it
						// comes after the last)
	bool came_from(int x) const;
	enum class PieceOutcome {
		added,		// a piece it lacked
		whole,		// ... its last missing one: whole() is the value's data
		again,		// one it had
		wrong,		// one that does not fit: of another count, beyond it, or not of max bytes but the last
	};
	// a piece (part != 0) of a value in pieces of max bytes, from node src, or its parity: with the parity and every
	// piece but one, that one is put together (WHOLE)
	PieceOutcome add(uint64_t now, int src, const Msg &piece, size_t max);
	// the value's bytes, once WHOLE: taken (the buffer, cut to them)
	std::vector<char> whole();
	// begun, of n pieces, none here (its first piece, or its burst)
	void begin(int n);
	// A piece not here is missing when every node its pieces came from has passed it (a piece after it came from each):
	// a node sends a value's pieces in order (all of them, or those it was asked for: all that were not here, or
	// all that were missing, so a piece not here still before one of them was among them), and one node's datagrams to
	// another keep their order on the way; a node that has not passed it may still send it. The other pieces not here
	// may be in flight still: they are taken for missing only once nothing came for a while (Pull).
	int passed() const { return passed_; }	// the pieces before this index every node has passed (-1: none came)
	bool missing(int i) const { return i >= 0 && i < passed() && !has(i); }
	int n_missing() const;	// how many
	// its pieces not here (only those missing, when missing_only), wanted (PullMode::these): from the first of them, span
	// pieces at most (these_span_most: the rest at a later pull)
	PullItem want(const ValueName &n, bool missing_only, size_t span) const;

	// In flight: a checkpoint's or a KV cache's pieces come at the taker's pace (node_kv_cache.cpp): its giver sends the
	// first few unasked (the burst), the taker asks the rest a window at a time, in order, the way they come (a shard's
	// range, whose pieces the taker knows, it asks from the first: burst of none, Receiving::expect). A
	// piece asked and not come is missing once one asked after it came: the giver sends what it is asked in the order
	// asked, and a path keeps the order.
	struct BulkPull {
		std::vector<uint32_t> round;	// by index: the ask it is waited for from (0: not waited for)
		std::vector<uint8_t> asks;	// by index: how many times it was asked (the burst as one)
		std::deque<std::pair<uint32_t, int>> order;	// (ask, index) of those asked, in the order asked
		std::vector<int> again;		// known missing: asked again first
		uint32_t rounds = 0;		// asks so far, the burst the first (0: none yet)
		int next = 0;			// the first piece never asked
		int waiting = 0;		// asked and not come, not known missing
		uint64_t t = 0;			// when it last asked
		uint64_t came_t = 0;		// when a piece it lacked last came
		uint64_t since = 0;		// since when it waits for its giver, nothing come (the last piece that came,
						// or an ask with none waited for, none lost unasked again)
		bool all_missing = false;		// all it waited for taken for missing, none come since
		uint32_t timed = 0;		// the ask whose first piece times a trip (0: none), ...
		uint64_t timed_t = 0;		// ... made then
		int via = -1;			// the way its last piece came: the node that passed it on (-1: straight)
		uint64_t told = 0;		// its giver said those asked wait on its link up: until then (and missing_timeout_ms)
	} asked;
	// the burst: the first b of its `pieces` pieces, waited for as if asked
	void burst(int pieces, int b, uint64_t now);
	// piece i came, one it lacked: those asked before it and not come are missing, when it was asked once (asked again,
	// it may answer either ask). Returns how long after it was asked the first piece of the ask being timed came
	// (0: not that one)
	uint64_t came(int i, uint64_t now);
	// nothing came for a while: every piece asked and not come is missing
	void all_missing();
	// how many are still to be asked: those missing and those never asked, not come
	int to_ask() const;
	// up to k pieces to ask now, those missing first (how many: asked_again), then the next never asked, in order, within
	// span pieces of the first (these_span_most): asked (a new ask) and wanted (PullMode::these, its bitmap from the first
	// of them); none: count 0
	PullItem ask(const ValueName &n, int k, uint64_t now, int &asked_again, size_t span);

private:
	int passed_ = -1;	// passed(): the least of from's, kept as they change
	int unasked_ = 0;	// the pieces from asked.next on not here: to_ask()'s never asked, kept as they come and are
				// asked, not counted at each ask (a value of p pieces would cost p squared to take)
};

}	// namespace protocol
