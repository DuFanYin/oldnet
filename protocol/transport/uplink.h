// A node's uplink. The pieces a node sends wait here, not on the link, and leave no faster than the link takes them.
// Everything else a node sends (asks, records, answers) goes out at once and only takes the link's time (occupy_link).
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// It knows pieces and the names of their values, nothing of requests.
//
// There is one queue per priority. In it each asker has one place for each value it asks for. Places leave in the order
// they were taken, so a value leaves whole before one asked for later: its later windows, and pieces of it that were
// lost, leave from its place. While a place has nothing to send, the ones behind it leave.
//
// Invariant: the bytes ahead of a value (what the earlier places of its priority have yet to send) only shrink, except
// that each parity queued among them may add up to one piece. The node reports them to the asker (Answer::bytes_ahead),
// and the asker stays with the node because they shrink.
class Uplink {
public:
	// A value's bytes, shared with whoever holds the value, not copied. A piece is cut from them as it leaves, so
	// they stay alive until their last queued piece has left, even if the node drops the value.
	using Bytes = std::shared_ptr<const std::vector<char>>;

	// link: this node's own. max_parity_group: the most pieces one parity covers (0: no parity is sent).
	// max_value_bytes: the size assumed for a value that is still being read from storage.
	Uplink(const Timing &timing, const Link &link, uint32_t max_parity_group, uint64_t max_value_bytes);

	// A datagram of `bytes` bytes goes to the link at `now`: the link is busy until it has sent it.
	void occupy_link(size_t bytes, uint64_t now)
	{
		link_free_at_ = std::max(link_free_at_, now) + timing_.transmit_time(link_, bytes);
	}
	uint64_t link_free_at() const { return link_free_at_; }  // when the link has sent all it was given

	// ---- what a node is asked for
	// Node `asker` asks for a value that must first be read from storage. The value gets its place now, and its
	// pieces are queued once it is read (enqueue_pieces).
	void reserve_place(int32_t asker, const Ask &ask, uint64_t now);
	// Queues the pieces of the window asked for, at the value's place. asked_at: when the ask arrived. asker_link:
	// the link to the asker.
	//
	// Not queued are pieces that are queued already, and pieces that may still be in flight: they left less than
	// Timing::in_flight_time before asked_at, and the ask does not say that they were lost
	// (Ask::is_for_lost_bytes). An ask with another priority than before moves the place, with its queued pieces,
	// to the end of that priority's queue.
	//
	// Returns the bytes ahead of the value (0: it is next, or a piece asked for is in flight).
	uint32_t enqueue_pieces(
		int32_t asker, const Ask &ask, const Bytes &bytes, uint64_t asked_at, const Link &asker_link);
	// The value will not be sent to `asker` after all. Its place is freed, unless pieces of it are still queued.
	void release_place(int32_t asker, const ValueName &name);

	// The bytes ahead of the value that `asker` asked for (0: it is next). Requires that it has a place.
	uint32_t bytes_ahead_of(int32_t asker, const ValueName &name) const;
	// All the bytes queued at this priority: what a value asked for now would have ahead of it.
	uint32_t queued_bytes(Priority priority) const
	{
		return bytes_ahead_of(line_of(priority), line_of(priority).next_order);
	}
	// Whether a value still being read from storage is ahead of everything queued at this priority.
	bool is_reading_ahead_of_queue(Priority priority) const;

	// ---- what leaves
	// Sends queued pieces, the highest priority first, but only as far ahead of the link as two late wakeups can
	// cost (Timing::max_wakeup_delay). What the link was given cannot be taken back. Given this little, a piece of
	// a higher priority queued a moment later hardly waits, and the retry intervals hold, which assume that next to
	// nothing is queued on the link.
	//
	// is_unreachable(asker): true drops the piece. send(asker, piece): sends it in a datagram and must call
	// occupy_link.
	//
	// A piece that no step waits for is dropped once its asker has not asked for the value for
	// Timing::ask_expires_after. The time runs from the last ask heard, not from the last piece sent. An asker
	// repeats its ask as long as it lacks the value. One that stopped has the value or asks another node, and it
	// relies on this node sending nothing more (Timing::provider_slot_expires_after).
	template <class IsUnreachable, class Send>
	void send_ready_pieces(uint64_t now, IsUnreachable is_unreachable, Send send)
	{
		while (link_free_at_ < now + 2 * timing_.max_wakeup_delay) {
			PriorityLine *const line = first_waiting_line();
			if (!line)
				break;
			const LeavingPiece next = take_first(*line);
			const QueuedPiece &piece = next.piece;
			const bool is_awaited = is_step_line(*line) || is_still_asked(piece, now);
			if (is_unreachable(piece.asker) || !is_awaited) {
				parity_groups_.erase({ piece.asker, piece.name });
				continue;
			}
			if (next.place && max_parity_group_ > 0)
				extend_parity_group(piece, *line, next.key);
			send(piece.asker, cut_piece(piece));
			// send called occupy_link, so link_free_at_ is now when this piece has left.
			record_sent(piece, next.place);
		}
	}
	// When the node should next call send_ready_pieces: Timing::max_wakeup_delay before the link has sent what it
	// was given, so that the link does not run dry even if the call comes that late. 0: nothing is queued, and the
	// node's next tick is soon enough.
	uint64_t next_wakeup_at() const
	{
		const bool is_any_waiting = std::any_of(
			lines_.begin(), lines_.end(), [](const PriorityLine &line) { return !line.queued.empty(); });
		return is_any_waiting ? std::max(link_free_at_, timing_.max_wakeup_delay + 1) - timing_.max_wakeup_delay
				      : 0;
	}
	// Forgets the pieces sent more than max_age ago: asked for again, they count as lost. Frees the places that
	// have nothing queued and were neither asked for nor sent from for Timing::ask_expires_after: an asker that
	// still wanted the value would have repeated its ask.
	void expire_records(uint64_t now, uint64_t max_age);

	// ---- memory budget (max_memory_bytes)
	// The most queued for one asker that asks for `asked_values` values at once: a window of pieces
	// (Timing::window_bytes), their parities and open parity groups (one per name and one per
	// Timing::max_parity_group pieces), and the places. The window's bytes are shared with the values, but they
	// count here, because a queued piece keeps them alive after the node drops the value.
	static uint64_t max_queue_bytes_per_asker(const Timing &timing, const Link &link, uint64_t asked_values);
	// The most kept about what was sent: a record of each piece the link sends in a failure timeout, and the places
	// of the values sent last, at least one piece each, which stay for Timing::ask_expires_after.
	static uint64_t max_sent_record_bytes(const Timing &timing, const Link &link);

private:
	// Bytes counted per entry, map overhead included: a queued piece (in `queued` and in `sequence_by_piece_`); a
	// queued parity (in `queued` and in `owed`); an open parity group; a record of a piece sent; a place (in
	// `places_` and in `owed`).
	static constexpr uint64_t queued_piece_bytes = 112 + 80, queued_parity_bytes = 112 + 80,
				  parity_group_bytes = 96, sent_record_bytes = 48, place_bytes = 128 + 80;

	struct QueuedPiece {
		int32_t asker = no_node;
		ValueName name;
		uint32_t offset = 0;
		Bytes bytes;
		uint8_t parity_count = 0;  // nonzero: the parity of this many pieces from offset on
	};
	// The place in a queue of one value asked for by one node. It is taken at the first ask and kept until the
	// asker stops asking.
	struct QueuePlace {
		Priority priority = Priority::step;
		uint64_t queue_order = 0;    // order within the priority: the lowest leaves first
		uint64_t size = 0;           // the value's size (while is_reading: the size assumed)
		uint64_t sent_through = 0;   // the end of the furthest piece sent (at first: the first ask's offset)
		uint64_t last_used_at = 0;   // when it was last asked for, or a piece of it left
		uint64_t last_asked_at = 0;  // when it was last asked for
		uint32_t queued_count = 0;   // how many of its pieces are queued
		bool is_reading = false;     // the value is still being read from storage
	};
	using PlaceKey = std::pair<int32_t, ValueName>;  // the asker, the value
	using Places = std::map<PlaceKey, QueuePlace>;
	// Where an entry stands in the queue of its priority: with its place, and there behind the entries queued
	// before it.
	struct QueueKey {
		uint64_t queue_order = 0;  // the place's
		uint64_t sequence = 0;     // the entry's own number (0: the place itself)
		// Compares as a pair does. The defaulted comparison looks at `sequence` twice, for equal and for less,
		// and the entries of one place, which are the ones compared most, differ only there.
		auto operator<=>(const QueueKey &other) const
		{
			return std::pair(queue_order, sequence) <=> std::pair(other.queue_order, other.sequence);
		}
	};
	// The queue of one priority.
	struct PriorityLine {
		// the queued pieces and parities
		std::map<QueueKey, QueuedPiece> queued;
		struct OwedBytes {
			uint64_t bytes = 0;
			bool is_reading = false;  // as QueuePlace::is_reading
		};
		// what has yet to leave: of each place (under sequence number 0), and of each queued parity
		std::map<QueueKey, OwedBytes> owed;
		// the next place's queue_order
		uint64_t next_order = 0;
		// the last sequence number used
		uint64_t last_sequence = 0;
	};
	// An open parity group: `count` consecutive pieces of one value from `offset` on, sent to one node, each sent
	// while the next was queued. A group goes on over several asks, as long as the value's pieces leave without a
	// break.
	struct ParityGroup {
		uint32_t offset = 0;
		uint8_t count = 0;
	};
	// What leaves next, taken off its queue. place: its place (nullptr: it is a parity).
	struct LeavingPiece {
		QueueKey key;
		QueuedPiece piece;
		QueuePlace *place = nullptr;
	};

	PriorityLine &line_of(Priority priority) { return lines_[(size_t)priority]; }
	const PriorityLine &line_of(Priority priority) const { return lines_[(size_t)priority]; }
	bool is_step_line(const PriorityLine &line) const { return &line == &lines_[(size_t)Priority::step]; }

	// ---- the places
	QueuePlace &find_or_add_place(int32_t asker, const Ask &ask, uint64_t size, uint64_t asked_at);
	void move_to_priority(QueuePlace &place, const PlaceKey &key, Priority priority);
	void queue_piece(QueuePlace &place, const PlaceKey &key, uint32_t offset, const Bytes &bytes);
	void update_owed(const QueuePlace &place);
	Places::iterator erase_place(Places::iterator place);
	static uint32_t bytes_ahead_of(const PriorityLine &line, uint64_t queue_order);

	// ---- what leaves
	PriorityLine *first_waiting_line();
	LeavingPiece take_first(PriorityLine &line);
	bool is_still_asked(const QueuedPiece &piece, uint64_t now) const;
	static Piece cut_piece(const QueuedPiece &piece);
	void record_sent(const QueuedPiece &piece, QueuePlace *place);
	void extend_parity_group(const QueuedPiece &piece, PriorityLine &line, const QueueKey &key);
	void queue_parity(const QueuedPiece &piece, const ParityGroup &group, PriorityLine &line, const QueueKey &key);

	const Timing timing_;
	const Link link_;
	const uint32_t max_parity_group_;  // the most pieces one parity covers (0: no parity)
	const uint64_t max_value_bytes_;
	uint64_t link_free_at_ = 0;
	Places places_;
	std::array<PriorityLine, priority_count> lines_;
	// the sequence number of each queued piece (parities are not in it)
	std::map<std::tuple<int32_t, ValueName, uint32_t>, uint64_t> sequence_by_piece_;
	std::map<PlaceKey, ParityGroup> parity_groups_;
	// When each piece sent left the link, by asker and value, then by offset; kept for a failure timeout. A piece
	// asked for again less than Timing::in_flight_time after it left crossed the ask on the way and is not sent
	// again. Asked for later than that, it was lost. Time alone decides this: a piece datagram has no stamp that an
	// ask could echo.
	std::map<PlaceKey, std::map<uint32_t, uint64_t>> sent_pieces_;
};

}  // namespace protocol
