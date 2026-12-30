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

#include "protocol/base/bytes.h"
#include "protocol/base/memory.h"
#include "protocol/base/settings.h"
#include "protocol/transport/datagram.h"

namespace protocol {

// The times of an ask, on this node's clock.
struct AskTimes {
	Time came_at;
	Time read_through;  // of the datagram that brought it (protocol::read_through)
};

// There is one queue per priority. In it each asker has one place for each value it asks for. Places leave in the order
// they were taken, so a value leaves whole before one asked for later: its later windows, and pieces of it that were
// lost, leave from its place. While a place has nothing to send, the ones behind it leave.
//
// The bytes ahead of a value (what the earlier places of its priority have yet to send) only shrink, except that each
// parity queued among them may add up to one piece. A value among them that must be read from storage again does not
// add to them: its place keeps the size that it had. The node reports them to the asker (Answer::bytes_ahead), and the
// asker stays with the node because they shrink.
class Uplink {
public:
	// A value's bytes are shared with whoever holds the value, not copied (SharedBytes). They stay alive until
	// their last queued piece has left, even if the node drops the value.

	// link: this node's own. max_parity_group: the most pieces one parity covers (0: no parity is sent).
	// max_value_bytes: the size assumed for a value that is still being read or produced.
	Uplink(const Timing &timing, const Link &link, uint32_t max_parity_group, uint64_t max_value_bytes);

	// A datagram of `bytes` bytes goes to the link at `now`: the link is busy until it has sent it.
	void occupy_link(size_t bytes, Time now)
	{
		link_free_at_ = std::max(link_free_at_, now) + timing_.transmit_time(link_, bytes);
	}

	// ---- what a node is asked for
	// Node `asker` asks for a value that must first be read from storage or produced on demand. The value gets its
	// place now, and its pieces are queued once it is there (enqueue_pieces). A new place counts for the size
	// assumed; one that the value had already keeps its size.
	void reserve_place(int32_t asker, const Ask &ask, Time now);
	// Queues the pieces of the window asked for, at the value's place. asker_link: the link to the asker.
	//
	// Not queued are pieces that are queued already, and those that the asker had not read up to when it asked
	// (AskTimes::read_through): they are on their way, or wait at its device. It allows for a jitter: a piece may
	// come after what left behind it. An asker that says the pieces were lost has waited that long
	// (Ask::is_for_lost_bytes). An ask with another priority than before moves the place, with its queued pieces,
	// to the end of that queue.
	//
	// Returns the bytes ahead of the value (0: it is next, or a piece asked for has left).
	uint32_t enqueue_pieces(
		int32_t asker, const Ask &ask, const SharedBytes &bytes, const AskTimes &times, const Link &asker_link);
	// The value will not be sent to `asker` after all. Its place is freed, unless pieces of it are still queued.
	void release_place(int32_t asker, const ValueName &name);

	// The bytes ahead of the value that `asker` asked for (0: it is next). Requires that it has a place.
	uint32_t bytes_ahead_of(int32_t asker, const ValueName &name) const;
	// Whether something of the value is yet to leave for `asker`: pieces of it are queued, or it is still being
	// read or produced.
	bool owes(int32_t asker, const ValueName &name) const
	{
		const auto place = places_.find({ asker, name });
		return place != places_.end() && (place->second.queued_count > 0 || place->second.is_preparing);
	}
	// The bytes queued at this priority: a value asked for now would have them ahead of it.
	uint32_t queued_bytes(Priority priority) const
	{
		return bytes_ahead_of(queue_of(priority), queue_of(priority).next_order);
	}
	// Whether a value still being read or produced is ahead of everything queued at this priority.
	bool is_preparing_ahead_of_queue(Priority priority) const;
	// The bytes of the pieces and parities that wait in its queues, of every priority.
	uint64_t waiting_bytes() const;

	// ---- what leaves
	// Sends queued pieces, the highest priority first, but only as far ahead of the link as two late wakeups can
	// cost (Timing::max_wakeup_delay). What the link was given cannot be taken back: given this little, a piece of
	// a higher priority queued a moment later hardly waits, and the retry intervals may assume that next to nothing
	// is queued on the link.
	//
	// is_unreachable(asker): true drops the piece. send(asker, piece): sends it in a datagram and must call
	// occupy_link.
	//
	// A piece that no step waits for is dropped once its asker has not asked for the value for
	// Timing::ask_expires_after. Such an asker has the value or asks another node, and it relies on this node
	// sending nothing more (Timing::provider_slot_expires_after).
	template <class IsUnreachable, class Send>
	void send_ready_pieces(Time now, IsUnreachable is_unreachable, Send send)
	{
		while (link_free_at_ < now + 2 * timing_.max_wakeup_delay) {
			const std::optional<Priority> priority = first_waiting_priority();
			if (!priority)
				break;
			const LeavingPiece next = take_first(queue_of(*priority));
			const QueuedPiece &piece = next.piece;
			const bool is_awaited = is_for_step(*priority) || is_still_asked(piece, now);
			if (is_unreachable(piece.asker) || !is_awaited) {
				parity_groups_.erase({ piece.asker, piece.name });
				continue;
			}
			if (next.place && max_parity_group_ > 0)
				extend_parity_group(piece, *priority, next.key);
			Piece cut = cut_piece(piece);
			sent_piece_bytes_[*priority] += cut.bytes.size();
			send(piece.asker, std::move(cut));
			// send called occupy_link, so link_free_at_ is when this piece has left.
			record_sent(piece, next.place);
		}
	}
	// The bytes of the values' pieces that it has sent for asks of this priority, since the node's process started.
	uint64_t sent_piece_bytes(Priority priority) const { return sent_piece_bytes_[priority]; }
	// When the node should next call send_ready_pieces: Timing::max_wakeup_delay before the link has sent what it
	// was given, so that the link does not run dry even if the call comes that late. nullopt: nothing is queued.
	std::optional<Time> next_wakeup_at() const;
	// Forgets the pieces that no ask can be about any more: an ask is answered with the time it was last asked, at
	// most Timing::ask_expires_after ago, and a piece sent Timing::in_flight_time before that had arrived by then.
	// Asked for again, such a piece counts as lost. Frees the places that have nothing queued and were neither
	// asked for nor sent from for Timing::ask_expires_after: an asker that still wanted the value would have
	// repeated its ask. Called once per refresh interval.
	void expire_records(Time now);

	// ---- memory budget (max_memory_bytes)
	// The most queued for one asker that asks for `asked_values` values at once: a window of pieces
	// (Timing::window_bytes), their parities and open parity groups (one per name and one per
	// Timing::max_parity_group pieces), and the places. The window's bytes are shared with the values, but they
	// count here, because a queued piece keeps them alive after the node drops the value.
	static uint64_t max_queue_bytes_per_asker(const Timing &timing, const Link &link, uint64_t asked_values);
	// The most kept about what was sent: a record of each piece the link sends until expire_records forgets it, and
	// the places of the values sent last, at least one piece each, which stay for Timing::ask_expires_after.
	static uint64_t max_sent_record_bytes(const Timing &timing, const Link &link);

private:
	// Bytes per entry. A queued piece or parity is in `entries` and in `sequence_by_piece_` or `owed`. sent_record:
	// a value's only piece, so the value's entry too. place: in `places_` and in `owed`.
	static uint64_t queued_piece_bytes()
	{
		return tree_entry_bytes<decltype(PieceQueue::entries)::value_type> +
			tree_entry_bytes<decltype(sequence_by_piece_)::value_type>;
	}
	static uint64_t queued_parity_bytes()
	{
		return tree_entry_bytes<decltype(PieceQueue::entries)::value_type> +
			tree_entry_bytes<decltype(PieceQueue::owed)::value_type>;
	}
	static uint64_t parity_group_bytes() { return tree_entry_bytes<decltype(parity_groups_)::value_type>; }
	static uint64_t sent_record_bytes()
	{
		return tree_entry_bytes<decltype(sent_pieces_)::value_type> +
			tree_entry_bytes<std::map<uint32_t, Time>::value_type>;
	}
	static uint64_t place_bytes()
	{
		return tree_entry_bytes<Places::value_type> + tree_entry_bytes<decltype(PieceQueue::owed)::value_type>;
	}

	struct QueuedPiece {
		int32_t asker = no_node;
		ValueName name;
		uint32_t offset = 0;
		// The whole value's. A parity has only its own: it may wait until its queue is empty, and whoever
		// provided the value would have to hold the value for as long.
		SharedBytes bytes;
		uint8_t parity_count = 0;  // nonzero: the parity of this many pieces from offset on
		uint32_t value_size = 0;   // of a parity: the bytes of its value
	};
	// The place in a queue of one value asked for by one node, from its first ask until the asker stops asking.
	struct QueuePlace {
		Priority priority = Priority::step;
		uint64_t queue_order = 0;   // order within the priority: the lowest leaves first
		uint64_t size = 0;          // the value's size (while is_preparing: the size assumed)
		uint64_t sent_through = 0;  // the end of the furthest piece sent (at first: the first ask's offset)
		Time last_used_at;          // when it was last asked for, or a piece of it left
		Time last_asked_at;         // when it was last asked for
		uint32_t queued_count = 0;  // how many of its pieces are queued
		bool is_preparing = false;  // the value is still being read from storage, or produced
	};
	using PlaceKey = std::pair<int32_t, ValueName>;  // the asker, the value
	using Places = std::map<PlaceKey, QueuePlace>;
	// Where an entry stands in the queue of its priority: with its place, and there behind the entries queued
	// before it.
	struct QueueKey {
		uint64_t queue_order = 0;  // the place's
		uint64_t sequence = 0;     // the entry's own number (0: the place itself)
		// Compares as a pair does. It is written out for speed: the entries of one place, which are compared
		// most, differ only in `sequence`.
		auto operator<=>(const QueueKey &other) const
		{
			return std::pair(queue_order, sequence) <=> std::pair(other.queue_order, other.sequence);
		}
	};
	// The queue of one priority.
	struct PieceQueue {
		// the queued pieces and parities
		std::map<QueueKey, QueuedPiece> entries;
		struct OwedBytes {
			uint64_t bytes = 0;
			bool is_preparing = false;  // as QueuePlace::is_preparing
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

	PieceQueue &queue_of(Priority priority) { return queues_[priority]; }
	const PieceQueue &queue_of(Priority priority) const { return queues_[priority]; }

	// ---- the places
	QueuePlace &find_or_add_place(int32_t asker, const Ask &ask, uint64_t size, Time asked_at);
	void move_place(QueuePlace &place, const PlaceKey &key, Priority priority);
	void queue_piece(QueuePlace &place, const PlaceKey &key, uint32_t offset, const SharedBytes &bytes);
	void update_owed(const QueuePlace &place);
	Places::iterator erase_place(Places::iterator place);
	static uint32_t bytes_ahead_of(const PieceQueue &queue, uint64_t queue_order);

	// ---- what leaves
	std::optional<Priority> first_waiting_priority() const;  // nullopt: nothing is queued
	LeavingPiece take_first(PieceQueue &queue);
	bool is_still_asked(const QueuedPiece &piece, Time now) const;
	static Piece cut_piece(const QueuedPiece &piece);
	void record_sent(const QueuedPiece &piece, QueuePlace *place);
	void extend_parity_group(const QueuedPiece &piece, Priority priority, const QueueKey &key);
	void queue_parity(const QueuedPiece &piece, const ParityGroup &group, Priority priority, const QueueKey &key);

	const Timing timing_;
	const Link link_;
	const uint32_t max_parity_group_;
	const uint64_t max_value_bytes_;
	Time link_free_at_;
	Places places_;
	ByPriority<PieceQueue> queues_;
	ByPriority<uint64_t> sent_piece_bytes_;
	// the sequence number of each queued piece (parities are not in it)
	std::map<std::tuple<int32_t, ValueName, uint32_t>, uint64_t> sequence_by_piece_;
	std::map<PlaceKey, ParityGroup> parity_groups_;
	// When each piece sent left the link, by asker and value, then by offset. A piece asked for again less than
	// Timing::in_flight_time after it left crossed the ask on the way and is not sent again. Asked for later than
	// that, it was lost. Time alone decides this, because a piece datagram has no stamp that an ask could echo.
	std::map<PlaceKey, std::map<uint32_t, Time>> sent_pieces_;
};

}  // namespace protocol
