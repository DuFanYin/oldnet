#include "protocol/transport/uplink.h"

#include <iterator>

#include "common/expect.h"
#include "protocol/transport/pieces.h"

namespace protocol {

Uplink::Uplink(const Timing &timing, const Link &link, uint32_t max_parity_group, uint64_t max_value_bytes)
	: timing_(timing),
	  link_(link),
	  max_parity_group_(max_parity_group),
	  max_value_bytes_(max_value_bytes)
{
}

// ---- what a node is asked for

void Uplink::reserve_place(int32_t asker, const Ask &ask, Time now)
{
	// A value that has its place keeps the size that the place has: a name says every bit of its value, so what is
	// read again is as long as what was sent. A new place counts for the size assumed.
	const auto found = places_.find({ asker, ask.name });
	QueuePlace &place =
		find_or_add_place(asker, ask, found == places_.end() ? max_value_bytes_ : found->second.size, now);
	place.is_preparing = true;
	update_owed(place);
}

uint32_t Uplink::enqueue_pieces(
	int32_t asker, const Ask &ask, const SharedBytes &bytes, const AskTimes &times, const Link &asker_link)
{
	const PlaceKey key{ asker, ask.name };
	QueuePlace &place = find_or_add_place(asker, ask, std::max<uint64_t>(bytes->size(), 1), times.came_at);
	place.is_preparing = false;
	update_owed(place);

	const auto sent_of_value = sent_pieces_.find(key);
	const auto may_be_unread = [&](uint32_t offset) {
		if (sent_of_value == sent_pieces_.end())
			return false;
		const auto sent = sent_of_value->second.find(offset);
		if (sent == sent_of_value->second.end())
			return false;
		return ask.is_for_lost_bytes
			? times.read_through + timing_.max_read_through_error(asker_link) < sent->second
			: times.read_through < sent->second + asker_link.max_jitter;
	};
	bool is_any_unread = false;
	for (uint32_t offset :
		asked_piece_offsets(ask, common::narrow<uint32_t>(bytes->size()), timing_.window_bytes(asker_link))) {
		if (may_be_unread(offset))
			is_any_unread = true;
		else
			queue_piece(place, key, offset, bytes);
	}
	return is_any_unread ? 0 : bytes_ahead_of(queue_of(ask.priority), place.queue_order);
}

// The piece stands behind the pieces of its own place, and before every place of its priority that was taken later. No
// effect if it is queued.
void Uplink::queue_piece(QueuePlace &place, const PlaceKey &key, uint32_t offset, const SharedBytes &bytes)
{
	const auto &[asker, name] = key;
	const auto [queued, is_new] = sequence_by_piece_.try_emplace({ asker, name, offset });
	if (!is_new)
		return;
	PieceQueue &queue = queue_of(place.priority);
	queued->second = ++queue.last_sequence;
	queue.entries.emplace(QueueKey{ place.queue_order, queue.last_sequence },
		QueuedPiece{ .asker = asker, .name = name, .offset = offset, .bytes = bytes });
	place.queued_count++;
}

void Uplink::release_place(int32_t asker, const ValueName &name)
{
	const auto found = places_.find({ asker, name });
	if (found == places_.end())
		return;
	QueuePlace &place = found->second;
	place.is_preparing = false;
	update_owed(place);
	if (place.queued_count == 0)
		erase_place(found);
}

uint32_t Uplink::bytes_ahead_of(int32_t asker, const ValueName &name) const
{
	const auto place = places_.find({ asker, name });
	common::expect(place != places_.end());
	return bytes_ahead_of(queue_of(place->second.priority), place->second.queue_order);
}

// What the places before this one, and the parities queued among them, have yet to send.
uint32_t Uplink::bytes_ahead_of(const PieceQueue &queue, uint64_t queue_order)
{
	uint64_t bytes = 0;
	for (const auto &[key, owed] : queue.owed) {
		const auto &[owed_order, sequence] = key;
		if (owed_order >= queue_order)
			break;
		bytes += owed.bytes;
	}
	return common::narrow<uint32_t>(std::min<uint64_t>(bytes, max_bytes_ahead));
}

bool Uplink::is_preparing_ahead_of_queue(Priority priority) const
{
	const PieceQueue &queue = queue_of(priority);
	uint64_t next_order = queue.next_order;
	if (!queue.entries.empty())
		next_order = queue.entries.begin()->first.queue_order;
	const auto end = queue.owed.lower_bound({ next_order, 0 });
	return std::any_of(queue.owed.begin(), end, [](const auto &entry) {
		const auto &[key, owed] = entry;
		return owed.is_preparing;
	});
}

// ---- the places

// The place of what `asker` asks for: the one it has, or a new one at the end of the priority's queue. A place that it
// has at another priority moves there.
Uplink::QueuePlace &Uplink::find_or_add_place(int32_t asker, const Ask &ask, uint64_t size, Time asked_at)
{
	const PlaceKey key{ asker, ask.name };
	const auto [found, is_new] = places_.try_emplace(key);
	QueuePlace &place = found->second;
	if (is_new) {
		PieceQueue &queue = queue_of(ask.priority);
		place.sent_through = ask.offset;
		place.priority = ask.priority;
		place.queue_order = queue.next_order++;
	} else if (place.priority != ask.priority)
		move_place(place, key, ask.priority);
	place.size = size;
	place.last_used_at = std::max(place.last_used_at, asked_at);
	place.last_asked_at = std::max(place.last_asked_at, asked_at);
	return place;
}

void Uplink::move_place(QueuePlace &place, const PlaceKey &key, Priority priority)
{
	const auto &[asker, name] = key;
	PieceQueue &from = queue_of(place.priority);
	PieceQueue &into = queue_of(priority);
	const uint64_t queue_order = into.next_order++;
	uint32_t remaining = place.queued_count;
	for (auto queued = sequence_by_piece_.lower_bound({ asker, name, 0 }); remaining > 0; ++queued, remaining--) {
		auto entry = from.entries.extract({ place.queue_order, queued->second });
		queued->second = ++into.last_sequence;
		entry.key() = { queue_order, queued->second };
		into.entries.insert(std::move(entry));
	}
	from.owed.erase({ place.queue_order, 0 });
	place.priority = priority;
	place.queue_order = queue_order;
}

void Uplink::update_owed(const QueuePlace &place)
{
	PieceQueue &queue = queue_of(place.priority);
	const QueueKey key{ place.queue_order, 0 };
	if (place.size > place.sent_through || place.is_preparing)
		queue.owed[key] = { .bytes = place.size - std::min(place.sent_through, place.size),
			.is_preparing = place.is_preparing };
	else
		queue.owed.erase(key);
}

// Returns the place after it.
Uplink::Places::iterator Uplink::erase_place(Places::iterator place)
{
	queue_of(place->second.priority).owed.erase({ place->second.queue_order, 0 });
	return places_.erase(place);
}

void Uplink::expire_records(Time now)
{
	const Duration max_age = timing_.ask_expires_after(link_) + timing_.in_flight_time(link_);
	for (auto pieces_of_value = sent_pieces_.begin(); pieces_of_value != sent_pieces_.end();) {
		std::map<uint32_t, Time> &sent_at_by_offset = pieces_of_value->second;
		std::erase_if(sent_at_by_offset, [&](const auto &piece) {
			const auto &[offset, sent_at] = piece;
			return now > sent_at + max_age;
		});
		pieces_of_value =
			sent_at_by_offset.empty() ? sent_pieces_.erase(pieces_of_value) : std::next(pieces_of_value);
	}
	for (auto each = places_.begin(); each != places_.end();) {
		const QueuePlace &place = each->second;
		const bool is_done =
			place.queued_count == 0 && now > place.last_used_at + timing_.ask_expires_after(link_);
		each = is_done ? erase_place(each) : std::next(each);
	}
}

// ---- what leaves

std::optional<Time> Uplink::next_wakeup_at() const
{
	if (!first_waiting_priority())
		return std::nullopt;
	return std::max(link_free_at_, no_time + timing_.max_wakeup_delay) - timing_.max_wakeup_delay;
}

std::optional<Priority> Uplink::first_waiting_priority() const
{
	for (Priority priority : all_priorities)
		if (!queues_[priority].entries.empty())
			return priority;
	return std::nullopt;
}

Uplink::LeavingPiece Uplink::take_first(PieceQueue &queue)
{
	const auto first = queue.entries.begin();
	LeavingPiece next{ .key = first->first, .piece = std::move(first->second) };
	queue.entries.erase(first);
	const QueuedPiece &piece = next.piece;
	if (piece.parity_count) {
		queue.owed.erase(next.key);
		return next;
	}
	sequence_by_piece_.erase({ piece.asker, piece.name, piece.offset });
	next.place = &places_.at({ piece.asker, piece.name });
	next.place->queued_count--;
	return next;
}

bool Uplink::is_still_asked(const QueuedPiece &piece, Time now) const
{
	const auto found = places_.find({ piece.asker, piece.name });
	return found != places_.end() && now <= found->second.last_asked_at + timing_.ask_expires_after(link_);
}

Piece Uplink::cut_piece(const QueuedPiece &piece)
{
	if (piece.parity_count)
		return Piece{ piece.name, piece.offset, piece.value_size, *piece.bytes, piece.parity_count };
	return make_piece(piece.name, *piece.bytes, piece.offset);
}

// The bytes an entry counts for in its queue. The piece of an empty value counts as one byte, so that the value behind
// it is not next.
static uint32_t queued_size(const std::vector<char> &value, uint32_t offset)
{
	return std::max(piece_length(common::narrow<uint32_t>(value.size()), offset), 1u);
}

uint64_t Uplink::waiting_bytes() const
{
	uint64_t bytes = 0;
	for (const PieceQueue &queue : queues_.items)
		for (const auto &[key, piece] : queue.entries)
			bytes += piece.parity_count
				? piece.bytes->size()
				: piece_length(common::narrow<uint32_t>(piece.bytes->size()), piece.offset);
	return bytes;
}

void Uplink::record_sent(const QueuedPiece &piece, QueuePlace *place)
{
	// The parity of one piece is that piece, so it is recorded like one.
	if (piece.parity_count <= 1)
		sent_pieces_[{ piece.asker, piece.name }][piece.offset] = link_free_at_;
	if (!place)
		return;
	place->sent_through =
		std::max<uint64_t>(place->sent_through, piece.offset + queued_size(*piece.bytes, piece.offset));
	place->last_used_at = std::max(place->last_used_at, link_free_at_);
	update_owed(*place);
}

// Adds a piece that leaves now to the open parity group, or opens one. The group ends at max_parity_group_ pieces, or
// when the piece after this one is not queued.
void Uplink::extend_parity_group(const QueuedPiece &piece, Priority priority, const QueueKey &key)
{
	const PlaceKey place_key{ piece.asker, piece.name };
	ParityGroup &group = parity_groups_.try_emplace(place_key, ParityGroup{ .offset = piece.offset }).first->second;
	// The piece does not follow the group's last one: that group ends, and a new one begins.
	if (group.offset + group.count * piece_bytes != piece.offset) {
		queue_parity(piece, group, priority, key);
		group = { .offset = piece.offset };
	}
	group.count++;
	const bool is_next_queued =
		sequence_by_piece_.contains({ piece.asker, piece.name, piece.offset + piece_bytes });
	if (group.count == max_parity_group_ || !is_next_queued) {
		queue_parity(piece, group, priority, key);
		parity_groups_.erase(place_key);
	}
}

// Queues a group's parity behind what is queued of the value. If steps wait for what the queue holds, it goes behind
// all of that: a parity only repairs a possible loss. piece, key: the piece that leaves, and its key.
void Uplink::queue_parity(const QueuedPiece &piece, const ParityGroup &group, Priority priority, const QueueKey &key)
{
	PieceQueue &queue = queue_of(priority);
	const bool is_behind_all = is_for_step(priority) && !queue.entries.empty();
	const auto &[queue_order, sequence] = is_behind_all ? queue.entries.rbegin()->first : key;
	const QueueKey behind{ queue_order, ++queue.last_sequence };
	queue.owed[behind].bytes = queued_size(*piece.bytes, group.offset);
	Piece parity = make_parity(piece.name, *piece.bytes, group.offset, group.count);
	queue.entries.emplace(behind,
		QueuedPiece{ .asker = piece.asker,
			.name = piece.name,
			.offset = group.offset,
			.bytes = share(std::move(parity.bytes)),
			.parity_count = group.count,
			.value_size = parity.total_bytes });
}

// ---- memory budget

uint64_t Uplink::max_queue_bytes_per_asker(const Timing &timing, const Link &link, uint64_t asked_values)
{
	const uint64_t window = timing.window_bytes(link);
	const uint64_t pieces = (window + piece_bytes - 1) / piece_bytes;
	const uint64_t groups = asked_values + pieces / timing.max_parity_group(link);
	return window + pieces * queued_piece_bytes() +
		groups * (piece_bytes + queued_parity_bytes() + parity_group_bytes()) + asked_values * place_bytes();
}

uint64_t Uplink::max_sent_record_bytes(const Timing &timing, const Link &link)
{
	const double bytes_per_s = link.up_mbit * 1e6 / 8;
	const auto pieces_sent_in = [&](Duration duration) {
		const double duration_ms = common::ns_to_ms(duration.ns());
		return static_cast<uint64_t>(bytes_per_s * duration_ms / 1e3 / static_cast<double>(piece_bytes));
	};
	// expire_records() is called at a tick, once a refresh interval has passed.
	const Duration between_scans = timing.refresh_interval + timing.tick_interval;
	return pieces_sent_in(timing.ask_expires_after(link) + timing.in_flight_time(link) + between_scans) *
		sent_record_bytes() +
		pieces_sent_in(timing.ask_expires_after(link) + between_scans) * place_bytes();
}

}  // namespace protocol
