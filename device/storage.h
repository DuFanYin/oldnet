// The device's storage does one request at a time. All requests are in one queue, whoever asks.
//
// The queue gives the storage to the request of the lowest priority number. A request holds the storage for a piece at
// a time, which lasts at most as long as the largest request that the storage takes. Then the queue chooses again. So a
// request waits at most one piece for a request of a higher number.
//
// Requests of one priority are done in the order they were asked. If they take turns, each has one piece, and then the
// next of them has one.
//
// The queue only decides. What runs it is the runtime's StorageThread and the simulator's SimulatedDevice. Times are ns
// on one clock, the clock of the core's times (core.h).
#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <utility>

#include "device/spec.h"

namespace device {

// The most that one request to the storage carries: Linux's SD host driver (sdhci) caps a request at 512 KiB.
inline constexpr uint64_t max_storage_request_bytes = 512 << 10;

// How long the longest piece of a read or a write lasts: the largest request, at the storage's rate (0: the storage has
// no rate, and nothing is cut).
inline uint64_t storage_piece_ns(const StorageSpec &spec) { return spec.duration_ns(0, max_storage_request_bytes); }

class StorageQueue {
public:
	explicit StorageQueue(uint64_t max_piece_ns)
		: max_piece_ns_(max_piece_ns)
	{
	}

	// Adds a request that may start at `from`: an asker's time may run ahead of the clock. Returns the request's
	// id. How long it takes is said when it first has the storage (begin).
	uint64_t push(int priority, bool takes_turns, uint64_t from)
	{
		requests_[++last_id_] = Request{ priority, takes_turns, from, next_turn_++ };
		return last_id_;
	}
	// Nothing more of the request is done, or of any request. A piece that is under way ends.
	void cancel(uint64_t id) { requests_.erase(id); }
	void clear() { requests_.clear(); }
	bool is_pending(uint64_t id) const { return requests_.contains(id); }

	// The piece that goes next.
	struct Next {
		uint64_t id = 0;  // its request
		// Once the storage is free and the request may start. It is the device's time, not the time when what
		// runs the queue gets to it.
		uint64_t starts_at = 0;
		bool has_begun = false;  // its request has had a piece
	};
	// What goes next at `now`, when the storage is free from `free_from` on. If any request may start by then, it
	// is the one of the lowest priority number whose turn it is. Else it is the one that may start first. None:
	// nothing is asked.
	std::optional<Next> next(uint64_t now, uint64_t free_from) const
	{
		std::optional<uint64_t> ready, later;  // ids
		for (const auto &[id, request] : requests_)
			if (request.from <= std::max(now, free_from)) {
				if (!ready || request.goes_before(requests_.at(*ready)))
					ready = id;
			} else if (!later || request.from < requests_.at(*later).from)
				later = id;
		const std::optional<uint64_t> chosen = ready ? ready : later;
		if (!chosen)
			return std::nullopt;
		const Request &request = requests_.at(*chosen);
		return Next{ *chosen, std::max(free_from, request.from), request.has_begun };
	}
	// The request has the storage for the first time. total_ns: how much of its time it takes in all.
	void begin(uint64_t id, uint64_t total_ns)
	{
		if (const auto request = requests_.find(id); request != requests_.end()) {
			request->second.has_begun = true;
			request->second.left_ns = request->second.total_ns = total_ns;
		}
	}
	struct Piece {
		uint64_t ends_at = 0;
		bool is_last = false;  // the request is done with it, and is no longer in the queue
	};
	// Takes the request's next piece, which starts at `from`.
	Piece take_piece(uint64_t id, uint64_t from)
	{
		Request &request = requests_.at(id);
		const uint64_t piece_ns = max_piece_ns_ ? std::min(request.left_ns, max_piece_ns_) : request.left_ns;
		request.left_ns -= piece_ns;
		if (request.takes_turns)
			request.turn = next_turn_++;  // the others of its priority have one each before its next
		counts_.pieces += piece_ns > 0;
		const Piece piece{ from + piece_ns, request.left_ns == 0 };
		if (piece.is_last) {
			counts_.waited_ns += piece.ends_at - std::min(piece.ends_at, request.from + request.total_ns);
			requests_.erase(id);
		}
		return piece;
	}
	// How many pieces there were, and how many ns the requests waited for one another's.
	struct Counts {
		uint64_t pieces = 0, waited_ns = 0;
	};
	const Counts &counts() const { return counts_; }

private:
	struct Request {
		int priority = 0;
		bool takes_turns = false;
		uint64_t from = 0;
		uint64_t turn = 0;  // of one priority, the lowest is next
		uint64_t left_ns = 0, total_ns = 0;
		bool has_begun = false;
		bool goes_before(const Request &other) const
		{
			return std::pair(priority, turn) < std::pair(other.priority, other.turn);
		}
	};
	const uint64_t max_piece_ns_;
	uint64_t last_id_ = 0, next_turn_ = 0;
	std::map<uint64_t, Request> requests_;  // by id
	Counts counts_;
};

}  // namespace device
