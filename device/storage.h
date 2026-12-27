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

#include "device/spec.h"

namespace device {

// The most one request to the storage carries: Linux's SD host driver (sdhci) caps a request at 512 KiB.
inline constexpr uint64_t storage_request = 512 << 10;

// the longest piece of a read or write: the largest request at the storage's rate (0: no rate, not cut)
inline uint64_t storage_piece_ns(const StorageSpec &s) { return s.ns(0, storage_request); }

class StorageQueue {
public:
	explicit StorageQueue(uint64_t piece_ns)
		: piece_(piece_ns)
	{
	}

	// Adds a request that may start at `from`: an asker's time may run ahead of the clock. Returns the request's
	// number. How long it takes is said when it first has the storage (begin).
	uint64_t push(int priority, bool takes_turns, uint64_t from)
	{
		reqs_[++last_] = Request{ priority, takes_turns, from, turns_++ };
		return last_;
	}
	void cancel(uint64_t id) { reqs_.erase(id); }  // nothing more of it (a piece under way ends)
	void clear() { reqs_.clear(); }                // ... of any
	bool pending(uint64_t id) const { return reqs_.count(id) > 0; }

	// What goes next at `now`, the storage free from `free`: of those that may start by now, the one of the
	// lowest priority number whose turn it is; else the one that may start first. at: when its piece starts, once
	// the storage is free and it may (the device's time, not when its executor gets to it). begun: it has had a
	// piece. None: nothing is asked
	struct Next {
		uint64_t id = 0, at = 0;
		bool begun = false;
	};
	std::optional<Next> next(uint64_t now, uint64_t free) const
	{
		const std::pair<const uint64_t, Request> *may = nullptr, *later = nullptr;
		for (const auto &e : reqs_)
			if (e.second.from <= std::max(now, free)) {
				if (!may ||
					std::pair(e.second.priority, e.second.turn) <
						std::pair(may->second.priority, may->second.turn))
					may = &e;
			} else if (!later || e.second.from < later->second.from)
				later = &e;
		const auto *r = may ? may : later;
		if (!r)
			return std::nullopt;
		return Next{ r->first, std::max(free, r->second.from), r->second.begun };
	}
	// request id has the storage: ns of its time in all
	void begin(uint64_t id, uint64_t ns)
	{
		if (auto it = reqs_.find(id); it != reqs_.end()) {
			it->second.begun = true;
			it->second.left = it->second.all = ns;
		}
	}
	// its next piece, from t: when it ends; last: the request is done with it, and goes
	struct Piece {
		uint64_t end = 0;
		bool last = false;
	};
	Piece piece(uint64_t id, uint64_t t)
	{
		Request &r = reqs_.at(id);
		const uint64_t p = piece_ ? std::min(r.left, piece_) : r.left;
		r.left -= p;
		if (r.takes_turns)
			r.turn = turns_++;  // the others of its priority have one each before its next
		counts_.pieces += p > 0;
		const Piece out{ t + p, r.left == 0 };
		if (out.last) {
			counts_.waited_ns += out.end - std::min(out.end, r.from + r.all);
			reqs_.erase(id);
		}
		return out;
	}
	// its pieces so far, and the ns the requests waited for others'
	struct Counts {
		uint64_t pieces = 0, waited_ns = 0;
	};
	const Counts &counts() const { return counts_; }

private:
	struct Request {
		int priority = 0;
		bool takes_turns = false;
		uint64_t from = 0;
		uint64_t turn = 0;  // the least of its priority is next
		uint64_t left = 0, all = 0;
		bool begun = false;
	};
	uint64_t piece_;
	uint64_t last_ = 0, turns_ = 0;
	std::map<uint64_t, Request> reqs_;  // by number
	Counts counts_;
};

}  // namespace device
