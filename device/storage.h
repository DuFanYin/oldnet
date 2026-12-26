// The device's storage: one request at a time, in one order whoever asks, the protocol or the compute side. A request has
// a tier, and the highest goes first; it takes the storage a piece at a time, at most the time of the largest request,
// and the order is looked at again between pieces: a request waits at most a piece for one of a lower tier. Those of
// one tier are done in the order asked: what was put later is not there without what was put before it, wherever the
// writes stop. But a load and what is read for others have a piece each in turn: a load takes long, and the others wait
// for it a piece at a time. The queue decides; its executor (the runtime's SharedDevice, the simulator's Machine) runs
// it. Times are ns on one clock, as the core's (core.h).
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

// What waits for a request: a step (a table's rows, this node's or another node's; a checkpoint this node starts from);
// the next step (a value of a request's log or header written, its mark, a log dropped: a node begins no step while its
// log's writes are behind; they are few and short, and what they go before hardly waits); another node or a load (a
// shard's range, a log's value or a checkpoint read for another node; a shard loaded: what is read for others goes no
// faster than the link up takes it, so a load beside it takes little longer, and who asks waits for no load); nothing
// soon (another write: a range pulled, a checkpoint, the shards held, a delete, the incarnation)
enum class StorageTier : uint8_t { step = 0, log = 1, others = 2, write = 3 };
inline constexpr bool writes(StorageTier t) { return t == StorageTier::log || t == StorageTier::write; }

class StorageQueue {
public:
	explicit StorageQueue(uint64_t piece_ns) : piece_(piece_ns) {}

	// a request of `tier` that may start at `from` (an asker's time may run ahead of the clock): its number. How long it
	// takes is said when it first has the storage (begin)
	uint64_t push(StorageTier tier, uint64_t from)
	{
		reqs_[++last_] = Request{ tier, from, turns_++ };
		return last_;
	}
	void raise(uint64_t id, StorageTier tier)	// it goes as one of this tier at least
	{
		if (auto it = reqs_.find(id); it != reqs_.end())
			it->second.tier = std::min(it->second.tier, tier);
	}
	void cancel(uint64_t id) { reqs_.erase(id); }	// nothing more of it (a piece under way ends)
	void clear() { reqs_.clear(); }			// ... of any
	bool pending(uint64_t id) const { return reqs_.count(id) > 0; }

	// What goes next at `now`, the storage free from `free`: of those that may start by now, the highest tier's whose
	// turn it is; else the one that may start first. at: when its piece starts, once the storage is free and it may (the
	// device's time, not when its executor gets to it). begun: it has had a piece. None: nothing is asked
	struct Next {
		uint64_t id = 0, at = 0;
		bool begun = false;
	};
	std::optional<Next> next(uint64_t now, uint64_t free) const
	{
		const std::pair<const uint64_t, Request> *may = nullptr, *later = nullptr;
		for (const auto &e : reqs_)
			if (e.second.from <= std::max(now, free)) {
				if (!may || std::pair(e.second.tier, e.second.turn) < std::pair(may->second.tier, may->second.turn))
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
		if (r.tier == StorageTier::others)
			r.turn = turns_++;	// (the others of its tier have one each before its next)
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
		StorageTier tier = StorageTier::write;
		uint64_t from = 0;
		uint64_t turn = 0;	// the least of its tier is next
		uint64_t left = 0, all = 0;
		bool begun = false;
	};
	uint64_t piece_;
	uint64_t last_ = 0, turns_ = 0;
	std::map<uint64_t, Request> reqs_;	// by number
	Counts counts_;
};

}	// namespace device
