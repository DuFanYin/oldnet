// What a node reads from its storage for askers: the values of its logs, and ranges of shards' weights and stages'
// tables. Per class, a bounded number of bytes is read or held at once, the first asked first; a value read is held
// while its pieces wait for the uplink, and a while after.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "protocol/base/names.h"
#include "protocol/base/settings.h"
#include "protocol/serving/values.h"

namespace protocol {

// So many bytes at once for each class it is asked as, the first asked first, whoever and however many ask; the askers
// of the others are told that theirs waits (Giver::answer). So what a node holds in memory for others does not grow
// with the number of nodes that ask at once (a batch of nodes gone, one node left holding a log many need). Each class
// has a quota of its own, and what is read for a class is given to that class's askers alone: what is given to a lower
// class leaves only when nothing of a higher waits, so in a shared quota, or given from one copy, it would keep a
// higher class's values from being read. A value asked for as two classes is read for each: a read takes a small part
// of the time it takes to leave.
//
// A value read is held while a piece of it waits for the uplink, and a while after the last piece left
// (Timing::read_kept): a piece lost is asked for again by then, and given with nothing read again. Held longer, it
// would keep another value from being read; asked for again later, it is read again.
class Reads {
public:
	using Bytes = Values::Bytes;
	// longest: the bytes of the longest value it reads (a range of the weights; a step's value is about as long at
	// most). A class's quota is three of the longest, read or held at once: one leaves by the uplink, the next is
	// read and waits, and the one before is held for what was lost of it. So neither the uplink nor the storage,
	// whichever is slower, waits for the other. Of shorter values, as many as fit the same bytes.
	static constexpr uint64_t three = 3;
	// came: where each value the storage read is appended
	Reads(uint64_t longest, std::vector<Name> &came) : longest(longest + value_held), came_(came) {}
	uint64_t most() const { return three * longest; }

	// n is asked for as this class, and is not held for it: it is queued to be read in its turn, unless it already
	// is.
	void ask(const Name &n, Class of, uint64_t now)
	{
		if (begun.count({ of, n }))
			return;
		const auto [it, anew] = waiting.try_emplace({ of, n });
		it->second.asked = now;
		if (anew)
			turns.emplace(std::pair{ of, it->second.turn = asks++ }, n);
	}
	// Drops what is over, then starts the reads that may start: read(n, of) hands one to the storage if it still
	// has it (false: it has it no more). An ask not repeated within Timing::said_still is no one's any longer, and
	// is not read.
	template <class Read> void next(uint64_t now, const Timing &times, const Link &link, Read &&read)
	{
		let_go(now, times.read_kept(link), times.tick);
		begin([&](const Name &n, Class of, uint64_t asked) { return now - asked <= times.said_still(link) && read(n, of); });
	}
	// Starts the reads that fit the quotas: read(n, of, asked) hands one to the storage (asked: when n was last
	// asked for; false: it is not read, because no one asks for it any more or the storage has it no more, and it
	// is forgotten). A lower class's only when none of a higher class waits. A value being read takes the room of
	// the longest until it arrives.
	template <class Read> void begin(Read &&read)
	{
		while (!turns.empty()) {
			const Class of = turns.begin()->first.first;
			if (taken[(size_t)of] + longest > most())
				return;
			const Name n = turns.begin()->second;
			const uint64_t asked = waiting.at({ of, n }).asked;
			turns.erase(turns.begin());
			waiting.erase({ of, n });
			bool on_its_way = false;	// being read for another class: the one read serves both
			being_read(n, [&](auto) { on_its_way = true; });
			if (!on_its_way && !read(n, of, asked))
				continue;
			begun[{ of, n }];
			taken[(size_t)of] += longest;
		}
	}
	// The storage read n: it is held for each class it was being read for, and its askers are to be given it
	// (appended to came_). A value not being read here was read for another purpose: nothing happens.
	void came(const Name &n, const Bytes &bytes, uint64_t now)
	{
		bool any = false;
		being_read(n, [&](auto it) {
			uint64_t &room = taken[(size_t)it->first.first];
			room = room - longest + bytes->size() + value_held;
			// an alias with a use count of its own: who still holds this copy
			it->second.bytes = Bytes(bytes.get(), [bytes](const std::vector<char> *) {});
			it->second.used = now;
			any = true;
		});
		if (any)
			came_.push_back(n);
	}
	void failed(const Name &n)
	{
		being_read(n, [&](auto it) {
			taken[(size_t)it->first.first] -= longest;
			begun.erase(it);
		});
	}
	Bytes held(const Name &n, Class of) const	// for askers of this class
	{
		const auto it = begun.find({ of, n });
		return it == begun.end() ? nullptr : it->second.bytes;
	}
	bool held(const Name &n) const	// for askers of any class
	{
		return held(n, Class::step) || held(n, Class::bulk) || held(n, Class::spare);
	}
	void gave(const Name &n, Class of, uint64_t now)	// pieces of a held value were given
	{
		if (const auto it = begun.find({ of, n }); it != begun.end()) {
			it->second.given = true;
			it->second.used = now;
		}
	}
	// Drops the values of which no piece has waited for the uplink for `kept` (a value none of whose pieces waits
	// has no other holder of its bytes), and at once those of which nothing was given. They are scanned once per
	// `every`, not each time: what one scan finds waiting may have left by the next.
	void let_go(uint64_t now, uint64_t kept, uint64_t every)
	{
		if (looked != 0 && now - looked < every)
			return;
		looked = now;
		std::erase_if(begun, [&](auto &kv) {
			Read &r = kv.second;
			if (r.bytes && r.bytes.use_count() > 1)
				r.used = now;
			const bool goes = r.bytes && r.bytes.use_count() == 1 && (!r.given || now - r.used > kept + every);
			if (goes)
				taken[(size_t)kv.first.first] -= r.bytes->size() + value_held;
			return goes;
		});
	}
	uint64_t bytes() const
	{
		uint64_t b = 0;
		for (const auto &[n, r] : begun)
			b += r.bytes ? r.bytes->size() : 0;
		return b;
	}

private:
	const uint64_t longest;	// with value_held added
	using Of = std::pair<Class, Name>;
	struct Waits {
		uint64_t turn = 0, asked = 0;
	};
	std::map<Of, Waits> waiting;
	std::map<std::pair<Class, uint64_t>, Name> turns;	// those waiting, by class, the first asked first
	struct Read {
		Bytes bytes;		// null: it is being read
		uint64_t used = 0;	// it came, or a piece of it was given or found waiting for the link up last
		bool given = false;	// a piece of it was given
	};
	std::map<Of, Read> begun;
	template <class F> void being_read(const Name &n, F &&f)
	{
		for (Class of : { Class::step, Class::bulk, Class::spare })
			if (const auto it = begun.find({ of, n }); it != begun.end() && !it->second.bytes)
				f(it);
	}
	std::array<uint64_t, classes> taken = {};	// the bytes of quota `begun` takes, by class
	uint64_t looked = 0;	// when let_go last scanned
	uint64_t asks = 0;
	std::vector<Name> &came_;
};

}	// namespace protocol
