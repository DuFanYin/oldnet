// What an owner reads of its storage for those that ask it (the values of its logs; a run's checkpoints; the ranges of
// shards' weights and of stages' tables): so many bytes at once for each class it is asked for as, the first asked first,
// whoever and however many ask; the others' askers are told that theirs waits (Giving::answer). So what a node holds in
// memory for others does not grow with the nodes that ask at once (a batch gone, one node left holding a log many go
// by). Each class has a room of its own, and what is read for it is given to its askers alone: what a lower one is given
// leaves only when nothing of a higher waits, and in one room, or given of one copy, it would keep a higher's from being
// read. A value asked for as of two classes is read for each: a read takes a small part of the time to leave.
//
// A value read is held while a piece of it waits for the link up, and a while after the last left (Timing::read_kept):
// one of them lost is asked for again by then, and given with nothing read again. Longer it would keep another from
// being read, and asked for again it is read again.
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
#include "protocol/exchange/values.h"

namespace protocol {

class Reads {
public:
	using Bytes = Values::Bytes;
	// longest: the bytes of the longest value it reads (a range of the weights; no value of a step is longer). As many
	// bytes as so many of the longest are read or held at once for a class, and as one of them for what is only one more
	// copy. Two: while one leaves by the link up the next is read, so that neither the link nor the storage, whichever is
	// the slower, waits for the other; of shorter values as many as take that room, for each is held a while after it left.
	// One, of values longer than that (a checkpoint), which take a small part of the time to read that they take to leave
	static constexpr uint64_t two = 2;
	explicit Reads(uint64_t longest, uint64_t at_once = two) : longest(longest + value_held), at_once(at_once) {}
	uint64_t most(Class c) const { return (c == Class::spare ? 1 : at_once) * longest; }

	// n is asked for as of this class, and not held for it: to be read in its turn, if it is not
	void ask(const Name &n, Class of, uint64_t now)
	{
		if (begun.count({ of, n }))
			return;
		const auto [it, anew] = waiting.try_emplace({ of, n });
		it->second.asked = now;
		if (anew)
			turns.emplace(std::pair{ of, it->second.turn = asks++ }, n);
	}
	// What is over goes, and what may be read then is put to the storage by read(n, of): what is asked for still, and the
	// storage has (false: it has it no more). An ask not said again for a while is no one's any longer (said_still)
	template <class Read> void next(uint64_t now, const Timing &times, const Link &link, Read &&read)
	{
		let_go(now, times.read_kept(link), times.tick);
		begin([&](const Name &n, Class of, uint64_t asked) { return now - asked <= times.said_still(link) && read(n, of); });
	}
	// What may be read now is put to the storage: read(n, of, asked) does it (asked: when n was last asked for; false: it
	// is not to be read, no one asks for it still or the storage has it no more: it is forgotten). A lower class's when
	// none of a higher waits. One being read takes the room of the longest until it came
	template <class Read> void begin(Read &&read)
	{
		while (!turns.empty()) {
			const Class of = turns.begin()->first.first;
			if (taken[(size_t)of] + longest > most(of))
				return;
			const Name n = turns.begin()->second;
			const uint64_t asked = waiting.at({ of, n }).asked;
			turns.erase(turns.begin());
			waiting.erase({ of, n });
			bool on_its_way = false;	// (for another class: it comes for both)
			being_read(n, [&](auto) { on_its_way = true; });
			if (!on_its_way && !read(n, of, asked))
				continue;
			begun[{ of, n }];
			taken[(size_t)of] += longest;
		}
	}
	// the storage answered: it is held for each class it was being read for, and its askers are to be given it (came); or
	// it could not be read. (One that is not of these was read for another: nothing)
	void came(const Name &n, const Bytes &bytes, uint64_t now)
	{
		bool any = false;
		being_read(n, [&](auto it) {
			uint64_t &room = taken[(size_t)it->first.first];
			room = room - longest + bytes->size() + value_held;
			it->second.bytes = Bytes(bytes.get(), [bytes](const std::vector<char> *) {});	// (its own count of who holds it)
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
	std::vector<Name> take_came() { return std::exchange(came_, {}); }	// those that came since the last call
	Bytes held(const Name &n, Class of) const	// for askers of this class
	{
		const auto it = begun.find({ of, n });
		return it == begun.end() ? nullptr : it->second.bytes;
	}
	bool held(const Name &n) const	// ... of any
	{
		return held(n, Class::step) || held(n, Class::bulk) || held(n, Class::spare);
	}
	void gave(const Name &n, Class of, uint64_t now)	// pieces of one held are given
	{
		if (const auto it = begun.find({ of, n }); it != begun.end()) {
			it->second.given = true;
			it->second.used = now;
		}
	}
	// Those of which no piece waited for the link up for so long go (kept; none of whose pieces waits shares the bytes),
	// and at once those of which none was given. They are looked at once every so often (every), not each time: what a
	// look finds waiting left by the next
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
	const uint64_t longest, at_once;	// (longest: with what a value held costs besides its bytes)
	using Of = std::pair<Class, Name>;
	struct Waits {
		uint64_t turn = 0, asked = 0;
	};
	std::map<Of, Waits> waiting;
	std::map<std::pair<Class, uint64_t>, Name> turns;	// of those: by class, the first asked first
	struct Read {
		Bytes bytes;		// none: it is being read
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
	std::array<uint64_t, classes> taken = {};	// the room those of `begun` take, by class
	uint64_t looked = 0;	// when let_go last looked at them
	uint64_t asks = 0;
	std::vector<Name> came_;
};

}	// namespace protocol
