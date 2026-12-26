// The values a node holds whole: of a request's run, each of the request's values it made, took of another or read of
// its storage; of the process, the ranges of weights it read for others; of a coordinator, the request it takes in.
// One way in (put) and one way out (drop): whatever comes to be held comes by the one, and nothing goes but by the
// other. It knows neither who wants a value nor who asked for one.
//
// A value's bytes are never other once it is held (a name's bytes are the same whenever). What is given of it shares
// them (share) and copies none: the pieces that wait for the link up (Uplink) are of these bytes, which are there until
// the last of them left, the value held meanwhile or dropped.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// what a value held costs besides its bytes: its entry in the node's map, its name, its vector's header and malloc's
constexpr uint64_t value_held = 192;

// A token's bytes of each kind of value a stage makes or takes: what a node holds of a request's values at most is
// reckoned by them (Node::held_most)
struct ValueBytes {
	uint64_t sums = 0;		// a layer's all-reduces' sums (but the PLE layer's own)
	int allreduces = 0;		// ... how many they are
	uint64_t ple_sum = 0;		// the PLE layer's own all-reduce's sum
	uint64_t partial_most = 0;	// the largest partial sum
	uint64_t hand = 0;		// what the stage hands on, H(g, i)
	uint64_t handoff = 0;		// a partial sum of the handoff (and the handoff's sum, as large)
	uint64_t rows = 0;		// the tables' rows the stage reads, R(g, i) (none: it reads none)
	uint64_t rows_for_others = 0;	// the rows a node reads of its storage for a stage that asks them, the most of a stage's
};

class Values {
public:
	// Why a value is held, which says how long. The request and its tokens are a run's, whoever puts them (of_run). Of
	// any other kind whoever puts it says: a kind of value is held for one reason on one node and for another on the
	// next (the tables' rows: taken to make a step, or read for who asked)
	enum class Kept : uint8_t {
		run,	// the request and its tokens: as long as the run
		step,	// a step's, made or taken to make it: until the step is done (Lane::memory_goes)
		asked,	// made or read for others, and a snapshot whole: while it is asked for, by the time
	};
	using Bytes = std::shared_ptr<const std::vector<char>>;
	struct Held {
		Bytes shared;		// its bytes
		Kept kept = Kept::step;
		uint64_t used = 0;	// when it was last asked for (Kept::asked; 0: by no one)
		const std::vector<char> &bytes() const { return *shared; }
	};
	// A run's values grow with the request, a token a step, and none goes while the run is; the others go in time, and
	// are as many as the steps under way take. They are held apart, so that what may go is gone through without what
	// stays (drop, that_go): by its name alone, a value is among the one or the others
	static bool of_run(const Name &n) { return n.kind == Kind::request || n.kind == Kind::token; }

	// notes: it says which names it came to hold or dropped (changed), to an owner that takes the list each time
	explicit Values(bool notes = false) : notes(notes) {}

	// a value comes to be held (in place of one of its name held before). Whether it is new: none of its name was held
	bool put(const Name &n, std::vector<char> &&bytes, Kept kept, uint64_t used = 0)
	{
		if (of_run(n))
			kept = Kept::run;
		const auto [it, fresh] = among(n).try_emplace(n);
		if (!fresh)
			as_[(size_t)it->second.kept]--;
		it->second = Held{ std::make_shared<const std::vector<char>>(std::move(bytes)), kept, used };
		as_[(size_t)kept]++;
		count_++;
		if (fresh && notes)
			changed_.push_back(n);
		return fresh;
	}
	const Held *held(const Name &n) const
	{
		const std::map<Name, Held> &m = among(n);
		const auto it = m.find(n);
		return it == m.end() ? nullptr : &it->second;
	}
	const std::vector<char> *get(const Name &n) const
	{
		const Held *h = held(n);
		return h ? h->shared.get() : nullptr;
	}
	// its bytes, to give: shared with who takes them (null: not held)
	Bytes share(const Name &n) const
	{
		const Held *h = held(n);
		return h ? h->shared : nullptr;
	}
	// it was asked for now
	void asked(const Name &n, uint64_t now)
	{
		std::map<Name, Held> &m = among(n);
		if (const auto it = m.find(n); it != m.end())
			it->second.used = now;
	}
	// the values `gone` says go, each asked in the order of the names: of those that go in time (a run's stay)
	template <class Gone> void drop(Gone &&gone)
	{
		std::erase_if(go_, [&](const auto &kv) {
			const bool goes = gone(kv.first, kv.second);
			count_ += goes;
			as_[(size_t)kv.second.kept] -= goes;
			if (goes && notes)
				changed_.push_back(kv.first);
			return goes;
		});
	}
	// how many times a value came (anew, or in place of one of its name) or went: which values are held, and why each,
	// is as it was while this is
	uint64_t count() const { return count_; }
	// how many it holds for that reason
	size_t held_as(Kept kept) const { return as_[(size_t)kept]; }
	// The names whose being held changed since the last call (held for the first time, or dropped), in the order it
	// happened: what follows from which values are held is made again for these names, and for no other
	std::vector<Name> changed() { return std::exchange(changed_, {}); }
	const std::map<Name, Held> &that_go() const { return go_; }	// those not a run's, by name
	uint64_t bytes() const
	{
		uint64_t b = 0;
		for (const std::map<Name, Held> *m : { &run_, &go_ })
			for (const auto &[n, h] : *m)
				b += h.bytes().size();
		return b;
	}

private:
	std::map<Name, Held> run_, go_;	// a run's; those that go in time
	std::map<Name, Held> &among(const Name &n) { return of_run(n) ? run_ : go_; }
	const std::map<Name, Held> &among(const Name &n) const { return of_run(n) ? run_ : go_; }
	bool notes;
	std::vector<Name> changed_;
	uint64_t count_ = 0;
	size_t as_[3] = {};	// by Kept
};

}	// namespace protocol
