// The values a request's run holds whole in memory: each of the request's values it made, received from another node or
// read from its storage. One way in (put) and one way out (drop). It knows neither who wants a value nor who asked for
// one.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include "protocol/base/names.h"

namespace protocol {

// Memory overhead of one held value besides its bytes: its map entry, its name, its vector's header and malloc's.
constexpr uint64_t value_held = 192;

// Bytes per token of each kind of value a stage makes or takes: the memory budget of a request's values is computed
// from them (Node::held_most).
struct ValueBytes {
	uint64_t sums = 0;		// the sums of one layer's all-reduces (not the PLE layer's own)
	int allreduces = 0;		// how many all-reduces that is
	uint64_t ple_sum = 0;		// the PLE layer's own all-reduce's sum
	uint64_t partial_most = 0;	// the largest partial sum
	uint64_t hand = 0;		// the stage's output, H(g, i)
	uint64_t handoff = 0;		// a partial sum of the handoff (and the handoff's sum, as large)
	uint64_t rows = 0;		// the table rows the stage reads, R(g, i) (0: it reads none)
	// the rows a node reads from its storage for a stage that asks for them: the most over the stages
	uint64_t rows_for_others = 0;
};

// A value's bytes never change once it is held (a name determines its bytes). What is given of a value shares them
// (share) and copies nothing: the pieces waiting on the uplink point into these bytes, which live until the last piece
// has left, whether the value is still held or was dropped.
class Values {
public:
	// Why a value is held, which decides how long. A request or a token is always `run`, whoever puts it (of_run).
	// For any other kind the caller of put says why: one kind of value is held for one reason on one node and for
	// another on the next (table rows: taken to make a step, or read for an asker).
	enum class Kept : uint8_t {
		run,	// the request, of the run the lane computes: as long as its owner
		step,	// a step value, made or taken to make the step: until the step is done (Lane::memory_goes)
		asked,	// made or read for others: while it is asked for, by the time of its last use
	};
	using Bytes = std::shared_ptr<const std::vector<char>>;
	struct Held {
		Bytes shared;
		Kept kept = Kept::step;
		uint64_t used = 0;	// when it was last asked for (Kept::asked; 0: by no one)
		const std::vector<char> &bytes() const { return *shared; }
	};
	// Values that stay and values that go in time (as many as the steps under way take) are kept in separate maps,
	// so that drop and that_go scan what may go without what stays. Which map a value is in follows from its name
	// alone.
	static bool of_run(const Name &n) { return n.kind == Kind::request || n.kind == Kind::token; }

	// changed: where each name is appended when it comes to be held (not when one of its name is replaced) or is
	// dropped, in the order it happens (nullptr: nowhere). What is cached of which values are held is repaired for
	// these names and no other.
	explicit Values(std::vector<Name> *changed = nullptr) : changed_(changed) {}

	// Holds a value, in place of one of its name held before. Returns whether the name is new.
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
		if (fresh && changed_)
			changed_->push_back(n);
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
	// its bytes, shared with whoever gives them (nullptr: not held)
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
	// Drops each value for which gone(name, held) is true, asked in name order. Only those that go in time are
	// asked: a run's stay.
	template <class Gone> void drop(Gone &&gone)
	{
		std::erase_if(go_, [&](const auto &kv) {
			const bool goes = gone(kv.first, kv.second);
			count_ += goes;
			as_[(size_t)kv.second.kept] -= goes;
			if (goes && changed_)
				changed_->push_back(kv.first);
			return goes;
		});
	}
	// Version: one more each time a value is put (new, or in place of one of its name) or dropped. While it is the
	// same, which values are held, and why each, is the same.
	uint64_t count() const { return count_; }
	// how many it holds for that reason
	size_t held_as(Kept kept) const { return as_[(size_t)kept]; }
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
	std::vector<Name> *changed_;
	uint64_t count_ = 0;
	size_t as_[3] = {};	// by Kept
};

}	// namespace protocol
