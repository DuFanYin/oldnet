// The values a node holds whole: of a request's run, each of the request's values it made, took of another or read of
// its storage; of the process, the ranges of weights it read for others; of a coordinator, the request it takes in.
// One way in (put) and one way out (drop): whatever comes to be held comes by the one, and nothing goes but by the
// other. It knows neither who wants a value nor who asked for one.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/names.h"

namespace protocol {

class Values {
public:
	// Why a value is held, which says how long. Whoever puts it says: a kind of value is held for one reason on one
	// node and for another on the next (the tables' rows: taken to make a step, or read for who asked)
	enum class Kept : uint8_t {
		run,	// the request and its tokens: as long as the run
		step,	// a step's, made or taken to make it: by the retention, on the node's own record
		asked,	// made or read for others, and a snapshot whole: while it is asked for, by the time
	};
	struct Held {
		std::vector<char> bytes;
		Kept kept = Kept::step;
		uint64_t used = 0;	// when it was last asked for (Kept::asked; 0: by no one)
	};

	// a value comes to be held (in place of one of its name held before). Whether it is new: none of its name was held
	bool put(const Name &n, std::vector<char> &&bytes, Kept kept, uint64_t used = 0)
	{
		const auto [it, fresh] = held_.try_emplace(n);
		it->second = Held{ std::move(bytes), kept, used };
		return fresh;
	}
	const Held *held(const Name &n) const
	{
		const auto it = held_.find(n);
		return it == held_.end() ? nullptr : &it->second;
	}
	const std::vector<char> *get(const Name &n) const
	{
		const Held *h = held(n);
		return h ? &h->bytes : nullptr;
	}
	// it was asked for now
	void asked(const Name &n, uint64_t now)
	{
		if (const auto it = held_.find(n); it != held_.end())
			it->second.used = now;
	}
	// the values `gone` says go, each asked in the order of the names
	template <class Gone> void drop(Gone &&gone)
	{
		std::erase_if(held_, [&](const auto &kv) { return gone(kv.first, kv.second); });
	}
	const std::map<Name, Held> &all() const { return held_; }
	uint64_t bytes() const
	{
		uint64_t b = 0;
		for (const auto &[n, h] : held_)
			b += h.bytes.size();
		return b;
	}

private:
	std::map<Name, Held> held_;
};

}	// namespace protocol
