// Picking one node among candidates that are alike: by a rank each is given (Choice), or the next after the one asked
// last (NextInTurn). Both take the candidates one at a time, in the candidates' order, and keep no list of all of them.
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace protocol {

struct Classified {
	int32_t node = -1;	// -1: none
	int kind = 0;
};

// Keeps the candidates of the greatest kind seen (0: not a candidate) and takes one of them: the node asked last while
// it is one of them, so that a value keeps coming from one node; else the asker's own (its counterpart), so that the
// askers of a value each ask a different node; else the one at index `turn` modulo their number, which spreads the
// askers whose own will not do over the rest.
class Choice {
public:
	// asked_last: the node asked last; own: the asker's own (-1: none)
	Choice(int32_t asked_last, int32_t own) : asked_last(asked_last), own(own) {}
	void add(int32_t x, int of)
	{
		if (of == 0 || of < kind)
			return;
		if (of > kind) {
			kind = of;
			last_is_one = false;
			best.clear();
		}
		last_is_one = last_is_one || x == asked_last;
		best.push_back(x);
	}
	Classified take(uint32_t turn) const
	{
		if (best.empty())
			return { -1, kind };
		return { last_is_one ? asked_last : std::find(best.begin(), best.end(), own) != best.end() ? own : best[turn % best.size()], kind };
	}
	// As above, but where neither the node asked last nor the asker's own is taken: the one with the least
	// gives(x), the first such from index `turn` on.
	template <class Gives> Classified take(uint32_t turn, Gives &&gives) const
	{
		Classified c = take(turn);
		if (c.node < 0 || c.node == asked_last || c.node == own)
			return c;
		for (size_t k = 1; k < best.size(); k++)
			if (const int32_t x = best[(turn + k) % best.size()]; gives(x) < gives(c.node))
				c.node = x;
		return c;
	}

private:
	const int32_t asked_last, own;
	int kind = 0;
	bool last_is_one = false;	// the node asked last is of the greatest kind
	std::vector<int32_t> best;	// those of that kind
};

// Round-robin: the first candidate that may be asked after `last`, wrapping to the first. If `last` is not a candidate,
// from `hint` on; if that is none either, from index turn modulo n on.
class NextInTurn {
public:
	NextInTurn(int32_t last, int32_t hint, uint32_t turn, size_t n) : last(last), hint(hint), at(n ? turn % n : 0) {}
	void add(int32_t x, bool ok)	// ok: x may be asked
	{
		seen_hint = seen_hint || x == hint;
		if (ok) {
			keep(first, x);
			if (seen_last)
				keep(after_last, x);
			if (seen_hint)
				keep(from_hint, x);
			if (i >= at)
				keep(from_turn, x);
		}
		seen_last = seen_last || x == last;
		i++;
	}
	int32_t take() const	// -1: none may be asked
	{
		const int32_t x = seen_last ? after_last : seen_hint ? from_hint : from_turn;
		return x >= 0 ? x : first;
	}

private:
	const int32_t last, hint;
	const size_t at;
	size_t i = 0;
	bool seen_last = false, seen_hint = false;
	int32_t first = -1, after_last = -1, from_hint = -1, from_turn = -1;
	static void keep(int32_t &of, int32_t x) { of = of < 0 ? x : of; }
};

}	// namespace protocol
