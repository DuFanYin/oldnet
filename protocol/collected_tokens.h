// The tokens of a request as one who collects them has them (CollectedTokens): its coordinator, which hands them on to the
// requester, and the requester. Both take them as they come, by number, and pull those they lack by name.
#pragma once
#include <cstddef>
#include <cstdint>
#include <map>
#include <vector>

namespace protocol {

// By number (0: the first generated): those in order from the first and when each came; those that came out of order
// wait for the ones before them. A token, once had, never changes.
class CollectedTokens {
public:
	struct Came {		// what a token that came did
		bool fresh;	// it is new; if not, the one it had:
		int32_t had;
		size_t from;	// how many it had in order before: out()[from ...] came in order with it
	};

	// n_gen: the tokens to generate; have: those had from the start (a coordinator that takes the role over: those the
	// nodes hold), have_at: when each came (none: at start)
	explicit CollectedTokens(int n_gen, std::vector<int32_t> have = {}, std::vector<uint64_t> have_at = {});

	const std::vector<int32_t> &out() const { return out_; }	// those in order from the first
	const std::vector<uint64_t> &came_at() const { return came_at_; }	// when each came
	uint64_t last_came() const { return last_came_; }
	uint64_t pulled_at() const { return t_want; }	// when it last pulled those it lacks
	bool done() const { return (int)out_.size() >= n_gen_; }
	// it lacks a token earlier than one it has: that one's push was lost
	bool lacks_earlier() const { return !out_of_order.empty() && out_of_order.rbegin()->first > (int)out_.size(); }
	// the tokens it lacks next, by number: of the next 8, those it has not
	std::vector<int> missing() const;

	void start(uint64_t t);	// collecting starts: the tokens it has came then, unless it was told when
	Came came(int k, int32_t tok, uint64_t now);	// token k came, `tok`
	void pulled(uint64_t now) { t_want = now; }

private:
	const int n_gen_;
	std::map<int, int32_t> out_of_order;
	std::vector<int32_t> out_;
	std::vector<uint64_t> came_at_;
	uint64_t last_came_ = 0, t_want = 0;
};

}	// namespace protocol
