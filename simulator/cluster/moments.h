// The moments of a run a fault can be aimed at (faults.h). What the protocol has to bear is a fault while a decision
// that nothing takes back is made on what was so a moment ago: so the moments are the decisions', each as it begins to
// gather what it goes by (before) and as it is made (after). They are seen from outside, by what a node says after an
// input and said before it, and by the tokens a requester has: the protocol is asked for nothing and told nothing.
//
// A node that turns to another request goes by the queue, as every node does: the first that does so decided it, the others
// follow.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "protocol/node/node.h"

namespace simulator {

// what a node says: of itself, and of its lane the request it computes and its record
struct NodeSays {
	protocol::Self self;
	protocol::RequestId request;
	protocol::LaneRecord rec;
	NodeSays() = default;
	explicit NodeSays(const protocol::Node &k) : self(k.self()), request(k.request()), rec(k.record()) {}
};

// The decisions, by the name a fault is given them by. What a node judges of another, that it is absent, no one says:
// it is seen in what follows from it (a node gone to another shard)
enum class Decision {
	begin,		// a request is begun with, by the first node to compute it; before: its requester starts to ask
	evict,		// a node goes from a request that lacks a token to one before it
	replay,		// a node begins to compute its shard's steps from the first, some of them in its log: it was started
			// again, or went there, its weights loaded
	leave,		// a node leaves its shard, for another
	done,		// a requester has its last token; before: all but the last
	token,		// a requester has one more token: the run's own clock
};

struct Moment {
	Decision of = Decision::token;
	bool made = true;	// (false: before)
	int node = -1;		// the node that decides or goes (-1: a requester's)
	int shard = -1;		// the shard it is of: whose nodes it was decided by, or that is left (-1: none more than another)
	int needs = -1;		// ... and the shard of which something stored is needed next
	bool operator==(const Moment &) const = default;
	static std::optional<std::pair<Decision, bool>> named(const std::string &name);	// "after-leave": which (none: none such)
	std::string str() const;
};

class Moments {
public:
	using Then = std::function<void(const Moment &)>;
	// then, once, as the k-th (from 1) of these comes
	void at(Decision of, bool made, int k, Then then) { waiting.emplace(Key{ of, made, k }, std::move(then)); }
	Then each;	// ... and at every one (none: nothing)

	// what is seen: node n after an input (put_off: the request it computed waits in the queue
	// there, behind the one it computes now); a requester,
	// before and after one
	void node(int n, const NodeSays &before, const NodeSays &now, bool put_off);
	void asks() { comes({ Decision::begin, false }); }
	void tokens(size_t before, size_t now, size_t all);
	int times(Decision of) const	// it was made, so far
	{
		const auto c = count.find({ of, true });
		return c != count.end() ? c->second : 0;
	}

private:
	struct Key {
		Decision of;
		bool made;
		int k;
		auto operator<=>(const Key &) const = default;
	};
	std::multimap<Key, Then> waiting;
	std::map<std::pair<Decision, bool>, int> count;
	std::set<protocol::RequestId> begun;
	std::set<std::pair<protocol::RequestId, protocol::RequestId>> evicted;	// the requests a node put off, each with the one it went to
	void comes(const Moment &m);
};

}	// namespace simulator
