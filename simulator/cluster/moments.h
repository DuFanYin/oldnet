// The moments of a run a fault can be aimed at (faults.h). What the protocol has to bear is a fault while a decision
// that nothing takes back is made on what was so a moment ago: so the moments are the decisions', each as it begins to
// gather what it goes by (before) and as it is made (after). They are seen from outside, by what a node says after an
// input and said before it, and by the tokens a requester has: the protocol is asked for nothing and told nothing.
//
// What every node is told of a lane is one writer's (Told), so the first node that says it decided it; one that says it
// later heard of it.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "protocol/node.h"

namespace simulator {

// what a node says: of itself, and by lane what it is told and its record
struct NodeSays {
	protocol::Self self;
	bool leaving = false;	// it is to go to another shard (Node::leaving)
	std::vector<protocol::Told> told;
	std::vector<protocol::LaneRecord> rec;
	std::vector<uint64_t> asking_since;	// a coordinator's (Coordinator::asking_since)
	NodeSays() = default;
	explicit NodeSays(const protocol::Node &k) : self(k.self()), leaving(k.leaving())
	{
		for (int l = 0; l < k.lanes(); l++) {
			told.push_back(k.told(l));
			rec.push_back(k.record(l));
			asking_since.push_back(k.asking_since(l));
		}
	}
};

// The decisions, by the name a fault is given them by. What a node judges of another, that it is absent, no one says:
// it is seen in what follows from it (a role taken over, a node sent to a shard, a recomputation)
enum class Decision {
	admit,		// a request into a lane; before: its requester starts to ask
	evict,		// ... into the lane of one not done
	recompute,	// a new attempt; before: the coordinator begins to ask what each storage holds
	stuck,		// a node says it cannot go on
	follow,		// a node goes over to a new attempt
	watermark,	// the low watermark raised
	checkpoint,	// a checkpoint completed; before: one is chosen to be completed
	drop,		// a node hears a later checkpoint is completed, and drops those before it
	leave,		// a node leaves its shard, for another or with the role; before: it is told to go
	take_over,	// a node takes the coordinator's role; before: it hears no coordinator any more
	step_down,	// ... gives it up
	done,		// a requester has its last token; before: all but the last
	token,		// a requester has one more token: the run's own clock
};

struct Moment {
	Decision of = Decision::token;
	bool made = true;	// (false: before)
	int node = -1;		// the node that decides or goes (-1: a requester's: whoever holds the role)
	int shard = -1;		// the shard it is of: whose nodes it was decided by, or that is left (-1: none more than another)
	int needs = -1;		// ... and the shard of which something stored is needed next
	bool operator==(const Moment &) const = default;
	static std::optional<std::pair<Decision, bool>> named(const std::string &name);	// "before-recompute": which (none: none such)
	std::string str() const;
};

class Moments {
public:
	using Then = std::function<void(const Moment &)>;
	// then, once, as the k-th (from 1) of these comes
	void at(Decision of, bool made, int k, Then then) { waiting.emplace(Key{ of, made, k }, std::move(then)); }
	Then each;	// ... and at every one (none: nothing)

	// what is seen: node n after an input; a requester, before and after one
	void node(int n, const NodeSays &before, const NodeSays &now);
	void asks() { comes({ Decision::admit, false }); }
	void tokens(size_t before, size_t now, size_t all);

private:
	struct Key {
		Decision of;
		bool made;
		int k;
		auto operator<=>(const Key &) const = default;
	};
	std::multimap<Key, Then> waiting;
	std::map<std::pair<Decision, bool>, int> count;
	std::vector<protocol::Told> furthest;	// by lane: what the nodes said they were told, joined
	int stuck_on = -1;			// the shard a node was last stuck on
	void comes(const Moment &m);
};

}	// namespace simulator
