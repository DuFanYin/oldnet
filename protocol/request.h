// A request as a node has it (RequestState, NodeProtocol::requests): its state on the compute side, the step
// being computed, what the node knows of the request, the values and tokens it keeps (Value, Token), what it heard
// of the other nodes (Peer), what it waits for and the answers to its pulls (Answer), the state given and asked
// for, its clients, its checkpoints.
#pragma once
#include <cstdint>
#include <map>
#include <vector>

#include "protocol/division.h"
#include "protocol/msg.h"

struct Value {
	std::vector<char> data;
	int32_t pos = 0, T = 0;		// the step's position and tokens
	bool final = false;
	bool again = false;		// a stage's input: the step's Job::again, handed on
	bool mine = false;		// computed here (a sum: this node's partial sum of it was)
	uint64_t born = 0;		// when this node had it
	uint64_t out = 0;		// when its push left this node's link up (as this node reckons)
	std::map<int, uint64_t> sent;	// to whom it went (-1: the stage, by multicast), and when it
					// should be there: it is not sent to them again before
};

struct Token {
	int32_t token = NO_TOKEN;
	bool mine = false;
	uint64_t born = 0;
	uint64_t made = 0;		// the attempt in which the last stage is known to have done the step
};

// what another node said of a request (its record). Kept while the directory has that record's version
// (NodeProtocol::learn): another version means the node has since moved, restarted or loaded its shard,
// and holds no state of that time; so the node's shard in the directory is the one it said this on.
struct Peer {
	uint64_t attempt = 0;
	int32_t done = NO_STATE;
	bool usable = false;
};

enum Answer : uint8_t {		// of a node that did not give a value pulled from it, as it says itself
	NOT_YET = 1,		// it can still make it, or was never to make it
	PASSED,			// it makes such values, its state is usable and beyond that value: not kept
	NO_HOPE,		// it makes such values and has no usable state
};

// one request on this node
struct RequestState {
	uint32_t id = 0;
	uint64_t attempt = 0;
	// its state on the compute side
	struct State {
		bool held = false;
		int32_t done = -1;		// the last step done (-1: the empty state)
		int32_t n_past = 0;		// the position after it
		uint32_t version = 0;
	} state;
	// the step being computed
	struct Computing {
		bool on = false;
		int32_t step = -1, pos = 0, T = 0;
		bool final = false, again = false;
		std::vector<int32_t> tokens;
		int allreduce = -1;		// the all-reduce whose partial sums are waited for (-1: none)
		int adding = -1;		// ... whose partial sums the compute side is adding
		int allreduces_done = 0;	// the step's all-reduces that have their sum: the next all-reduce's number
	} computing;
	// what it knows of the request
	struct Known {
		bool has_req = false;
		bool too_long = false;		// its request does not fit in Settings::ctx: not taken
		Request req;
		Division div;
		int32_t M = -1, last = -1;	// the prompt's steps, the last step (-1: not known)
	} known;
	// R3: what this node made in the last steps_kept steps (each all-reduce's sum, what the stage hands on);
	// what it takes and has not used yet (the next step's input, the other shards' partial sums)
	struct Kept {
		std::map<Name, Value> vals;
		std::map<int32_t, Token> ys;	// every token, by the step that gives it
		int32_t trimmed = NO_STATE;	// how far the last stage was when the values were last gone through
		uint64_t push_until = 0;	// a value computed long ago was pulled: its pushes are not arriving
	} kept;
	// where the other nodes are, as heard
	struct Heard {
		int32_t top = -1;		// the step the last stage has done in this attempt
		std::map<int, Peer> peers;	// their records, at the versions the directory has
		int32_t told_step = -1;		// the latest step a partial sum or a sum of this stage's told of, and
		int told_allreduces = 0;	// how many of its all-reduces have their sum at the node that sent it
	} heard;
	// waiting for values, and pulling them (R4)
	struct Wait {
		std::vector<Name> block;	// the values it waits for
		uint64_t t_block = 0, t_pulled = 0, gap = 0;	// gap: between two pulls from everyone
		std::map<Name, std::map<int, Answer>> no;	// who said no to each, and how
		uint64_t t_no = 0;		// when that last changed: a dead end waits for the answers to settle
		bool wide = false;		// a node that makes a value it waits for said it will not: everyone
		uint64_t t_wide = 0;		// pulled from everyone who can have it (since when)
		bool stuck = false;		// a value it waits for is at a dead end
		uint64_t t_unusable = 0;	// when its state last became one that cannot go on
	} wait;
	// the whole state, given and asked for (state transfer)
	struct Transfer {
		std::map<int, int> asked_by;	// who asked for it, and through which node (-1: directly)
		bool snapping = false;		// a snapshot is being taken (for them, or for a checkpoint)
		uint64_t t_asked = 0;		// when this node last asked the nodes of its shard for theirs
	} transfer;
	// its clients
	struct Clients {
		std::map<int, uint64_t> heard;	// the clients heard of it, and when
		uint64_t last = 0;		// when a client's message about it last got to this node, itself or
						// through other nodes
	} clients;
	// checkpoints (checkpoints.cpp)
	struct Checkpoints {
		int32_t common = -1;		// C3: the greatest common checkpoint its clients told in this attempt: older
						// checkpoints go (C4)
		int32_t taking = NO_STATE;	// C1: the step whose checkpoint the snapshot being taken is for
	} checkpoints;
	bool over = false;	// its client has every token (POLL_DONE): it keeps the tokens alone, and does nothing more for it
};
