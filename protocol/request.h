// A request as a node has it (RequestState, NodeProtocol::requests): its state on the compute side, the step
// being computed, what the node knows of the request, the values and tokens it keeps (Value, Token), what it heard
// of the other nodes (Peer), what it waits for and the answers to its pulls (Answer), the state given and asked
// for, its clients, its checkpoints.
#pragma once
#include <cstdint>
#include <map>
#include <set>
#include <vector>

#include "protocol/request_steps.h"
#include "protocol/msg.h"
#include "protocol/pieces.h"

struct Value {
	std::vector<char> data;
	int32_t pos = 0, T = 0;		// the step's position and tokens
	bool final = false;
	bool again = false;		// a stage's input: the step's Job::again, handed on
	bool mine = false;		// computed here (a sum: this node's partial sum of it was)
	uint64_t born = 0;		// when this node had it
	uint64_t out = 0;		// when its push left this node's link up (as this node reckons)
	std::map<int, uint64_t> sent;	// to whom it went (-1: the stage, by multicast), and when it leaves
					// this node's link up: on its way until then, it is not sent to them again
	std::set<int> pushed;		// ... of them, to whom it was pushed (rule L)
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
	bool has_input = false;		// it holds its next step's input (Said::has_input)
	bool getting = false;		// it pulls a checkpoint to take (Said::getting)
	uint64_t at = 0;		// when it was taken
	int32_t mine = NO_STATE;	// this node's own step done then (NO_STATE: its state not usable)
	bool catching = false;		// it said it is catching up (Said::catching)
};

enum Answer : uint8_t {		// of a node that did not give a value pulled from it, as it says itself
	NOT_YET = 1,		// it can still make it, or was never to make it
	PASSED,			// it makes such values, its state is usable and beyond that value: not kept
	NO_HOPE,		// it makes such values and has no usable state
	HAS,			// it has it (NAME_HAVE): its pieces are pulled from one node that has it
	COMING,			// ... and it is on its way from it (NAME_COMING)
};

// one request on this node
struct RequestState {
	uint32_t id = 0;
	uint64_t attempt = 0;
	uint64_t t_attempt = 0;		// when this node took up the attempt
	// catching up (NodeProtocol::catching_up): it took a state, and has not begun a step since whose input it did
	// not pull whole (pulled: the last step whose input it pulled whole) (on); or has, and its record has not said so
	// yet (caught: the next record it tells its neighbours does)
	struct Lag {
		bool on = false, caught = false;
		int32_t pulled = NO_STATE;
	} lag;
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
		int adding = -1;		// ... whose partial sums (or their slice) the compute side is adding
		size_t bytes = 0;		// ... this node's partial sum of it, its bytes
		size_t own = 0;			// ... of them, its own first ones, not added (partial_out)
		bool sliced = false;		// ... in slices (allreduce_in_slices)
		int allreduces_done = 0;	// the step's all-reduces that have their sum: the next all-reduce's number
		std::vector<char> head_rows;	// the head's, on a partner (Layout::head_from): the best of its rows, before
						// its partial sum is made of it and the best of the shards it is the partner of
	} computing;
	// the head (HEAD_ALLREDUCE): on a node of a stage before the last, the step whose head's input its rows are computed
	// on (Compute::head; NO_STATE: none). Of no state: whatever this node holds of the request, a step of it computed
	// or not
	struct Head {
		int32_t step = NO_STATE;
	} head;
	// what it knows of the request
	struct Known {
		bool has_req = false;
		bool too_long = false;		// its request does not fit in Settings::ctx: not taken
		Request req;
		RequestSteps steps;
		int32_t M = -1, last = -1;	// the prompt's steps, the last step (-1: not known)
	} known;
	// R3: what this node made in the last steps_kept steps (each all-reduce's sum, what the stage hands on);
	// what it takes and has not used yet (the next step's input, the other shards' partial sums)
	struct Kept {
		std::map<Name, Value> vals;
		std::map<Name, Coming> coming;	// values it takes, and checkpoints, coming in pieces
		std::map<int32_t, Token> ys;	// every token, by the step that gives it
		int32_t trimmed = NO_STATE;	// how far the last stage was when the values were last gone through
		std::map<int, uint64_t> push_to;	// rule L: the nodes and clients that waited for a value this
						// node made long ago and had none of it (the pushes do not reach them),
						// and until when this node pushes to them
		std::map<Name, std::map<int, bool>> promised;	// the nodes that asked about a value this node makes,
								// before it made it, while on its way to it, and whether
								// they asked for it (WANT_ASK): told when it is made
	} kept;
	// where the other nodes are, as heard
	struct Heard {
		int32_t top = -1;		// the step the last stage has done in this attempt
		std::map<int, Peer> peers;	// their records, at the versions the directory has
		int32_t told_step = -1;		// the latest step a partial sum or a sum of this stage's told of, and
		int told_allreduces = 0;	// how many of its all-reduces have their sum at the node that sent it
		std::map<int, uint64_t> state_asked;	// the nodes of this shard that asked it for a state, and when:
							// catching up until a record of theirs taken later says otherwise
		std::map<int, int64_t> made_by;		// by node: what came from it straight that it made showed it has
							// made every value before this point of the making order
							// (NodeProtocol::making_order) in this attempt
	} heard;
	// waiting for values, and pulling them (R4)
	struct Wait {
		std::vector<Name> block;	// the values it waits for
		uint64_t t_block = 0;
		bool asked_made = false;	// asked about since all of it was known to be made (all_made)
		// questions (pull), by node asked: when its last answer came (0: none to this wait's questions yet), how
		// many questions in a row it has not answered, and whether it was asked before what it waits for came to be
		// known made (asked again once it has answered)
		struct Asked {
			uint64_t answered = 0;
			int unanswered = 0;
			bool again = false;
		};
		std::map<int, Asked> asked;
		// kept from one wait to the next (of what came, not of what is waited for): when a value of each kind last
		// came (a partial sum or sum by its all-reduce, any other by its name)
		std::map<Name, uint64_t> last_in;
		std::map<Name, std::map<int, Answer>> no;	// who answered without it, and how
		// by value, the nodes that said straight (not passed on by another node) that they have it and that none of
		// it is on its way from them (HAS): what they pushed of it to this node came before their answer, or is lost
		// (sender_passed)
		std::map<Name, std::set<int>> said_has;
		uint64_t t_no = 0;		// when that last changed: a dead end waits for the answers to settle
		// a value whose pieces are pulled: from one node at a time (the first of ask_order), the node, when,
		// the pieces missing then, whether it was pulled from that node once more (nothing of it had come), and the
		// nodes pulled from before that gave none
		struct From {
			int node = -1;
			uint64_t t = 0;
			int missing = 0;
			bool again = false;
			bool round = false;	// pulled by piece from every node that can have it, none of it coming since: asked
						// about as a value of which nothing came (pull), its dead end judged alike
			uint64_t heard = 0;	// a checkpoint's pieces: when that node last answered a pull or sent some (checkpoints.cpp)
			std::set<int> tried;
		};
		std::map<Name, From> from;
		std::map<int, uint64_t> pulled_at;	// by node: when this node last pulled from it, not answered yet
		std::map<int, uint64_t> answered_in;	// by node: how long its last answer to a pull took (a record, or
							// the first piece of a value pulled from it), kept from one wait to
							// the next: a node pulled from is waited for that long more
		std::map<Name, uint64_t> coming_until;	// said to be on its way from a node (COMING): until when, by
							// that node's link up, and quiet_ms
		std::map<Name, int> value_from;	// by value (an all-reduce's partial sums as one: in_group), the node last
						// asked for it (WANT_ASK); the others are asked only to say (WANT_SAY)
		bool wide = false;		// a node that makes a value it waits for said it will not: everyone
		uint64_t t_wide = 0;		// pulled from everyone who can have it (since when)
		bool stuck = false;		// a value it waits for is at a dead end
		uint64_t t_unusable = 0;	// when its state last became one that cannot go on
	} wait;
	// the whole state, given and asked for (state transfer)
	struct Transfer {
		std::map<int, int> asked_by;	// who asked for it, and through which node (-1: directly)
		bool snapping = false;		// a snapshot is being taken (for them, or for a checkpoint)
		// D3: to whom it gave its state, which copy (Z(q, step), Name::copy: on its way while given_coming says so)
		std::map<int, Name> given;
		// asking for one: when it last asked, how long it waits to ask again (twice as long each time, up to a
		// poll period), and the nodes of its shard asked (one more each time: one copy comes, not one from each)
		uint64_t t_asked = 0, gap = 0;
		std::set<int> tried;
		// D3: a node said a state is on its way to this one: which node, of which step, until when (it will have
		// left that node's link up, and quiet_ms after)
		int from = -1;
		int32_t step = NO_STATE;
		uint64_t until = 0;
	} transfer;
	// its clients
	struct Clients {
		std::map<int, uint64_t> heard;	// the clients heard of it, and when
		uint64_t last = 0;		// when a client's message about it last got to this node, itself or
						// through other nodes
	} clients;
	// checkpoints (checkpoints.cpp)
	struct Checkpoints {
		int32_t common = -1;		// C3: the greatest common checkpoint its clients told in this attempt
		int32_t below = -1;		// ... and the level below it (two_levels): older checkpoints go (C4)
		int32_t taking = NO_STATE;	// C1: the step whose checkpoint the snapshot being taken is for
		// C2: the holders of this shard's checkpoints its client told it, by step (from the latest poll that
		// told any, of this attempt)
		std::map<int32_t, std::vector<int>> told;
		// C6: the steps of this shard's checkpoints found at a dead end in this attempt, with the holders that
		// said they have not: not taken again until another holder is known
		std::map<int32_t, std::set<int>> dead;
		// C1, this node its shard's pusher: its checkpoints go to the storers off the shard (push_next)
		int32_t push = NO_STATE;	// the one whose copies go now, or went last (push_choose) ...
		std::vector<int> push_left;	// ... to these storers still, in turn (none: its round is over)
		int32_t out = NO_STATE;		// the farthest of which a whole copy has left this node, in this attempt
		struct Copy {
			int32_t step;		// a copy on its way: of this step, ...
			int to;			// ... to this storer, ...
			uint64_t t;		// ... begun then, or the last of it left or was asked then (kept here: what
						// is on its way is forgotten wait_in_ms after it left, D3)
		};
		std::vector<Copy> copies;	// in the order begun
		int push_turn = -1;		// the storer last given a copy: the next is the one after it
	} checkpoints;
	bool over = false;	// its client has every token (POLL_DONE): it keeps the tokens alone, and does nothing more for it
};
