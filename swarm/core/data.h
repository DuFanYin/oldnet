// The data plane (the design notes, sections 8 and 101): a seat's sequences and steps, split
// layers' syncs, the passes between seats, the owner and its client, copies following their primary.
// It reads the view and this node's role (Membership) and changes neither; Membership tells it when
// the role changes (on_role) and asks it for snapshots, and for what it has of the sequences (have,
// compare) when two primaries of one seat meet.
//
// What keeps a sequence going is one rule, the pull: whoever waits for something asks the node it
// waits on, again and again at a fixed rate, and the node asked answers from what it has. The client
// asks the owner (MSG_RESUME); the owner the seats with rows of the head, for their tokens; a seat
// the seat before it, for its input; a seat its group, for a sync's parts (MSG_RESEND); a copy its
// primary, for the state. A primary keeps the last messages it sent each seat and sends again those
// beyond what the asker says it has (MSG_NEED): where a node is, is its own word; that a message
// went to it is not (it may not have been the seat's primary yet). Nothing is pushed again on a
// guess, and nothing is given up on a clock. The one fallback: a primary told that the oldest step
// kept for it is beyond its state (a gap: more was lost than is kept, or the seat was claimed and
// its state is gone) asks the owner to compute the sequence again from its start, and keeps asking
// until the round changes; the owner starts a round when every seat says it has a primary to compute
// it (the owner waits on all of them: it asks them all). If the steps it lacks went to another node,
// that node is asked first whether it has the seat's state (Membership::rival): a sequence is
// computed again only when those asked say its state is nowhere.
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "swarm/net/wire.h"

struct Core;
struct Role;				// view.h

constexpr int UBATCH_TOKENS = 512;		// a prompt is computed in pieces of this many (llama.cpp's ubatch)
constexpr size_t MAX_DATAGRAM_BYTES = 65000;	// header and data of one multicast message, at most
constexpr size_t KEEP_STEPS = 8;		// messages kept per (seat, sequence) to send again. A copy that
						// takes over is 3 steps behind at most (the one its primary was
						// computing, the one held here and not applied, one whose state
						// was on its way); the rest is slack. A primary further behind
						// finds a gap, and the sequence is computed again
constexpr uint64_t RESEND_NS = 50000000;	// a rate: a sync's part not in is asked for again, every
constexpr uint64_t WAIT_BEATS = 20;		// a rate: a node waiting this long asks again, every (and has
						// the seat it waits on looked at)
constexpr uint64_t CLIENT_BEATS = 50;		// the owner without its client this long gives no new steps
constexpr uint64_t KEEPALIVE_BEATS = 5;		// the owner to its client
constexpr uint16_t AGAIN = 1;			// flags of a step's input: sent again (the step was given the
						// seat before: its group sent that step's parts already)
constexpr uint16_t GAP = 2;			// ... its header alone: the oldest step kept for the seat; a
						// node that is behind it cannot go on from what is kept (its
						// data: the node the steps went to, int32, -1 none)
constexpr uint16_t NEED_STATE = 1;		// flags of MSG_NEED: from a follower, to its own seat's primary:
						// the sequences it is out of step with are sent whole
						// (MSG_SNAPSHOT)

// a step for the compute side
struct Job {
	uint32_t seq = 0;
	uint64_t round = 0;
	uint32_t step = 0;		// the step's number (tokens generated before it)
	int32_t pos = 0;		// the position it starts at: the state's (the compute side checks)
	int T = 0;			// tokens
	std::vector<int32_t> tokens;	// the T token ids
	std::vector<char> hidden;	// the state from the seat before (none for group 0)
	bool final = true;		// a prompt's last piece or a decode step (the head runs)
	bool head_only = false;		// a pipeline's seat with rows of the head only (no state)
	bool pack = false;		// give what the copies need to follow it (Done::packed)
	bool again = false;		// the core's own: the step was given this seat before (AGAIN)
};

// what a step gave
struct Done {
	bool left = false;		// left half done (Io::abort): nothing came out
	bool out_of_step = false;	// refused: the state was not at the job's position
	std::vector<char> hidden;	// for the next seat, unless the head ran
	bool has_token = false;		// the seat's rows of the head: its best token and its logit
	int32_t token = -1;
	float logit = 0;
	std::vector<char> packed;	// Job::pack: for the copies (MSG_STATE): the T tokens first
};

// what a node has of one sequence, as it tells the node it waits on (MSG_NEED) or a node doing the
// same seat (Data::have): the round, and how far it is
struct Have {
	uint32_t seq = 0;
	uint32_t step = 0;		// the owner, of the head's seats: the step whose token it waits for
	uint64_t round = 0;
	int32_t pos = 0;		// the state's position; LOST: the state is gone or out of step
					// (nothing of this round is of use); ENDED: the sequence ended
	int32_t pad = 0;
	static constexpr int32_t LOST = INT32_MAX - 1, ENDED = INT32_MAX;
};
static_assert(sizeof(Have) == 24, "a Have is 24 bytes on the wire");
std::vector<char> pack_have(const std::vector<Have> &h);
std::vector<Have> unpack_have(const char *d, size_t len);
// a message kept for a seat is sent again to a node that has `h` of its sequence (none: nothing of
// it) if it is of a newer round, or of that round, of that step or a later one, and reaches beyond
// the node's position
bool beyond(const MsgHeader &kept, const Have *h);
// a's sequences against b's, both of one seat: 1 a is ahead (further in one, behind in none), -1
// behind, 0 neither (the same, or each ahead in one). A sequence one side does not list counts as
// not begun; one out of step, as at its start.
int compare_have(const std::vector<Have> &a, const std::vector<Have> &b);

// one sequence (a request) on this node
struct Seq {
	uint64_t round = 0;
	int32_t n_past = 0;		// the state's position, once the jobs given are done
	bool has_state = false;		// the compute side holds a state for it
	uint64_t heard = 0;		// the last input of it, step done, or ask for it
	// a copy: its primary's last step, applied when the next comes
	Msg pending;
	bool has_pending = false;
	// out of step: the state is gone, or not where the steps coming need it. A primary: it has
	// asked for the sequence to be computed again and waits for the round to change; a follower:
	// it asks its primary for the state
	bool unsynced = false;
	int went = -1;			// ... a primary: the node the steps it lacks went to, as the seat
					// before said (GAP): asked before the owner is (Membership::rival)
	// the owner, and the copies of seat 0 (the record): the client's address, the prompt, the
	// tokens given so far, how many to give
	std::string client_ip;
	int client_port = 0;
	std::vector<int32_t> prompt, out;
	uint32_t n_gen = 0;
	std::vector<int32_t> todo;	// group 0's primaries: the prompt's pieces still to compute
	// the owner: the step it collects tokens for, the seats that answered, the best token; the
	// outputs the client has
	uint32_t generated = 0;
	std::set<int32_t> got;
	int32_t best = -1;
	float best_logit = 0;
	uint32_t pushed = 0;
};

// split layers' syncs: the parts in, the last summed, the parts sent (for asks), the sync waited on
struct Sync {
	std::map<std::tuple<uint32_t, int32_t, uint32_t>, std::vector<Msg>> parts;	// (seq, pos, sync) -> by rank
	std::map<uint32_t, std::tuple<uint64_t, int32_t, uint32_t>> summed;	// seq -> (round, pos, sync)
	std::deque<Msg> sent;
	struct Wait {
		uint32_t seq;
		uint64_t round;
		int32_t pos;
		uint32_t sync;
		std::vector<char> mine;
		uint64_t ask_at, since;
	};
	std::optional<Wait> wait;
};

// the owner (seat 0's primary): sequences to compute again, a new owner's tokens before the client's
// RESUME, rounds it started, when it last heard of its client
struct Owner {
	std::set<uint32_t> restart;
	std::map<uint32_t, std::vector<Msg>> held;
	std::set<uint32_t> awaiting;
	uint32_t round_count = 0;
	uint64_t client_ok_at = 0, last_keepalive = 0;
};

struct Data {
	Core &c;
	std::map<uint32_t, Seq> seqs;
	struct Ended {
		uint64_t round;		// the round it ended in (and all before)
		int32_t pos;		// where every seat's state of it ended
	};
	std::map<uint32_t, Ended> ended;
	struct Kept {
		Msg m;
		int to;			// the node it went to last (-1: none)
	};
	std::map<std::pair<int, uint32_t>, std::deque<Kept>> kept;	// (seat, seq) -> the last messages for it
	std::optional<Job> busy;		// the step being computed (all but its hidden state)
	std::deque<Msg> later;			// data messages that came while a step was computed
	Sync sync;
	Owner own;
	std::map<int, std::set<uint32_t>> snaps;	// a follower -> the sequences whose snapshot is due

	explicit Data(Core &c_) : c(c_) {}

	// the seam (Membership)
	void on_role(const Role &old, const Role &now);
	void new_epoch();			// every state is going: nothing of the sequences' state is left
	void snapshots_for(int node);		// every sequence's snapshot to a node joining (then
						// Membership::snapshots_sent)
	void no_snapshots_for(int node) { snaps.erase(node); }	// it gave up
	void peer_closed(int node);		// what was sent it, and what it sent, may be lost
	bool client_gone() const;
	void client_there();			// a message from the client, or one taken by it
	// what this node has of its seat's sequences, for a node doing the same seat to compare with
	// its own (`asked`: the other's, so that those it lists and this node saw end are told too);
	// and this node's against what another said: 1 ahead, -1 behind, 0 neither (compare_have)
	std::vector<char> have(const std::vector<char> &asked) const;
	int compare(const std::vector<char> &theirs) const;
	void seat_kept() { need(); }		// this node keeps its seat over another's entry: what went
						// to that node meanwhile is asked for

	// events
	void handle(Msg &&m);			// a data message (not while a step is computed: later)
	bool takes_now(const Msg &m) const;	// one handled even while a step is computed
	void immediate(Msg &&m);
	void done(Done &&d);
	void out_of_step(uint32_t seq);
	void part_out(uint32_t seq, uint64_t round, int32_t pos, uint32_t sync, std::vector<char> &&part);
	void snapshot_ready(uint32_t seq, int32_t n_past, std::vector<char> &&blob);
	void tick();
	void between_steps();

	// pull.cpp: the pull
	std::vector<Have> mine(bool with_ended, const std::vector<Have> *asked = nullptr) const;
	void need();				// this node's sources asked for what it lacks
	void needed(const Msg &m);		// asked: what is kept beyond what the asker has, again
	void state_needed(const Msg &m);	// ... by a follower: the end, or the state whole
	void keep(int q, const Msg &m, int to);
	void send_kept(int q, const Msg &m);
	void waits();				// every tick: who waited WAIT_BEATS asks again

	// seqs.cpp
	Msg seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T);
	bool admit(const Msg &m);
	void forget_seq(uint32_t seq, uint64_t upto);
	void end_seq(uint32_t seq, bool forward, int32_t end_pos = -1);
	void end_msg(const Msg &m);
	void reset(const Msg &m);
	void edges(const Msg &m);
	void compute_input(const Msg &m);
	void start_step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const char *hidden, size_t hb,
			bool final, bool again);
	void next_piece(uint32_t seq);
	void outputs(const Job &j, const Done &d);
	void to_followers(const Job &j, const Done &d);
	void follow(Msg &&m);
	void apply(Seq &s, uint32_t seq, Msg &&m);
	void snapshot_msg(Msg &&m);
	void pass_on(const Msg &m);
	void shutdown(Msg &m);
	// its state is gone or wrong: computed again from its start (went: the node its steps went to)
	void lost_state(uint32_t seq, int went = -1);

	// sync.cpp
	void keep_part(Msg &&m);
	void try_sum();
	void ask_again();
	void resend(const Msg &rq);

	// owner.cpp
	void request(Msg &m);
	void token(const Msg &m);
	void decide(uint32_t seq, Seq &s, int32_t tok);
	void owner_steps(uint32_t seq, Seq &s, bool again);
	Msg step_msg(uint32_t seq, const Seq &s, uint32_t j) const;
	void give(uint32_t seq, Seq &s);
	uint64_t new_round(uint64_t old);
	void restart_seq(uint32_t seq);
	void restart_msg(const Msg &m);
	void client_resume(Msg &m);
	void resume(const Msg &m);
	void new_owner();
	bool owed();				// a token decided whose step was not given (no client then)
	void keepalive();
};
