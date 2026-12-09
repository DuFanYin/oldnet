// The data plane (the design notes, section 8): a seat's sequences and steps, split layers'
// syncs, the passes between seats and the messages kept for a new primary, the owner and its client,
// copies following their primary. It reads the view and this node's role (Membership) and changes
// neither; Membership tells it when the role changes (on_role), when a seat gets a new primary
// (new_primary), when a new epoch starts (new_epoch), and asks it for snapshots.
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
constexpr size_t KEEP_STEPS = 8;		// messages kept per (seat, sequence) to send a new primary
constexpr uint64_t RESEND_NS = 50000000;	// a partial sum not in after this long is asked for again
constexpr uint64_t WAIT_BEATS = 20;		// waiting this long for inputs or partial sums: the seat looked at
constexpr uint64_t CLIENT_BEATS = 50;		// the owner without its client this long gives no new steps
constexpr uint64_t KEEPALIVE_BEATS = 5;		// the owner to its client
constexpr uint64_t WATCHDOG_BEATS = 100;	// a sequence without progress this long starts again (doubling)
constexpr int CATCH_STEPS = 2;			// the steps a node computes again when it becomes a primary without
						// a handover: the last one its primary finished (held here, not
						// applied) and the one that was being computed; their parts were
						// sent by the group already, so they are asked for at once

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

// one sequence (a request) on this node
struct Seq {
	uint64_t round = 0;
	int32_t n_past = 0;		// the state's position, once the jobs given are done
	bool has_state = false;		// the compute side holds a state for it
	uint64_t heard = 0;		// a primary: the last input of it, or step done
	// a copy: its primary's last step, applied when the next comes; out of step (a step it never
	// got: it cannot compute the rest itself)
	Msg pending;
	bool has_pending = false, unsynced = false;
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
	uint64_t progress_at = 0, watchdog = 0;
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
	std::map<uint32_t, uint64_t> ended;	// seq -> the round it ended in (and all before)
	std::map<std::pair<int, uint32_t>, std::deque<Msg>> kept;	// (seat, seq) -> the last messages sent
	std::optional<Job> busy;		// the step being computed (all but its hidden state)
	std::deque<Msg> later;			// data messages that came while a step was computed
	int catching = 0;			// a new primary's steps still to compute again (CATCH_STEPS)
	Sync sync;
	Owner own;
	std::map<int, std::set<uint32_t>> snaps;	// a node joining -> the sequences whose snapshot is due

	explicit Data(Core &c_) : c(c_) {}

	// the seam (Membership)
	void on_role(const Role &old, const Role &now, bool handover);
	void new_primary(int q, int node);	// the last messages kept for seat q, sent its new primary
	void new_epoch();			// every state is going: nothing of the sequences' state is left
	void snapshots_for(int node);		// every sequence's snapshot to a node joining (then
						// Membership::snapshots_sent)
	void no_snapshots_for(int node) { snaps.erase(node); }	// it gave up
	void peer_closed(int node);		// what was sent it may be lost: the kept messages again
	bool client_gone() const;
	void client_there();			// a message from the client, or one taken by it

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
			bool final);
	void next_piece(uint32_t seq);
	void outputs(const Job &j, const Done &d);
	void to_followers(const Job &j, const Done &d);
	void follow(Msg &&m);
	void apply(Seq &s, uint32_t seq, Msg &&m);
	void snapshot_msg(Msg &&m);
	void send_kept(int q, const Msg &m);
	void pass_on(const Msg &m);
	void shutdown(Msg &m);
	void watch_inputs();
	void lost_state(uint32_t seq);		// its state is gone or wrong: computed again from its start

	// sync.cpp
	void keep_part(Msg &&m);
	void try_sum();
	void ask_again();
	void resend(const Msg &rq);

	// owner.cpp
	void request(Msg &m);
	void token(const Msg &m);
	void decide(uint32_t seq, Seq &s, int32_t tok);
	void owner_steps(uint32_t seq, Seq &s);
	void give(uint32_t seq, Seq &s);
	uint64_t new_round(uint64_t old);
	void restart_seq(uint32_t seq);
	void restart_msg(const Msg &m);
	void client_resume(Msg &m);
	void resume(const Msg &m);
	void new_owner();
	void watchdog();
	void keepalive();
};
