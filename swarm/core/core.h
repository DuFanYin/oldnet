// The protocol core (the design notes, section 3): every rule of the distributed layer, for
// one node. Single-threaded and deterministic: it does no I/O, reads no clock and computes nothing of
// the model. Events come in as calls (each with the time), effects go out through Io. The runtime
// (swarm/runtime/) drives it with sockets, threads and the model; the drill (swarm/drill/) drives
// hundreds of them with a made-up network, made-up compute and virtual time.
//
// The compute side holds each sequence's state (the model's caches) and does the maths: a step,
// its syncs' sums in rank order, a copy's replay of its primary's step, a snapshot. It works through
// its jobs one at a time, in the order the core gives them. The core keeps what it needs to decide:
// each sequence's position, which step is being computed, the partial sums in and out.
#pragma once
#include <cstdint>
#include <deque>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "swarm/core/layout.h"
#include "swarm/core/view.h"
#include "swarm/net/wire.h"

constexpr int UBATCH_TOKENS = 512;		// a prompt is computed in pieces of this many (llama.cpp's ubatch)
constexpr size_t MAX_DATAGRAM_BYTES = 65000;	// header and data of one multicast message, at most

// a step for the compute side
struct Job {
	uint32_t seq = 0;
	uint64_t round = 0;
	uint32_t step = 0;		// the step's number (tokens generated before it)
	int32_t pos = 0;		// the sequence's position it starts at
	int T = 0;			// tokens
	std::vector<int32_t> tokens;	// the T token ids
	std::vector<char> hidden;	// the state from the seat before (none for group 0)
	bool final = true;		// a prompt's last piece or a decode step (the head runs)
	bool head_only = false;		// a pipeline's seat with rows of the head only
	bool pack = false;		// give what the copies need to follow it (Done::packed)
};

// what a step gave
struct Done {
	bool left = false;		// left half done (Io::abort): nothing came out
	std::vector<char> hidden;	// for the next seat, unless the head ran
	bool has_token = false;		// the seat's rows of the head: its best token and its logit
	int32_t token = -1;
	float logit = 0;
	std::vector<char> packed;	// Job::pack: for the copies (MSG_STATE): the T tokens first
};

// what the core asks of the world around it
struct Io {
	virtual ~Io() = default;
	virtual void send(int to, Msg &&m) = 0;		// reliable, in order per peer (TCP)
	virtual void datagram(int to, Msg &&m) = 0;	// may be lost (UDP)
	virtual void multicast(Msg &&m) = 0;		// to the primaries of this node's split group (UDP)
	virtual bool to_client(const std::string &ip, int port, Msg &&m) = 0;	// false: not connected now
	virtual void log(const std::string &line) = 0;
	// the compute side, in order
	virtual void compute(Job &&j) = 0;		// then Core::done (and Core::part_out at each sync)
	virtual void sum_in(uint32_t seq, uint64_t round, int32_t pos, uint32_t sync,
			    std::vector<std::vector<char>> &&parts) = 0;	// the parts of a sync, in rank order
	virtual void abort(uint32_t seq) = 0;		// leave the step being computed
	virtual void replay(uint32_t seq, int32_t pos, int T, std::vector<char> &&packed) = 0;
	virtual void finish(uint32_t seq, uint64_t round, int32_t end_pos) = 0;	// ended: log its state, drop it
	virtual void forget(uint32_t seq) = 0;		// its state goes (a new round starts)
	// storage
	virtual void load(int seat) = 0;		// read seat's share from storage (then Core::loaded);
							// every sequence's state goes
	virtual void fetch(int seat, int from) = 0;	// copy seat's share from node from's storage to this
							// node's, then read it (then Core::loaded)
	// joining a seat (repair.cpp)
	virtual void snapshot(uint32_t seq) = 0;	// the sequence's whole state (then Core::snapshot_ready)
	virtual void restore(uint32_t seq, int32_t n_past, std::vector<char> &&blob) = 0;
};

// in beats (the design notes)
constexpr uint64_t SUSPECT_BEATS = 3;		// no heartbeat this long: suspected
constexpr uint64_t START_GRACE_BEATS = 60;	// a node never heard from: suspected only after this long
constexpr uint64_t KEEPALIVE_BEATS = 5;		// the owner to its client
constexpr uint64_t WATCHDOG_BEATS = 100;	// a sequence without progress this long starts again (doubling)
constexpr uint64_t PROBE_BEATS = 3;		// a probe, direct or through a witness, waits this long for its answer
constexpr uint64_t RETRY_BEATS = 5;		// a check that settled nothing is tried again after this long (doubling)
constexpr uint64_t DROP_BEATS = 9;		// a primary checks a silent copy after this long
constexpr uint64_t WAIT_BEATS = 20;		// waiting this long for inputs or partial sums: look into it
constexpr uint64_t AE_BEATS = 20;		// a primary sends its entry to the nodes its seat concerns
constexpr uint64_t CLAIM_BEATS = 30;		// a lost seat: the first candidate claims it after this long,
constexpr uint64_t CLAIM_STEP_BEATS = 10;	// ... the k-th after k times this more
constexpr uint64_t CLIENT_BEATS = 50;		// the owner without its client this long gives no new steps
constexpr uint64_t REPAIR_BEATS = 10;		// a primary short of copies asks for one, every
constexpr uint64_t JOIN_BEATS = 400;		// a join not done after this long: given up (a share copied and
						// read on a Duo takes about 27 s)
constexpr int WITNESSES = 4;			// nodes asked to probe a silent node from where they are, on
						// as many access switches (other than its own)
constexpr int GONE_LEAVES = 2;			// a node is gone if witnesses on this many access switches cannot
						// reach it (and none can): a network cut in two does not do that
constexpr size_t KEEP_STEPS = 8;		// messages kept per (seat, sequence) to send a new primary
constexpr uint64_t RESEND_NS = 50000000;	// a partial sum not in after this long is asked for again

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
	// group 0's primaries: the prompt's pieces still to compute
	std::vector<int32_t> todo;
	// the owner: the step it collects tokens for, the seats that answered, the best token; the
	// outputs the client has
	uint32_t generated = 0;
	std::set<int32_t> got;
	int32_t best = -1;
	float best_logit = 0;
	uint32_t pushed = 0;
	uint64_t progress_at = 0, watchdog = 0;
};

struct Core {
	const Layout &lay;
	const int id;
	Io &io;
	uint32_t inc = 1;			// this process's incarnation (a restart: + 1)
	View view;
	int seat = -1;				// the seat this node holds (-1: idle)
	Links lk;				// its links
	uint64_t now = 0, started = 0, last_beat = 0, last_keepalive = 0;
	bool shutting = false;
	uint64_t progress = 0;			// steps computed and replayed

	// detect.cpp
	std::map<int, uint64_t> heard;		// node -> the last time anything came from it
	std::map<int, uint32_t> incs;		// node -> its incarnation as last heard
	uint32_t nonce = 0;			// probes' numbers
	uint64_t rng = 0;			// this node's random draws (witnesses)
	struct Ping {				// a probe sent, waiting for its answer
		int target;
		uint64_t deadline;
		bool acked = false;
	};
	std::map<uint32_t, Ping> pings;
	struct Witness {			// this node probing a node for another (MSG_PING_REQ)
		int asker;
		uint32_t asker_nonce;
		int target;
		uint64_t deadline;
	};
	std::map<uint32_t, Witness> witnessing;	// by the probe's number
	struct Check {				// is a node gone? (direct, then witnesses)
		int phase = 1;
		uint32_t direct = 0;
		std::map<uint32_t, int> asked;	// witnesses asked: the numbers of their answers -> witness
		std::set<int> gone_leaves;	// the access switches of the witnesses that cannot reach it
		int said_there = 0;
		uint64_t deadline = 0;
	};
	std::map<int, Check> checks;		// by the node checked
	struct Verdict {
		int v;				// 1 gone, 0 there, -1 nothing settled (no witness answered)
		uint64_t at;
	};
	std::map<int, Verdict> verdicts;	// the last check of a node
	std::map<int, uint64_t> next_check;	// node -> not checked again before
	std::map<int, int> backoff;		// node -> checks in a row that settled nothing or took over
	struct SeatCheck {			// a seat waited on: which of its members answer?
		std::map<uint32_t, int> asked;	// probe number -> member
		uint64_t deadline;
	};
	std::map<int, SeatCheck> seat_checks;	// by seat
	std::set<std::pair<int, int>> want_pull;	// (seat, node): ask the node for the seat's entry
	std::set<std::pair<int, uint64_t>> corrected;	// (node, seat and gen): told the seat's entry
	uint64_t last_ae = 0, client_ok_at = 0;

	// recover.cpp
	std::map<int, uint64_t> claim_at;	// seat -> when this node claims it
	std::map<int, uint32_t> claim_gen;	// ... if its generation is still this
	std::map<int, int> claim_tries;		// ... earlier candidates that answered: waited for again
	struct ClaimCheck {
		std::map<uint32_t, int> asked;	// probe number -> an earlier candidate
		uint64_t deadline;
	};
	std::map<int, ClaimCheck> claim_checks;
	std::map<int, std::map<uint32_t, int>> source_pings;	// seat -> probes of the nodes storing it
	std::map<int, int> claim_from;		// seat -> the node its share is copied from (not stored here)
	int loading = -1;			// the seat whose share is being read (claimed)

	// repair.cpp
	int share = -1;				// the seat whose share is in memory (kept when idle)
	int join_seat = -1;			// a node joining a seat: which, since when
	uint64_t join_since = 0;
	int join_from = -1;			// ... its primary
	bool join_loading = false;
	std::map<int, uint64_t> joining;	// the primary: nodes joining its seat -> since
	std::map<int, std::set<uint32_t>> snap_wait;	// ... -> sequences whose snapshot is being made
	int asked = -1;				// the primary: the node asked to join, when, whether it agreed
	uint64_t asked_at = 0, last_repair = 0;
	bool asked_agreed = false;
	std::set<int> refused;			// candidates that did not come (this round)

	// seqs.cpp: sequences, steps
	std::map<uint32_t, Seq> seqs;
	std::map<uint32_t, uint64_t> ended;	// seq -> the round it ended in (and all before)
	std::map<std::pair<int, uint32_t>, std::deque<Msg>> kept;	// (seat, seq) -> the last messages sent
	std::optional<Job> busy;		// the step being computed (its inputs: seq, round, step, pos, T)
	std::deque<Msg> later;			// data messages that came while a step was computed
	int catching = 0;			// a new primary's steps to compute again: parts asked at once

	// sync.cpp: partial sums
	std::map<std::tuple<uint32_t, int32_t, uint32_t>, std::vector<Msg>> parts;	// (seq, pos, sync) -> by rank
	std::map<uint32_t, std::tuple<uint64_t, int32_t, uint32_t>> summed;	// seq -> (round, pos, sync) last summed
	std::deque<Msg> sent;			// parts sent, for MSG_RESEND (the last ones)
	struct Wait {				// a sync the step being computed waits on
		uint32_t seq;
		uint64_t round;
		int32_t pos;
		uint32_t sync;
		std::vector<char> mine;
		uint64_t ask_at;
		uint64_t since;
	};
	std::optional<Wait> wait;

	// owner.cpp: the owner
	std::set<uint32_t> restart;		// sequences to compute again (between steps)
	std::map<uint32_t, std::vector<Msg>> held;	// a new owner: tokens before the client's RESUME
	std::set<uint32_t> awaiting;		// ... the sequences it waits for one of
	uint32_t round_count = 0;		// rounds this node started as the owner

	Core(const Layout &l, int id_, Io &io_) : lay(l), id(id_), io(io_) {}

	// events
	void start(uint64_t t);
	void message(uint64_t t, Msg &&m);	// m.h.src: the sending node (-1: the client)
	void closed(uint64_t t, int peer);	// the connection to peer broke (it reset it)
	void tick(uint64_t t);			// at least every tick_ns()
	void part_out(uint64_t t, uint32_t seq, uint64_t round, int32_t pos, uint32_t sync, std::vector<char> &&part);
	void done(uint64_t t, Done &&d);	// the step given (busy) is done
	void loaded(uint64_t t, int q, bool ok = true);	// the share asked for (Io::load, fetch) is read
	void snapshot_ready(uint64_t t, uint32_t seq, int32_t n_past, std::vector<char> &&blob);
	uint64_t tick_ns() const { return lay.beat_ns() / 2; }

	bool suspected(int n) const;
	bool is_primary() const { return seat >= 0 && view.seat[seat].primary() == id; }
	bool is_owner() const { return seat == 0 && is_primary(); }

	// core.cpp: sending, the tables
	std::deque<Msg> selfq;			// sent to itself, handled after the event
	void receive(uint64_t t, Msg &&m);
	void drain();
	void handle(Msg &&m);
	void send(int to, Msg &&m);
	void send_seat(int q, Msg &&m);
	void send_kept(int q, const Msg &m);
	void pass_on(const Msg &m);
	void shutdown(Msg &m);
	void between_steps();			// what waited for the step to end
	Msg msg(MsgType t);			// a message from this node: src, inc set
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

	// detect.cpp
	void beat();
	void heard_from(const Msg &m);
	uint32_t ping(int target, int ask_seat);
	void ping_ack(const Msg &m);
	void ping_req(const Msg &m);
	void ping_req_ack(const Msg &m);
	void watch_members();
	void check(int target);
	void checks_due();
	void watch_inputs();
	void look_into(int q);
	void seat_checks_due();
	std::vector<int> witnesses(int target);
	int leaves() const;			// access switches
	std::vector<int> interest(int q) const;	// the nodes seat q's entry concerns
	void anti_entropy();
	void pulls();

	// recover.cpp
	void write(int q, Entry ne, const char *what);
	void announce(int q, const Entry &e, const std::vector<int> &also);
	bool apply_view(int q, const Entry &e);
	void become_primary(bool handover);
	void stop_primary();
	void new_owner();
	void take_over();
	void drop_copy(int n);
	void lost(int q, uint32_t gen);
	std::vector<int> candidates(int q) const;
	void claims_due();
	void claim(int q);
	void leave(const Msg &m);
	void correct(int node, int q);

	// repair.cpp
	void rebalance();
	void join_msg(Msg &&m);
	void snapshot_msg(Msg &&m);
	void joins_due();
	void stored(int n, int q);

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
	void to_copies(const Job &j, const Done &d);
	void follow(Msg &&m);
	void apply(Seq &s, uint32_t seq, Msg &&m);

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
	void watchdog();
	void keepalive();
};
