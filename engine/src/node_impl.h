// A node's parts, shared by node.cpp (the main loop, computing, data messages, the owner, the
// receiver thread and the voter's answers), vote.cpp (proposing a seat's next entry, announcing it,
// anti-entropy) and failover.cpp (detection, taking over, claiming, fencing, the watchdog, repair):
// the design notes.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "net.h"
#include "plan.h"
#include "runner.h"
#include "view.h"

// Messages for the main thread: from the receiver thread as they arrive, and from the node itself.
struct Inbox {
	std::mutex mu;
	std::condition_variable cv;
	std::deque<Msg> q;

	void push(Msg &&m, bool front = false);
	bool pop_for(uint64_t ns, Msg &m);	// the next message, if one comes within ns
};

// One sequence (a request) on this node. Its round counts how often it was computed again from its
// start (section 7.6); messages of an older round are dropped.
struct Seq {
	uint32_t round = 0;
	std::unique_ptr<State> st;
	// a copy (section 8): its primary's last step, applied when the next comes; out of step (a step
	// it never got: it cannot compute the rest itself)
	Msg pending;
	bool has_pending = false, unsynced = false;
	// the owner, and the copies of seat 0 (the record, section 8): the client's address, the
	// prompt, the tokens given so far, how many to give
	std::string client_ip;
	int client_port = 0;
	std::vector<int32_t> prompt, out;
	uint32_t n_gen = 0;
	// the owner: the step it collects tokens for (= out.size() while not computing again), the
	// seats that answered it and the best token
	uint32_t generated = 0;
	std::set<int32_t> got;
	int32_t best = -1;
	float best_logit = 0;
	uint32_t pushed = 0;		// outputs the client has (the owner sends from there)
	uint64_t heard = 0;		// the last time anything of it came or was computed (waiting)
	// the owner's watchdog (section 7.7): its last progress, and how many beats without one
	// start it again (doubled each time it does)
	uint64_t progress_at = 0;
	uint64_t watchdog = 0;
};

// a voter's state for one seat (section 5): the generation it votes on, the ballot it promised,
// the entry it accepted and with which ballot. Read and written by the receiver thread (under
// view_mu); kept when the node is fenced.
struct Vote {
	uint32_t gen = 0;
	uint64_t promised = 0, acc_ballot = 0;
	bool has_acc = false;
	Entry acc;
};

struct Node;

// A split layer's sync over the network (section 11): this node's part to the group's other
// primaries, by multicast if they all hang off its access switch, else over TCP; theirs in; added
// in rank order. Returns false when the step is to be left (its sequence starts again).
struct NetExchange : Exchange {
	Node &n;
	uint32_t seq, round, stepno;
	int32_t pos;
	int T;
	NetExchange(Node &n_, uint32_t s, uint32_t rd, uint32_t st, int32_t p, int t)
		: n(n_), seq(s), round(rd), stepno(st), pos(p), T(t) {}
	bool sum(int il, int k, std::vector<float> &part) override;
};

constexpr size_t KEEP_STEPS = 8;		// messages kept per (seat, sequence) to send a new primary
constexpr uint64_t RESEND_NS = 50000000;	// a part not in after this long is asked for again
// in beats (section 6)
constexpr uint64_t SUSPECT_BEATS = 3, WAIT_BEATS = 20, PROBE_BEATS = 5, STUCK_BEATS = 40;
constexpr uint64_t CLAIM_BEATS = 10, REPAIR_BEATS = 10, JOIN_BEATS = 100, KEEPALIVE_BEATS = 5;
constexpr uint64_t RETRY_BEATS = 5;		// a change that did not pass, tried again after
constexpr uint64_t AE_BEATS = 20;		// a primary sends its entry to the nodes it concerns (anti-entropy)
constexpr uint64_t WATCHDOG_BEATS = 100;	// a sequence without progress this long starts again (doubling)
constexpr uint64_t CONNECT_BEATS = 5;		// a connect that failed is not tried again before

struct Node {
	const Plan &plan;
	int id;
	uint32_t inc = 1;		// this node's incarnation (section 7.8): + 1 each time it is fenced
	bool failover = false;		// copies or stored shares: the machinery of survival is on
	View view;
	int seat = -1;			// the seat this node holds (-1: idle)
	Links lk;			// its seat's links (plan_links of the seat)
	Model m;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Runner> r;
	bool stage = false;
	Trace trace;
	bool shutting = false;

	// ---------------------------------------------------------------- network
	std::mutex view_mu;				// view and votes: written by the main thread (view)
							// and the receiver thread (votes), read by both under it
	std::vector<Vote> votes;			// this node as a voter, by seat
	uint32_t attempt = 0;				// this node as a proposer: its ballots' first half
	std::mutex out_mu;				// out, gone, no_connect: main and receiver threads
	std::map<int, std::unique_ptr<Sender>> out;	// by the node they go to
	std::set<int> gone;				// nodes declared dead (this incarnation): nothing goes
	std::map<int, uint64_t> no_connect;		// node -> a connect to it failed then
	std::set<std::pair<int, int>> corrected;	// (node, seat): told the seat's entry already
	std::set<std::pair<int, int>> want_pull;	// (seat, node): ask the node for the seat's entry
	Inbox inbox;
	std::deque<Msg> later;				// messages that came while waiting for parts
	int mrx = -1, mgroup = -1;			// multicast: the socket, the group it is bound to
	bool mjoined = false;
	std::unique_ptr<Sender> mtx;
	int beat_rx = -1, beat_tx = -1;
	std::thread beater;
	std::atomic<bool> beating{ false };
	mutable std::mutex beat_mu;				// with the beat thread and the receiver thread:
	std::map<int, uint64_t> last_beat;		// when each node's last heartbeat came
	std::vector<std::pair<int, std::pair<std::string, int>>> beat_to;	// members to beat
	uint32_t beat_seat = 0, beat_gen = 0, beat_inc = 1;
	std::map<int, uint32_t> heard_gen;		// the newest generation of each seat seen in beats
	std::atomic<uint64_t> progress{ 0 };		// steps computed and replayed
	std::atomic<bool> standby_rx{ true };		// the receiver thread's copy of "not a primary"
	std::mutex client_mu;				// the owner's link to the client (and keepalives)
	std::unique_ptr<Sender> client;
	std::string client_ip;
	int client_port = 0;

	// ---------------------------------------------------------------- sequences
	std::map<uint32_t, Seq> seqs;
	std::map<std::tuple<uint32_t, int32_t, uint32_t>, std::vector<Msg>> parts;	// (seq, pos, sync)
	std::map<uint32_t, std::tuple<uint32_t, int32_t, uint32_t>> summed;	// seq -> (round, pos, sync) of its
											// last sum
	std::mutex sent_mu;
	std::deque<Msg> sent;				// parts sent, for MSG_RESEND (last decode steps)
	std::map<std::pair<int, uint32_t>, std::deque<Msg>> kept;	// (seat, seq) -> last messages sent
	std::map<uint32_t, uint32_t> ended;		// seq -> the round it ended in (and all before)
	uint32_t exch_seq = 0;				// the sequence a step waits for parts of
	bool leave_step = false;			// ... and whether to leave it
	int catching = 0;				// a new primary's steps to compute again: ask at once
	std::set<uint32_t> restart;			// the owner: sequences to compute again

	// ---------------------------------------------------------------- failover state
	std::map<int, uint64_t> claim_at;		// seat -> when this node claims it (section 7.3)
	std::map<int, uint32_t> claim_gen;		// ... if its generation is still this
	std::map<int, uint64_t> suspect;		// node -> since when (local only: section 6)
	std::set<int> closed;				// nodes whose connection closed without a bye
	std::map<int, uint64_t> tried;			// node (or -1 - seat) -> a change about it last tried
	int asked_donor = -1;				// the primary: the node asked to donate a member
	uint64_t asked_at = 0;
	std::map<int, uint64_t> joining;		// the primary: nodes joining its seat -> since
	int join_seat = -1;				// a node joining a seat: which, and the snapshots
	std::set<uint32_t> join_wait;			// it still waits for (by sequence)
	std::map<int, uint64_t> store_wait;		// seat -> a node asked to store it, since
	std::set<int> store_refused;			// nodes that would not store this seat (this round)
	int store_asked = -1;
	std::vector<int> waiting;			// seats a step waits for parts from, and since when
	uint64_t waiting_since = 0;
	std::map<uint32_t, std::vector<Msg>> held;	// a new owner: tokens before the client's RESUME
	std::set<uint32_t> awaiting;			// ... the sequences it waits for one of
	uint64_t last_tick = 0, last_repair = 0, last_move = 0, last_ae = 0;
	bool to_fence = false;				// fenced: done in the main loop, out of any step
	std::string fence_why;
	int loaded_pending = -1;			// a claimed seat loaded, its "loaded" not voted yet
	double silent_ms = 0;				// the last member taken for dead: how long it was silent
	std::map<int, uint64_t> voter_since;		// a voter of this node's seat: since when (grace)
	uint64_t beat_start = 0;			// when heartbeats began (a member silent since then)
	bool started = false;				// past the start (a primary from now on took over)
	std::set<int> refused;				// candidates that would not donate (this round)

	Node(const Plan &p, int id_) : plan(p), id(id_) {}
	int run();

	// node.cpp
	void receive(int lfd, int wake_fd);
	void dispatch(Msg &msg);
	void handle(Msg &msg);
	void send(int to, Msg &&msg);
	void send_seat(int q, Msg &&msg);
	void send_kept(int q, const Msg &msg);
	bool deliver(int to, Msg &&msg);	// on the connection to `to`; false if none
	bool is_primary() const { return seat >= 0 && view.seat[seat].primary() == id; }
	Msg seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T);
	Seq &seq_of(uint32_t s);
	State &state(uint32_t s);
	bool admit(const Msg &msg);			// section 7.5: false if dropped
	void step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const float *hidden, bool final = true);
	void outputs(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, int pos, bool final, const StepOut &res);
	void to_copies(uint32_t seq, uint32_t stepno, int pos, int T);
	void compute_input(Msg &msg);
	void end_seq(uint32_t seq, bool forward);
	void forget_seq(uint32_t seq, uint32_t upto);	// its rounds before upto
	void edges(const Msg &msg);			// on along the edges of MSG_END
	void best_token(uint32_t seq, uint32_t stepno, int32_t pos, const std::vector<float> &logits);
	void keep_part(Msg &&msg);
	void remember(const Msg &pm, const std::vector<int> &to);
	void resend(const Msg &rq);
	void replay(Seq &s, const Msg &msg);
	void follow(Msg &&msg);			// a copy: MSG_STATE
	void multicast_part(Msg &&pm);
	void set_multicast(bool join);
	void load_seat(int q);
	void links();
	// the owner
	void request(Msg &msg);
	void token(Msg &msg);
	void decide(uint32_t seq, Seq &s, int32_t tok);
	void give(uint32_t seq, Seq &s);
	void connect_client(Seq &s);
	void restart_seq(uint32_t seq);
	void resume(Msg &msg);
	void owner_steps(uint32_t seq, Seq &s);

	Msg vote_answer(const Msg &hello);		// the receiver thread: this node as a voter

	// vote.cpp
	// seat q's next entry, voted on (section 5): make(base, ne) builds it on the newest entry known
	// (false: no change is due); the voters and deaths are filled in. True if ne passed.
	bool change(int q, const std::function<bool(const Entry &base, Entry &ne)> &make, const char *what);
	void announce(int q, const Entry &e, const std::vector<int> &also);
	void anti_entropy();

	// failover.cpp
	void tick(bool in_step);
	bool control(Msg &msg);
	bool apply_view(int q, const Entry &e);
	void become_primary(bool handover);
	void stop_primary();
	std::vector<Msg> probe(const std::vector<int> &nodes, int ask_seat, uint64_t beats = PROBE_BEATS);
	void absorb(const Msg &pong);
	bool suspected(int n) const;			// no heartbeat for SUSPECT_BEATS, or closed
	bool voter_ok(int n) const;			// a voter of this node's seat not to be replaced
	void node_down(int n);
	void fence(const char *why);			// asks for it (done out of any step)
	void do_fence();
	void watchdog();
	void watch_members();
	void watch_wait(const std::vector<int> &seats);
	void take_over(int q);
	void drop_copy(int n);
	void lost(int q, uint32_t gen);
	void claim(int q);
	void loaded(int q);
	void watch_voters();
	void rebalance();
	void donate(Msg &msg);
	void join(Msg &msg);
	void snapshot_to(int n);
	void store_repair(int dead_node);
	void store_check();
	void store_msg(Msg &msg);
	void move_back();
	void start_beats();
	void update_beats();
	void pull(int q, int from);
	void pass_on(const Msg &msg);
	void correct(int node, int q);
};
