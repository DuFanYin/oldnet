// A node of a run: one Node, whose work is spread over files by what it is (node/node.cpp lists them).
// Its state is grouped below the same way. The main thread owns all of it, except what shared.h's
// parts hold (each with its own lock: the receiver thread and the heartbeat thread use them too) and
// the view and the votes, which the receiver thread reads under view_mu to answer probes and votes.
#pragma once
#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "model/runner.h"
#include "swarm/control/view.h"
#include "swarm/net/net.h"
#include "swarm/node/shared.h"
#include "swarm/plan.h"

// One sequence (a request) on this node. Its round counts how often it was computed again from its
// start (the epoch: steps.cpp, Node::admit); messages of an older round are dropped.
struct Seq {
	uint32_t round = 0;
	std::unique_ptr<State> st;
	uint64_t heard = 0;		// a primary: the last time an input of it came or a step was computed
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
	// the owner: the step it collects tokens for (= out.size() while not computing again), the
	// seats that answered it and the best token; the outputs the client has
	uint32_t generated = 0;
	std::set<int32_t> got;
	int32_t best = -1;
	float best_logit = 0;
	uint32_t pushed = 0;
	// the owner's watchdog: the last progress (a token decided, a step done, a RESUME, a restart),
	// and how many beats without one start the sequence again (doubled each time it does)
	uint64_t progress_at = 0;
	uint64_t watchdog = 0;
};

// a voter's state for one seat: the generation it votes on, the ballot it promised, the entry it
// accepted and with which ballot. Read and written by the receiver thread (under view_mu); kept
// when the node is fenced.
struct Vote {
	uint32_t gen = 0;
	uint64_t promised = 0, acc_ballot = 0;
	bool has_acc = false;
	Entry acc;
};

struct Node;

// A split layer's sync over the network (sync.cpp). Returns false when the step is to be left (its
// sequence starts again).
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
constexpr uint64_t RESEND_NS = 50000000;	// a partial sum not in after this long is asked for again
// in beats (docs/survival.md)
constexpr uint64_t SUSPECT_BEATS = 3;		// no heartbeat this long: suspected
constexpr uint64_t PROBE_BEATS = 5;		// a probe or a vote waits this long for answers
constexpr uint64_t RETRY_BEATS = 5;		// a change that did not pass is tried again after this long
constexpr uint64_t CONNECT_BEATS = 5;		// a connection that failed is not made again before
constexpr uint64_t KEEPALIVE_BEATS = 5;		// the owner to its client
constexpr uint64_t WAIT_BEATS = 20;		// waiting this long for inputs or partial sums: look into it
constexpr uint64_t AE_BEATS = 20;		// a primary sends its entry to the nodes its seat concerns
constexpr uint64_t STUCK_BEATS = 40;		// a node that answers but makes no progress: logged
constexpr uint64_t CLAIM_BEATS = 10;		// the k-th candidate claims a lost seat after k times this
constexpr uint64_t REPAIR_BEATS = 10;		// repairs in the background, every
constexpr uint64_t WATCHDOG_BEATS = 100;	// a sequence without progress this long starts again (doubling)
constexpr uint64_t JOIN_BEATS = 100;		// a donation, a join or a store not done after this long: given up

struct Node {
	// ---------------------------------------------------------------- node.cpp: the node, its seat
	const Plan &plan;
	int id;
	uint32_t inc = 1;		// this node's incarnation: + 1 each time it is fenced
	bool survival = false;		// copies or stored shares: the survival machinery is on
	std::mutex view_mu;		// view and votes: the main thread writes the view, the receiver thread
	View view;			// the votes; both read them under it
	int seat = -1;			// the seat this node holds (-1: idle)
	Links lk;			// where its seat's messages go (plan_links of the seat)
	Model m;
	ggml_backend_t be = nullptr;
	std::unique_ptr<Runner> r;
	Trace trace;
	Peers peers;
	Inbox inbox;
	Beats beats;
	std::deque<Msg> later;		// messages that came while a step waited, handled after it
	std::atomic<uint64_t> progress{ 0 };	// steps computed and replayed (a probe's answer)
	std::atomic<bool> standby_rx{ true };	// the receiver thread's copy of "not a primary"
	bool shutting = false;
	bool started = false;		// past the start (a primary from now on took over)
	uint64_t last_tick = 0;

	// ---------------------------------------------------------------- steps.cpp: sequences, steps
	std::map<uint32_t, Seq> seqs;
	std::map<std::pair<int, uint32_t>, std::deque<Msg>> kept;	// (seat, seq) -> the last messages sent
	std::map<uint32_t, uint32_t> ended;	// seq -> the round it ended in (and all before)
	int catching = 0;			// a new primary's steps to compute again: partial sums asked at once

	// ---------------------------------------------------------------- sync.cpp: partial sums
	std::map<std::tuple<uint32_t, int32_t, uint32_t>, std::vector<Msg>> parts;	// (seq, pos, sync) -> by rank
	std::map<uint32_t, std::tuple<uint32_t, int32_t, uint32_t>> summed;	// seq -> (round, pos, sync) last summed
	PartLog sent;				// parts sent, for MSG_RESEND
	uint32_t exch_seq = 0;			// the sequence a step waits for parts of
	bool leave_step = false;		// ... and whether to leave it
	std::vector<int> waiting;		// the seats it waits for parts from, and since when
	uint64_t waiting_since = 0;
	int mrx = -1, mgroup = -1;		// multicast: the socket, the group it is bound to, joined
	bool mjoined = false;
	std::unique_ptr<Sender> mtx;

	// ---------------------------------------------------------------- owner.cpp: the owner
	ClientLink client;
	std::set<uint32_t> restart;		// sequences to compute again (between messages)
	std::map<uint32_t, std::vector<Msg>> held;	// a new owner: tokens before the client's RESUME
	std::set<uint32_t> awaiting;		// ... the sequences it waits for one of

	// ---------------------------------------------------------------- membership.cpp: the view
	std::vector<Vote> votes;		// this node as a voter, by seat (under view_mu)
	uint32_t attempt = 0;			// this node as a proposer: its ballots' first half
	std::set<std::pair<int, int>> corrected;	// (node, seat and generation): told the seat's entry
	std::set<std::pair<int, int>> want_pull;	// (seat, node): ask the node for the seat's entry
	uint64_t last_ae = 0;

	// ---------------------------------------------------------------- failover.cpp: detection, recovery
	std::map<int, uint64_t> suspect;	// node -> since when (local only)
	std::set<int> closed;			// nodes whose connection closed without a bye
	std::map<int, uint64_t> tried;		// node -> a change about it last tried
	std::map<int, uint64_t> voters_tried;	// seat -> a change replacing its voters last tried
	std::map<int, uint64_t> voter_since;	// a voter of this node's seat -> since when (its grace)
	double silent_ms = 0;			// the last member taken for dead: how long it was silent (log)
	std::map<int, uint64_t> claim_at;	// seat -> when this node claims it
	std::map<int, uint32_t> claim_gen;	// ... if its generation is still this
	int loaded_pending = -1;		// a claimed seat loaded, its "loaded" not passed yet
	uint64_t loaded_tried = 0;		// ... last tried
	bool to_fence = false;			// fenced: done in the main loop, out of any step
	std::string fence_why;

	// ---------------------------------------------------------------- repair.cpp: repairs
	int asked_donor = -1;			// the primary: the node asked to donate a member, when
	uint64_t asked_at = 0;
	std::set<int> refused;			// candidates that would not donate (this round)
	std::map<int, uint64_t> joining;	// the primary: nodes joining its seat -> since
	int join_seat = -1;			// a node joining (or claiming) a seat: which, since (loaded)
	uint64_t join_since = 0;
	int promised = -1;			// an idle node that agreed to be donated: to which seat, when
	uint64_t promised_at = 0;
	std::map<int, uint64_t> store_wait;	// seat -> a node asked to store it, since
	std::set<int> store_refused;		// nodes that would not store this seat (this round)
	uint64_t last_repair = 0, last_move = 0;

	Node(const Plan &p, int id_) : plan(p), id(id_) {}
	uint64_t beat_ns() const { return (uint64_t)(plan.beat_ms * 1e6); }
	bool is_primary() const { return seat >= 0 && view.seat[seat].primary() == id; }
	bool is_owner() const { return seat == 0 && is_primary(); }

	// node.cpp
	int run();
	void tick(bool in_step);
	void dispatch(Msg &msg);
	bool control(Msg &msg);		// the survival machinery's messages: true if msg was one
	void handle(Msg &msg);
	void receive(int lfd, int wake_fd);
	void answer(int c, const Msg &a);		// the receiver thread: one message back, then closed
	void send(int to, Msg &&msg);
	void send_seat(int q, Msg &&msg);
	void send_kept(int q, const Msg &msg);
	void pass_on(const Msg &msg);
	void load_seat(int q);
	void links();
	void become_primary(bool handover);
	void stop_primary();
	void shutdown(Msg &msg);

	// steps.cpp
	Msg seq_msg(MsgType t, uint32_t seq, uint32_t step, int32_t pos, int32_t T);
	Seq &seq_of(uint32_t s);
	State &state(uint32_t s);
	bool admit(const Msg &msg);			// false if dropped
	void forget_seq(uint32_t seq, uint32_t upto);	// its rounds before upto
	void end_seq(uint32_t seq, bool forward, int32_t end_pos = -1);
	void end_msg(const Msg &msg);			// MSG_END
	void reset(Msg &msg);				// MSG_RESET
	void edges(const Msg &msg);			// on along the edges of MSG_END
	void compute_input(Msg &msg);
	void step(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, const float *hidden, bool final = true);
	void outputs(uint32_t seq, uint32_t stepno, const int32_t *tokens, int T, int pos, bool final, const StepOut &res);
	void best_token(uint32_t seq, uint32_t stepno, int32_t pos, const std::vector<float> &logits);
	void to_copies(uint32_t seq, uint32_t stepno, int pos, int T);
	void follow(Msg &&msg);				// a copy: MSG_STATE
	void replay(Seq &s, const Msg &msg);

	// sync.cpp
	void keep_part(Msg &&msg);
	void remember(const Msg &pm, const std::vector<int> &to);
	void resend(const Msg &rq);			// the receiver thread
	void multicast_part(Msg &&pm);
	void set_multicast(bool join);

	// owner.cpp
	void request(Msg &msg);
	void token(Msg &msg);
	void decide(uint32_t seq, Seq &s, int32_t tok);
	void owner_steps(uint32_t seq, Seq &s);
	void give(uint32_t seq, Seq &s);
	void connect_client(Seq &s);
	void restart_seq(uint32_t seq);
	void restart_msg(Msg &msg);			// MSG_RESTART
	void client_resume(Msg &msg);			// MSG_RESUME
	void resume(Msg &msg);
	void new_owner();
	void watchdog();

	// membership.cpp
	Msg vote_answer(const Msg &hello);		// the receiver thread: this node as a voter
	// seat q's next entry, voted on: make(base, ne) builds it on the newest entry known (false: no
	// change is due); the voters and deaths are filled in. True if ne passed.
	bool change(int q, const std::function<bool(const Entry &base, Entry &ne)> &make, const char *what);
	void announce(int q, const Entry &e, const std::vector<int> &also);
	bool apply_view(int q, const Entry &e);
	void absorb(const Msg &pong);
	void pull(int q, int from);
	void correct(int node, int q);
	void anti_entropy();

	// failover.cpp
	void update_beats();
	bool suspected(int n) const;			// no heartbeat for SUSPECT_BEATS, or closed
	bool voter_ok(int n) const;			// a voter of this node's seat not to be replaced
	void node_down(int n);
	bool incarnation(const Msg &msg);		// false: from a dead incarnation (it is told to stop)
	std::vector<Msg> probe(const std::vector<int> &nodes, int ask_seat, uint64_t beats = PROBE_BEATS);
	Msg probe_answer(const Msg &hello);		// the receiver thread
	void watch_members();
	void watch_voters();
	void watch_inputs();
	void watch_wait(const std::vector<int> &seats);
	void take_over(int q);
	void drop_copy(int n);
	void lost(int q, uint32_t gen);
	void claim(int q);
	void loaded(int q);
	void fence(const char *why);			// asks for it (done out of any step)
	void do_fence();

	// repair.cpp
	void rebalance();
	void donate(Msg &msg);
	void join(Msg &msg);
	void snapshot_to(int n);
	void leave(const Msg &msg);			// MSG_LEAVE
	void store_repair(int dead_node);
	void store_check();
	void store_msg(Msg &msg);
	void move_back();
	void join_timeout();
};
