// The control plane (the design notes, sections 2, 8 and 10): the view, whether nodes are
// there, how entries are corrected, and this node's role. It knows nothing of sequences: it tells
// Data when the role changes and asks it for snapshots.
//
// No votes: a change is written as gen + 1 by its writer and taken by whoever sees it to be greater
// than the entry it has (View::adopt); two writers of one generation are settled by the writer's
// number, and the one that loses steps down, its state kept. A node is taken for gone when a direct
// probe goes unanswered, witnesses on GONE_LEAVES access switches cannot reach it, and none can.
//
// Recovery is one rule, reconciliation (look.cpp): a seat's entry should be what its members say
// they do. A node that has to do with a seat looks at it: it asks each member itself and compares
// (assess, view.h). An entry with members out is written again without them by its first member that
// is doing the seat (a primary drops a copy; a copy takes over); a seat no member is doing is written
// by the first of its candidates free to (a claim, claim.cpp). A node that sees the difference and is
// not the one to write tells the one that is (a hint, MSG_LOOK), which looks itself. An entry is
// written only by a node in it. A seat short of copies gets one from its primary (repair.cpp).
//
// Two primaries of one seat (the two sides of a partition, a node taken for gone that was not) are
// settled the same way, by what each says itself (Membership::settle): the one with more of the
// sequences' state keeps the seat, whatever the order of their entries; the order decides when
// neither is ahead, or when they cannot ask each other. Until then both go on: they compute the
// same.
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <vector>

#include "swarm/core/view.h"
#include "swarm/net/wire.h"

struct Core;

// In beats. Each is a physical time, a policy, a rate or a number derived from those; none is a
// deadline for another node's work (that is waited for while the node says it is doing it).
constexpr uint64_t SUSPECT_BEATS = 3;		// a copy hears nothing of its primary this long (a beat
						// comes every beat; two may be lost): it looks at its seat
constexpr uint64_t DROP_BEATS = 3 * SUSPECT_BEATS;	// ... a primary of a copy: dropping one is not urgent
constexpr uint64_t START_GRACE_BEATS = 60;	// the nodes of a run start within this long of each other:
						// one never heard from is not taken for quiet before
constexpr uint64_t PROBE_BEATS = 3;		// a probe waits this long for its answer
constexpr uint64_t CHECK_BEATS = 3 * PROBE_BEATS;	// a check at its longest: the direct probe, then the
						// witnesses' probes and their way back
constexpr uint64_t RETRY_BEATS = 5;		// a rate: an entry looked at is not looked at again before (a
						// look sends each member a probe, and up to 2 WITNESSES more)
constexpr uint64_t AE_BEATS = 20;		// a primary pushes its entry and pulls its neighbours', every;
						// a node tells another the storage records it has, every
constexpr uint64_t CLAIM_BEATS = 30;		// a seat is claimed only when lost this long: a claim costs a
						// share read (150 beats and more) and every sequence computed
						// again; members cut off for less come back to their seat
constexpr uint64_t CLAIM_STEP_BEATS = CHECK_BEATS + 1;	// a rate: a candidate waiting for an earlier one asks
						// again, every (what that one takes to look, claim and be seen to)
constexpr uint64_t TELL_BEATS = 10 * CLAIM_BEATS;	// a rate: a seat found lost again, its candidates are told
						// again, every (a hint may not have come; a claim takes a tenth)
constexpr uint64_t REPAIR_BEATS = 10;		// a primary short of copies asks for one, every
constexpr uint64_t STORED_BEATS = 50;		// a rate: a node looks at the seats it stores, every
constexpr int WITNESSES = 4;			// nodes asked to probe a silent node, each on a switch of its own
constexpr int GONE_LEAVES = 2;			// ... gone if those on this many switches cannot reach it (on
						// one only, 2 s without the core switch had every copy take over)
constexpr int EARLIER = 8;			// earlier candidates of a lost seat asked at once, at first
						// (then twice as many each time)

// nodes asked about a seat at once, and what each answered by a time (Prober::poll); the answers are
// kept here (Prober::collect), so a poll may be read long after its probes are gone
struct Poll {
	std::map<uint32_t, int> asked;		// probe -> node
	uint64_t until = 0;
	std::map<int, Answer> got;		// node -> its answer
};

// whether nodes are there: what was heard, probes, checks (a direct probe, then witnesses). It
// judges; Membership decides what follows.
struct Prober {
	enum { UNSETTLED = -1, THERE = 0, GONE = 1 };
	Core &c;
	std::map<int, uint64_t> heard;		// node -> the last time anything came from it
	uint32_t nonce = 0;
	uint64_t rng = 0;
	struct Ping {
		int target;
		uint64_t deadline;
		bool acked = false;
		Answer said;			// its answer, once acked
	};
	std::map<uint32_t, Ping> pings;
	struct Witness {			// probing a node for another (MSG_PING_REQ)
		int asker;
		uint32_t asker_nonce;
		int target;
		uint64_t deadline;
	};
	std::map<uint32_t, Witness> witnessing;
	struct Check {
		int phase = 1;			// 1 the direct probe, 2 the witnesses
		uint32_t direct = 0;
		std::map<uint32_t, int> asked;	// witnesses' answers awaited: number -> witness
		std::set<int> gone_leaves;	// the switches of the witnesses that cannot reach it
		int said_there = 0;
		uint64_t deadline = 0;
	};
	std::map<int, Check> checks;		// by node
	struct Verdict {
		int v;
		uint64_t at;
		bool direct = false;		// there, and answered itself: `said` is its answer
		Answer said;
	};
	std::map<int, Verdict> verdicts;	// the last check's, by node

	explicit Prober(Core &c_) : c(c_) {}
	void heard_from(int n);
	bool quiet(int n, uint64_t ns) const;		// nothing heard from it for this long
	uint32_t ping(int target, int ask_seat);	// its answer carries ask_seat's entry (-1: none)
	const Answer *answer(uint32_t k) const;		// probe k's answer, if it came
	Poll poll(const std::vector<int> &nodes, int ask_seat, uint64_t wait);
	void collect(Poll &p) const;			// the answers come since, kept in p
	bool over(const Poll &p) const;			// every one answered, or its time is up
	void check(int n, int ask_seat = -1);		// unless one is going on; ask_seat as ping's
	const Verdict *judged(int n, uint64_t since) const;	// its last check's verdict, if it finished
							// at or after `since` (one read is never stale)
	void on_ack(const Msg &m, const Answer &a);
	void on_req(const Msg &m);
	void on_req_ack(const Msg &m);
	void closed(int n) { heard[n] = 0; }
	void due();
	std::vector<int> witnesses(int target);
};

// a look at a seat: its entry's members asked what they do, and what that came to; one for each seat
// looked at, gone when the seat's entry changes
struct Look {
	uint32_t gen = 0;			// the entry looked at
	int by = -1;
	uint64_t since = 0;			// its members are being asked since (0: not now)
	uint64_t at = 0;			// the last one finished (0: none yet), and what it found
	Found found;
	uint64_t told = 0;			// lost: the candidates were told (0: not yet)
};

// a lost seat this node is a candidate for: kept until the seat's entry changes
struct Claim {
	uint32_t gen = 0;			// the entry found lost
	int by = -1;
	uint64_t at = 0;			// when it is due (the seat lost CLAIM_BEATS), or its next try
	bool asking = false;			// found lost then: the others asked
	Poll earlier;				// earlier candidates: would they claim it?
	size_t back = 0;			// ... how far back from this node they were asked
	Poll sources;				// the nodes storing it (when this node does not): which answer?
};

// the primary recruiting a copy
struct Recruit {
	int asked = -1;				// the node asked, when, whether it agreed
	uint64_t at = 0;
	bool agreed = false;
	uint64_t since = 0;			// ... its last check asked for (Membership::still_on)
	std::set<int> refused;			// asked and did not come (this round)
	std::map<int, uint64_t> joining;	// nodes joining: the steps are sent them -> as since
	uint64_t last = 0;
};

// this node joining a seat
struct Join {
	int q, from;				// the seat, its primary
	uint64_t since = 0;			// the primary's last check asked for (Membership::still_on)
};

struct Membership {
	Core &c;
	View view;
	Role role;
	Prober prober;
	struct {				// the view spreading: pulls wanted, corrections sent
		std::set<std::pair<int, int>> want;	// (seat, node to ask first)
		std::set<std::pair<int, uint64_t>> told;	// (node, seat and gen)
		uint64_t last_ae = 0;
	} gossip;
	uint64_t last_beat = 0, last_stored = 0, last_records = 0;
	std::map<int, Look> looks;		// by seat
	std::map<int, Claim> claims;		// by seat
	Recruit recruit;
	std::optional<Join> join;
	struct {				// Membership::rival: the node asked, since when (0: not now)
		int node = -1;
		uint64_t since = 0;
	} asked_rival;

	explicit Membership(Core &c_) : c(c_), prober(c_) {}

	void start();
	void handle(Msg &&m);			// a control message
	void heard(const Msg &m);		// every message: its sender is there; its view may be newer
	void tick();
	void loaded(bool ok);			// the share asked for is read (Core::load)
	void set_role(Role r);
	// this node is its seat's primary and the seat's entry says so (not while a greater entry names
	// another node and the two are being settled: Membership::settle)
	bool leads() const;

	// the seam (Data)
	void look(int q);			// Data waited on seat q too long (and look.cpp)
	int rival(int n);			// the steps this node's seat lacks went to node n: has it the
						// seat's state? 1 yes, -1 no, 0 being asked (look.cpp)
	void snapshots_sent(int node);
	int joining_from() const { return join ? join->from : -1; }	// the primary of the seat this node joins
	std::vector<int> followers() const;	// the copies and the nodes joining this node's seat
	bool storing(int q) const;		// this node's storage holds seat q's share
	bool seats_there(uint64_t within);	// the owner's, before a round: every seat, asked itself within
						// that time, has a primary doing it? (the others looked at)

	// roles.cpp: entries written and taken in, the storage record, the share read
	void write(int q, Entry ne, const char *what, std::vector<int> also = {});	// also: told it too
	bool apply_view(int q, const Entry &e);
	void beat();
	void make_room();			// a share is to be copied here: one dropped if storage is full
	void set_stored(const std::set<int> &seats);	// this node's storage record, sent every node
	void now_stored(int q);			// a share copied into this node's storage

	// spread.cpp
	std::vector<int> interest(int q) const;	// the nodes seat q's entry concerns
	void announce(int q, const Entry &e, const std::vector<int> &also);
	void stale(int q, int hint);		// seat q's entry here may be old: pulled
	void pulls();
	void anti_entropy();
	void correct(int node, int q);
	void records_due();			// storage records: the versions here told a node, every AE_BEATS
	void stored_msg(const Msg &m);

	// look.cpp: reconciliation
	std::optional<Said> said(int n, int q, uint64_t since) const;	// what n says it does for seat q
	const Found *found(int q) const;	// what a look at seat q's entry found, if one finished lately
	void looks_due();
	void hint(int q, const std::vector<int> &to);	// seat q is to be looked at by those
	void hinted(const Msg &m);
	void watch_seat();			// a copy its primary, a primary its copies
	void watch_stored();
	void settle(int q, const Entry &e, const Found &f, uint64_t since);	// two primaries of one seat

	// claim.cpp
	std::vector<int> candidates(int q) const;	// told a seat is lost, and who claims it, in order
	bool claiming(int q) const;		// a candidate for q free to claim it now (its probe answer)
	bool may_claim() const;			// free to claim now
	void lost(int q);			// seat q's entry here is of no member doing it: a claim kept
	bool ask_earlier(int q, Claim &cl);
	void claims_due();
	void claim(int q, int from);

	// repair.cpp
	bool still_on(int n, int q, bool primary, uint64_t &since);	// a node waited on: still doing it?
	void rebalance();
	void join_msg(const Msg &m);
	void joins_due();
};
