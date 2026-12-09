// The protocol core (the design notes, sections 3 and 8): every rule of the distributed layer,
// for one node. Single-threaded and deterministic: it does no I/O, reads no clock and computes nothing
// of the model. Events come in as calls (each with the time), effects go out through Io. The runtime
// (swarm/runtime/) drives it with sockets, threads and the model; the drill (swarm/drill/) drives
// hundreds of them with a made-up network, made-up compute and virtual time.
//
// A node is two parts with a narrow seam between them:
//   Membership (membership.h): the control plane: the view, whether nodes are there, the procedures
//              that change entries, and this node's role (idle, loading, joining, a copy, the primary);
//              it knows nothing of sequences
//   Data (data.h): the data plane: sequences, steps, syncs, passes, kept messages, the owner, copies
//              following their primary; it reads the view and the role and changes neither
// The seam: Membership tells Data when the role changes, and asks it for snapshots (and to drop
// them); Data asks Membership to look at a seat it waits on and to correct a sender whose view is
// old, tells it every snapshot for a node joining is sent, and reads the role, the view, the
// followers, the seats without a primary and the primary of the seat this node joins. Core owns what
// the compute side holds (the epoch, the share in memory): reading a share starts a new epoch.
//
// One rule keeps both going: whoever waits asks, and keeps asking at a fixed rate; whoever is asked
// answers from what it has itself. The control plane's form of it is reconciliation (look.cpp), the
// data plane's the pull (pull.cpp). No node sets a deadline for another's work.
//
// The compute side is an ordered queue of jobs: steps, replays, snapshots, restores, sequences
// dropped, shares read. Reading a share starts a new epoch, and what the compute side reports carries
// the epoch it was in: the core ignores what is of an older one. A step or a replay whose position is
// not its state's is refused as out of step: the core never computes on a state it is wrong about.
#pragma once
#include <cstdint>
#include <deque>
#include <string>
#include <vector>

#include "swarm/core/data.h"
#include "swarm/core/layout.h"
#include "swarm/core/membership.h"
#include "swarm/core/view.h"
#include "swarm/net/wire.h"

// what the core asks of the network (the client's core asks only this)
struct Net {
	virtual ~Net() = default;
	virtual void send(int to, Msg &&m) = 0;		// reliable, in order per peer (TCP), until
							// Core::closed: what was not delivered then is lost
	virtual void datagram(int to, Msg &&m) = 0;	// may be lost (UDP)
	virtual void multicast(Msg &&m) = 0;		// to the primaries of this node's split group (UDP)
	virtual bool to_client(const std::string &ip, int port, Msg &&m) = 0;	// false: not connected now
	virtual void log(const std::string &line) = 0;
};

// what the core asks of the compute side: one queue, done in this order
struct Compute {
	virtual ~Compute() = default;
	virtual void compute(Job &&j) = 0;		// then Core::done (and Core::part_out at each sync)
	virtual void sum_in(uint32_t seq, uint64_t round, int32_t pos, uint32_t sync,
			    std::vector<std::vector<char>> &&parts) = 0;	// a sync's parts in rank order
	virtual void abort(uint32_t seq) = 0;		// leave the step being computed (out of the queue)
	virtual void replay(uint32_t seq, int32_t pos, int T, std::vector<char> &&packed) = 0;
	virtual void finish(uint32_t seq, uint64_t round, int32_t end_pos) = 0;	// ended: log its state, drop it
	virtual void forget(uint32_t seq) = 0;		// its state goes
	virtual void snapshot(uint32_t seq) = 0;	// the whole state (then Core::snapshot_ready)
	virtual void restore(uint32_t seq, int32_t n_past, std::vector<char> &&blob) = 0;
	// read seat's share (from storage; from >= 0: copied from that node's storage into this one's
	// first: then Core::stored) as epoch `epoch`: every state goes; then Core::loaded
	virtual void load(int seat, int from, uint32_t epoch) = 0;
	virtual void unstore(int seat) = 0;		// seat's share leaves this node's storage
};

// what a node's core asks of the world around it
struct Io : Net, Compute {};

struct Core {
	const Layout &lay;
	const int id;
	Io &io;
	uint32_t inc = 1;			// this process's incarnation (a restart: + 1)
	uint32_t epoch = 0;			// the compute side's, as of the jobs given
	int share = -1;				// the seat whose share is in memory (-1: none, or being read)
	int reading = -1;			// the seat whose share is being read (Core::load), else -1
	uint64_t now = 0, started = 0;
	bool shutting = false;
	std::deque<Msg> selfq;			// sent to itself, handled after the event
	Membership m;
	Data d;

	Core(const Layout &l, int id_, Io &io_) : lay(l), id(id_), io(io_), m(*this), d(*this) {}

	// events (from the compute side: with the epoch it was in)
	void start(uint64_t t);
	void message(uint64_t t, Msg &&msg);	// msg.h.src: the sending node (>= lay.N: the client)
	void closed(uint64_t t, int peer);	// the connection to peer was reset: what it held is lost
	void tick(uint64_t t);			// at least every tick_ns()
	void part_out(uint64_t t, uint32_t ep, uint32_t seq, uint64_t round, int32_t pos, uint32_t sync,
		      std::vector<char> &&part);
	void done(uint64_t t, uint32_t ep, Done &&dn);
	void out_of_step(uint64_t t, uint32_t ep, uint32_t seq);	// a replay refused
	void snapshot_ready(uint64_t t, uint32_t ep, uint32_t seq, int32_t n_past, std::vector<char> &&blob);
	void loaded(uint64_t t, uint32_t ep, bool ok);
	void stored(uint64_t t, int seat);	// a copy is in this node's storage now (whatever the epoch)
	uint64_t tick_ns() const { return lay.beat_ns() / 2; }

	// what the role says
	int seat() const { return m.role.held(); }
	bool is_primary() const { return m.role.kind == Role::primary; }
	bool is_owner() const { return is_primary() && m.role.q == 0; }
	uint64_t beats(uint64_t n) const { return n * lay.beat_ns(); }

	// sending
	void send(int to, Msg &&msg);
	void send_seat(int q, Msg &&msg);		// to its primary in this node's view
	void load(int q, int from);			// a share read: a new epoch, every state gone
	Msg msg(MsgType t);				// from this node: src, inc set
	void logf(const char *fmt, ...) __attribute__((format(printf, 2, 3)));

private:
	void receive(Msg &&msg);
	void drain();
};
