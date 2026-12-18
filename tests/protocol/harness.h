// What the protocol's tests (tests/protocol/main.cpp) share: CHECK, the layouts they use, a client's network and a client on
// given records (Cap, Scene), a node's surroundings (FakeIo), the messages they make up.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include "protocol/coordinator/client.h"
#include "protocol/device/client_roles.h"
#include "protocol/node/node.h"
#include "protocol/node/delivery/pushers.h"
#include "protocol/requester/requester.h"
#include "protocol/succession.h"

extern int checks;	// CHECKs run (tests/protocol/main.cpp)
extern int failures;	// ... of them failed: each said as it fails, the tests run on, and main says how many at the end

#define CHECK(c)                                                                     \
	do {                                                                         \
		checks++;                                                            \
		if (!(c)) {                                                          \
			failures++;                                                  \
			fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
		}                                                                    \
	} while (0)

// The tests' settings. The tests are written for no checkpoints (checkpoint_every 0): the tests of checkpoints set
// checkpoint_every themselves. direct_both_ways off: the messages the tests make up do not say whether their senders hear
// the node (HEARD), and a node would ask and answer them through others too (tested on its own: test_relay_heard and
// the like). chunks_kept 1: the tests of a prompt's values are written for one chunk kept
inline protocol::Settings settings_for_tests()
{
	protocol::Settings set;
	set.checkpoint_every = 0;
	set.direct_both_ways = false;
	set.chunks_kept = 1;
	return set;
}

// the tests' link, unless a test says another: the default (100 Mbit, datagrams of 1200 bytes of data)
inline const protocol::Link default_link;

// A request's client as a node starts it (protocol/io.h, ClientStart): the request (cut in the settings' chunks), the
// tokens the node has, the first attempt
inline protocol::ClientStart client_start(const protocol::Settings &set, uint32_t req_id, std::vector<int32_t> prompt, int n_gen,
					  std::vector<int32_t> tokens = {}, int requester = -1)
{
	protocol::ClientStart s;
	s.req_id = req_id;
	s.request.requester = requester;
	s.request.prompt = std::move(prompt);
	s.request.n_gen = n_gen;
	s.request.chunk_len = set.chunk_len;
	s.request.tokens = std::move(tokens);
	return s;
}

// What a test sets that no event of the protocol sets as it needs it: a protocol type that a test reaches into names
// this its friend (friend struct ::ProtocolTest), and the test goes through it here. Everything else a test reads
// through what each type gives, and drives through the protocol's events.
struct ProtocolTest {
	// what node or client x's contact holds, at the node (Contacts)
	static protocol::Contact &contact(protocol::Contacts &k, int x) { return x < k.lay.N ? k.nodes[x] : k.others_[x]; }
	// a request's wait (ValueWait): whether it is at a dead end, set as a test needs it; whether a node answered about
	// a value it waits for (ValueStore::missing)
	static bool &stuck(protocol::ValueWait &w) { return w.stuck_; }
	static bool answered(const protocol::ValueStore &v)
	{
		return std::any_of(v.exchanged_.begin(), v.exchanged_.end(), [](const auto &e) { return e.second.answers.has_value(); });
	}
	// the nodes it asked (AskedPeers), set as a test needs them
	static std::map<int, uint64_t> &pulled_at(protocol::AskedPeers &a) { return a.pulled_at; }
	static std::map<int, protocol::AskedPeers::Peer> &asked(protocol::AskedPeers &a) { return a.asked; }
	// the others' records (PeerRecords): the last stage's step and the window as told, set as a test needs it (lowered)
	static int32_t &top(protocol::PeerRecords &p) { return p.top_; }
	static int32_t &window(protocol::PeerRecords &p) { return p.least_front_; }
	// pushing to the late (LateReceivers): to whom, until when
	static std::map<int, uint64_t> &push_to(protocol::LateReceivers &l) { return l.push_to; }
	// a request's state (ShardState) and step being computed (StepComputation), set as a test needs them
	static bool &held(protocol::ShardState &s) { return s.held_; }
	static int32_t &done(protocol::ShardState &s) { return s.done_; }
	static bool &on(protocol::StepComputation &k) { return k.on_; }
	static int32_t pulled(const protocol::ShardState &s) { return s.pulled; }	// the last step whose input it pulled whole
	// the tokens kept (ValueStore), set as a test needs them
	static std::map<int32_t, protocol::KeptToken> &tokens(protocol::ValueStore &k) { return k.ys; }
	// the checkpoints a node's storage holds (StoredCheckpoints), by request, set as a test needs them
	static std::map<uint32_t, protocol::StoredCheckpoints::Held> &stored(protocol::StoredCheckpoints &s) { return s.held; }
	// state transfer at the taker (StateTransfer): how long it waits to ask for a whole state again; the step whose
	// checkpoint the snapshot being taken is for (ShardState::saving); set as a test needs them
	static uint64_t &gap(protocol::StateTransfer &r) { return r.gap_; }
	static int32_t &saving(protocol::ShardState &k) { return k.saving_; }
	// a node's insides (Node), which its events reach through the core alone, set as a test needs them: its requests,
	// to drive their things; its clock, to set the time without an event; its transport, contacts, directory and
	// membership, and the checkpoints its storage holds; and one of the core's own steps, a state dropped (all: the
	// head's values of no state too)
	static std::map<uint32_t, protocol::NodeRequest> &requests(protocol::Node &n) { return n.requests_; }
	// a test's made-up client of request r, which sends what the test makes up and no polls, heard of at t as its
	// polls every period would have it: a node that hears of no client for gone_ms takes its role over
	// (protocol/succession.h)
	static void client_heard(protocol::Node &n, uint32_t r, uint64_t t) { n.requests_.at(r).clients.heard_of(t); }
	static protocol::NodeClock &clock(protocol::Node &n) { return n.clock_; }
	static protocol::Transport &transport(protocol::Node &n) { return n.transport_; }
	static protocol::Contacts &contacts(protocol::Node &n) { return n.contacts_; }
	static protocol::Directory &directory(protocol::Node &n) { return n.directory_; }
	static protocol::Membership &membership(protocol::Node &n) { return n.membership_; }
	static protocol::OwnRecord &own_record(protocol::Node &n) { return n.own_record_; }
	static protocol::RecordExchange &record_exchange(protocol::Node &n) { return n.record_exchange_; }
	// where it is (Membership), set as a test needs it, against what its events would make: to break its invariants
	// (NodeChecks)
	static protocol::Membership::Weights &phase(protocol::Membership &m) { return m.phase_; }
	static int &weights(protocol::Membership &m) { return m.weights_; }
	static int &shard(protocol::Membership &m) { return m.shard_; }
	static bool &ready(protocol::Membership &m) { return m.ready_; }
	static std::set<uint32_t> &clients(protocol::Membership &m) { return m.clients_held; }
	// ... and of a request: the step being computed (StepComputation), catching up (ShardState)
	static bool &computing(protocol::StepComputation &s) { return s.on_; }
	static int32_t &computing_step(protocol::StepComputation &s) { return s.step_; }
	static bool &catching(protocol::ShardState &s) { return s.catching; }
	static bool &caught(protocol::ShardState &s) { return s.caught; }
	static protocol::StoredCheckpoints &checkpoints(protocol::Node &n) { return n.checkpoints_; }
	static void drop_state(protocol::Node &n, protocol::NodeRequest &c) { n.drop_state(c); }
	// a request's client (Client), set as a test needs it: its time, without an event; what it heard from node x and
	// sent it, and the nodes that said they heard from node n (NodeView); the fetches it started (Assignments); and
	// what it sends: a message of it, a question, one through others, the poll
	static uint64_t &now(protocol::Client &c) { return c.now_; }
	static protocol::Contact &contact(protocol::Client &c, int x) { return c.nodes_.contacts[x]; }
	static std::map<int, uint64_t> &hearers(protocol::Client &c, int n) { return c.nodes_.hearers[n]; }
	static std::map<int, std::pair<int, int>> &fetching(protocol::Client &c) { return c.assignments_.fetching_; }
	static protocol::Msg msg(const protocol::Client &c, protocol::MsgKind k) { return c.msg(k); }
	static void ask_to(protocol::Client &c, int n, protocol::Msg &&m) { c.ask_to(n, std::move(m)); }
	static void through_others(protocol::Client &c, int n, const protocol::Msg &m, bool reliable) { c.through_others(n, m, reliable); }
	static void poll(protocol::Client &c) { c.poll(); }
};

constexpr uint64_t S = 1000000000;	// a second: the poll period; gone_ms is four of them

// what node n concludes of the records of request c, as n is in it (pushers.h, Membership::facts): whether n, or node x
// (its output: output), pushes by them; whether node x is catching up
inline bool pushes_by_record(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return protocol::pushes_by_record(c, n.id, false, -1, -1, n.membership().facts());
}
inline bool pushes_by_record(const protocol::Node &n, const protocol::NodeRequest &c, int x, bool output)
{
	return protocol::pushes_by_record(c, x, output, -1, -1, n.membership().facts());
}
inline bool catching_up(const protocol::Node &n, const protocol::NodeRequest &c, int x)
{
	return protocol::catching_up(c, x, n.membership().facts());
}
// ... and of its own state of c: whether it is usable; where n takes it from, with none, of the checkpoints its storage
// holds; whether n pulls a checkpoint to take (start_source, fetching)
inline bool usable(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return c.state.usable(n.membership().ready(), c.wait);
}
inline protocol::StateRecovery::Source start_source(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return start_source(c, n.checkpoints().of(c.id), n.membership().facts());
}
inline bool fetching(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return fetching(c, n.checkpoints().of(c.id), n.membership().facts());
}
constexpr uint64_t MS = 1000000;

// ---- a client on given records

struct Cap : protocol::NodeNetwork {
	std::vector<std::pair<int, protocol::Msg>> out;
	std::vector<std::string> lines;
	void send(int to, protocol::Msg &&m) override { out.push_back({ to, std::move(m) }); }
	void datagram(int to, protocol::Msg &&m) override { out.push_back({ to, std::move(m) }); }
	void multicast(protocol::Msg &&, int) override {}
	void log(const std::string &l) override { lines.push_back(l); }

	std::vector<const std::pair<int, protocol::Msg> *> of(protocol::MsgKind k) const
	{
		std::vector<const std::pair<int, protocol::Msg> *> v;
		for (const auto &x : out)
			if (x.second.h.type == k)
				v.push_back(&x);
		return v;
	}
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
	}
};

// 2 stages of 2 shards, 8 nodes: nodes n and n + 4 are on shard n; node n stores shards n mod 4 and the
// next. One client (endpoint 8, on node 0's device), request 1: a prompt of one step, 4 tokens to generate. (G stages
// of 2 shards: 4 G nodes, node n and n + 2 G on shard n, the client endpoint 4 G.)
inline protocol::Settings scene_settings()
{
	protocol::Settings set = settings_for_tests();
	set.chunk_len = 64;	// the prompt of 20 tokens is one step
	return set;
}

struct Scene {
	protocol::Layout lay;
	protocol::Settings set;
	Cap net;
	protocol::Client c;

	// G stages of two shards, two nodes each; request 1 of a prompt of one step and n_gen tokens (step k gives token k)
	explicit Scene(int G = 2, int n_gen = 4)
		: lay(protocol::ring_layout(G, 2, 4 * G, 2, 0)), set(scene_settings()),
		  c(lay, set, net, 4 * G, client_start(set, 1, std::vector<int32_t>(20, 5), n_gen))
	{
		c.start(1 * S);
		c.tick(1 * S);	// the first poll
	}
	// node n's record: on its home shard, ready, request 1 in `attempt`, done up to `done`, holding its next
	// step's input or not
	protocol::NodeRecord rec(int n, bool usable = true, uint64_t attempt = protocol::make_attempt(1, -1), int32_t done = -1,
		   bool has_input = false) const
	{
		protocol::NodeRecord r;
		r.shard = lay.home(n);
		r.ready = true;
		r.version = 1u << 20;
		r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
		r.requests = { protocol::RequestStatus{ 1, attempt, done, usable, has_input } };
		return r;
	}
	std::map<int, protocol::NodeRecord> all(uint64_t attempt = protocol::make_attempt(1, -1)) const
	{
		std::map<int, protocol::NodeRecord> m;
		for (int n = 0; n < lay.N; n++)
			m[n] = rec(n, true, attempt);
		return m;
	}
	// node n's answer to the latest poll, or to the one `polls_late` before it (an answer that came late)
	void tell(uint64_t t, int n, const protocol::NodeRecord &r, uint16_t why = protocol::REC_POLL, int to = -1, uint32_t polls_late = 0)
	{
		protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_RECORD, 1, 0, 0, 0);
		protocol::RecordMsg x;
		x.why = why;
		x.echo = c.polls().poll_no() - polls_late;
		x.refused = to;
		x.record = r;
		protocol::encode(m, x);
		m.h.src = n;
		c.message(t, std::move(m));
	}
	// the tokens from the first the client lacks to k - 1, from node `from`, at t
	void tokens(uint64_t t, int k, int from = 3)
	{
		for (int i = (int)c.tokens().out().size(); i < k; i++)
			token(t, from, i, 7);
	}
	void token(uint64_t t, int from, int k, int32_t tok)
	{
		protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_VALUE, 1, 0, 0, 0);
		protocol::encode(m.h, protocol::token_header(c.M - 1 + k));
		m.h.src = from;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		c.message(t, std::move(m));
	}
	// the nodes of `who` answer the poll that is out, then the period at t runs
	void period(uint64_t t, const std::map<int, protocol::NodeRecord> &who)
	{
		for (const auto &[n, r] : who)
			tell(t - S / 2, n, r);
		net.out.clear();
		c.tick(t);
	}
};

// ---- a node on given messages

// a node's surroundings: its network, compute side and storage (NodeIo), and its device's clients (ClientRoleHost: the
// clients it was asked to hold, and to hold no more)
struct FakeIo : protocol::NodeIo, protocol::ClientRoleHost {
	std::vector<std::string> lines;
	std::vector<protocol::ClientStart> begun;
	std::vector<uint32_t> ended;
	void client_begins(uint64_t, protocol::ClientStart &&s) override { begun.push_back(std::move(s)); }
	void client_ends(uint64_t, uint32_t r) override { ended.push_back(r); }
	int loads = 0, restores = 0;
	std::vector<std::vector<char>> blobs;	// the states restored, in order
	std::vector<std::pair<int, protocol::Msg>> out;	// what the node sent, to whom
	int reliably = 0;			// ... of it, over a connection
	void send(int to, protocol::Msg &&m) override
	{
		reliably++;
		out.emplace_back(to, std::move(m));
	}
	void datagram(int to, protocol::Msg &&m) override { out.emplace_back(to, std::move(m)); }
	std::vector<protocol::Msg> mc;			// what it multicast
	std::vector<int> mc_to;			// ... to which stage, each
	void multicast(protocol::Msg &&m, int g) override
	{
		mc.push_back(std::move(m));
		mc_to.push_back(g);
	}
	std::vector<uint64_t> wakes;		// when the node asked to be woken (woken)
	void wake_at(uint64_t t) override { wakes.push_back(t); }
	void log(const std::string &l) override { lines.push_back(l); }
	std::vector<std::pair<uint32_t, int32_t>> jobs;	// the steps given to compute: request, step
	std::vector<bool> again;			// ... and whether the next step is of as many tokens
	std::vector<bool> finals;			// ... and whether its head runs
	void compute(protocol::StepJob &&j) override
	{
		jobs.emplace_back(j.req_id, j.step);
		again.push_back(j.again);
		finals.push_back(j.final);
	}
	std::vector<std::pair<uint32_t, int32_t>> heads;	// the head's rows asked of it: request, step
	std::vector<std::vector<char>> head_inputs;		// ... on that input
	void head(uint32_t r, int32_t st, std::vector<char> &&input) override
	{
		heads.emplace_back(r, st);
		head_inputs.push_back(std::move(input));
	}
	// partial sums given to add: their sum (their first bytes added) is what the compute side goes on with, and
	// what it gives back when the test says (give_sums)
	struct Add {
		uint32_t req_id, state_version;
		int32_t step;
		uint32_t allreduce;
		std::vector<std::vector<char>> partials;
		std::vector<char> sum;
	};
	std::vector<Add> adds, to_give;
	void allreduce_in(uint32_t r, uint32_t v, int32_t st, uint32_t a, protocol::AllreduceInput &&in) override
	{
		switch (in.what) {
		case protocol::AllreduceInput::PARTIALS:
			add(r, v, st, a, std::move(in.parts));
			return;
		case protocol::AllreduceInput::SLICE:
			add_slice(r, v, st, a, in.slice, std::move(in.parts));
			return;
		case protocol::AllreduceInput::SUM:
			sums.push_back(std::move(in.sum));
			return;
		}
	}
	void add(uint32_t r, uint32_t v, int32_t st, uint32_t a, std::vector<std::vector<char>> &&partials)
	{
		std::vector<char> s(8, 0);
		for (const auto &p : partials)
			if (!p.empty())
				s[0] = (char)(s[0] + p[0]);
		sums.push_back(s);
		adds.push_back(Add{ r, v, st, a, std::move(partials), s });
		to_give.push_back(adds.back());
	}
	void give_sums(protocol::Node &n, uint64_t t)
	{
		for (Add &a : to_give)
			n.sum_out(t, n.membership().load_epoch(), a.req_id, a.state_version, a.step, a.allreduce, std::move(a.sum));
		to_give.clear();
	}
	std::vector<std::vector<char>> sums;	// what the compute side was given to go on
	// a slice of the partial sums given to add: that slice of the sum (of their size, their first bytes added), given
	// back when the test says (give_slices)
	struct AddSlice {
		uint32_t req_id, state_version;
		int32_t step;
		uint32_t allreduce, slice;
		std::vector<std::vector<char>> slices;
		std::vector<char> sum;
	};
	std::vector<AddSlice> slice_adds, slices_to_give;
	void add_slice(uint32_t r, uint32_t v, int32_t st, uint32_t a, uint32_t sl, std::vector<std::vector<char>> &&slices)
	{
		std::vector<char> s(slices.empty() ? 0 : slices[0].size(), 0);
		for (const auto &p : slices)
			if (!p.empty() && !s.empty())
				s[0] = (char)(s[0] + p[0]);
		slice_adds.push_back(AddSlice{ r, v, st, a, sl, std::move(slices), s });
		slices_to_give.push_back(slice_adds.back());
	}
	void give_slices(protocol::Node &n, uint64_t t)
	{
		const auto give = std::move(slices_to_give);
		slices_to_give.clear();
		for (const AddSlice &a : give)
			n.sum_out(t, n.membership().load_epoch(), a.req_id, a.state_version, a.step, a.allreduce, std::vector<char>(a.sum));
	}
	void forget(uint32_t) override {}
	int snapshots = 0;
	void snapshot(uint32_t, uint32_t) override { snapshots++; }
	void restore(uint32_t, uint32_t, int32_t, std::vector<char> &&blob) override
	{
		restores++;
		blobs.push_back(std::move(blob));
	}
	void load(int, int, uint32_t) override { loads++; }
	std::map<std::tuple<uint32_t, int, int32_t>, std::vector<char>> flash;	// the checkpoints
	int drops = 0;
	bool flash_full = false;	// a checkpoint cannot be written
	size_t flash_room = SIZE_MAX;	// what may wait to be written, besides one (written at once: the copies coming)
	bool checkpoint_put(uint32_t c, int q, int32_t i, std::vector<char> &&d) override
	{
		if (flash_full)
			return false;
		flash[{ c, q, i }] = std::move(d);
		return true;
	}
	bool checkpoint_room(size_t coming, size_t bytes) const override
	{
		return !flash_full && (coming == 0 || coming + bytes <= flash_room);
	}
	std::vector<std::tuple<uint32_t, int, int32_t>> reads;	// asked of the storage, told by give_reads
	void checkpoint_read(uint32_t c, int q, int32_t i) override { reads.push_back({ c, q, i }); }
	void give_reads(protocol::Node &n, uint64_t t)
	{
		const auto rs = std::move(reads);
		reads.clear();
		for (const auto &[c, q, i] : rs) {
			auto it = flash.find({ c, q, i });
			n.checkpoint_read_done(t, c, q, i, it != flash.end(), it != flash.end() ? std::vector<char>(it->second) : std::vector<char>());
		}
	}
	void checkpoint_drop(uint32_t c, int q, int32_t i) override { drops += (int)flash.erase({ c, q, i }); }
	uint32_t incarnation = 0;	// the incarnation kept, learnt from the others
	void incarnation_kept(uint32_t v) override { incarnation = v; }
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
	}
};

// a K_REQUEST message for request `req_id` (its requester's, or a node's), in attempt `attempt`
inline protocol::Msg request_msg(const protocol::Request &q, uint64_t attempt, int src, uint32_t req_id = 1)
{
	protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_REQUEST, req_id, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = protocol::pack_request(q);
	return m;
}

// a client's assignment of a node to `shard`, the node's record at version `version` seen
inline protocol::Msg assign_msg(int shard, uint64_t version, int src, const std::vector<protocol::StayingNode> &keep)
{
	protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_ASSIGN, 0, 0, 0, 0);
	protocol::encode(m, protocol::AssignMsg{ shard, version, -1, keep });
	m.h.src = src;
	return m;
}

// why a record that a node sent was told, the HEARD bit aside
inline uint16_t why_of(const protocol::Msg &m)
{
	return protocol::why_of(m.h);
}

// node src's record, told for `why` (REC_*); one to a client names its request (req_id)
inline protocol::Msg record_msg(const protocol::NodeRecord &r, int src, uint16_t why = protocol::REC_PERIODIC, uint32_t req_id = 0)
{
	protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_RECORD, req_id, 0, 0, 0);
	protocol::RecordMsg x;
	x.why = why;
	x.record = r;
	protocol::encode(m, x);
	m.h.src = src;
	return m;
}

// the status of the one request in each record a node told node x for `why` (REC_*), in order
inline std::vector<protocol::RequestStatus> told_status(const FakeIo &io, int x, uint16_t why = protocol::REC_PERIODIC)
{
	std::vector<protocol::RequestStatus> out;
	for (const auto &[y, m] : io.out) {
		protocol::RecordMsg r;
		if (y == x && m.h.type == protocol::K_RECORD && why_of(m) == why && protocol::decode(m, r) && r.record.requests.size() == 1)
			out.push_back(r.record.requests[0]);
	}
	return out;
}

// node src's state of request 1 on shard q after step `step`, as state transfer sends it
inline protocol::Msg state_from(int src, int q, uint64_t attempt, int32_t step, const protocol::Snapshot &st)
{
	protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_STATE, 1, (uint32_t)step, 0, 0);
	protocol::encode(m.h, protocol::BulkHeader{ protocol::ValueName{ protocol::V_STATE, 0, q, step, 0 } });
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = protocol::pack_snapshot(st);
	return m;
}

// other nodes' records passed on by node src (REC_OF): for each, the node, its shard, whether it is
// ready and the record's version
inline protocol::Msg passed_on_msg(const std::vector<protocol::RecordOf> &recs, int src)
{
	protocol::Msg m = protocol::make_msg((uint16_t)protocol::K_RECORD, 0, 0, 0, 0);
	protocol::encode(m, protocol::RecordsOfMsg{ -1, false, recs });
	m.h.src = src;
	return m;
}

// The tests build and read the messages' data through the messages' types (msg.h); these are the shapes they use most.

// names the value a message carries (K_VALUE, K_CHECKPOINT, K_STATE), its header's other fields as they are
inline void name_value(protocol::MsgHeader &h, const protocol::ValueName &n)
{
	if (h.type == protocol::K_VALUE) {
		protocol::ValueHeader v = protocol::value_header(h);
		v.name = n;
		protocol::encode(h, v);
	} else {
		protocol::BulkHeader b = protocol::bulk_header(h);
		b.name = n;
		protocol::encode(h, b);
	}
}

// a record's data (K_RECORD), with the names that go with it; the record and the names a K_RECORD carries
inline std::vector<char> record_data(const protocol::NodeRecord &r, const std::vector<protocol::ValueName> &names = {})
{
	protocol::Msg m;
	protocol::RecordMsg x;
	x.record = r;
	x.names = names;
	protocol::encode(m, x);
	return m.data;
}
inline bool read_record(const protocol::Msg &m, protocol::NodeRecord &r, std::vector<protocol::ValueName> &names)
{
	protocol::RecordMsg x;
	const bool ok = protocol::decode(m, x);
	r = x.record;
	names = x.names;
	return ok;
}

// a pull's data (K_PULL): what it wants, or questions alone (as a client or a requester asks); what a pull wants, and
// the names of its items
inline std::vector<char> pull_data(const std::vector<protocol::PullItem> &items)
{
	protocol::Msg m;
	protocol::encode(m, protocol::PullMsg{ -1, items });
	return m.data;
}
inline std::vector<char> ask_data(const std::vector<protocol::ValueName> &names)
{
	std::vector<protocol::PullItem> items;
	for (const protocol::ValueName &n : names)
		items.push_back(protocol::question(n));
	return pull_data(items);
}
inline bool read_pull(const protocol::Msg &m, std::vector<protocol::PullItem> &items)
{
	protocol::PullMsg p;
	const bool ok = protocol::decode(m, p);
	items = p.items;
	return ok;
}
inline bool pulled_names(const protocol::Msg &m, std::vector<protocol::ValueName> &names)
{
	std::vector<protocol::PullItem> items;
	const bool ok = read_pull(m, items);
	names.clear();
	for (const protocol::PullItem &w : items)
		names.push_back(w.name);
	return ok;
}

// a client's poll (K_POLL): what its header says, and its data
inline protocol::PollMsg poll_in(const protocol::Msg &m)
{
	protocol::PollMsg p;
	protocol::decode(m, p);
	return p;
}
inline bool read_poll(const protocol::Msg &m, protocol::PollData &d)
{
	protocol::PollMsg p;
	const bool ok = protocol::decode(m, p);
	d = p.data;
	return ok;
}

// the nodes that stay, by request, in an assignment (K_ASSIGN)
inline bool read_keep(const protocol::Msg &m, std::vector<protocol::StayingNode> &keep)
{
	protocol::AssignMsg a;
	const bool ok = protocol::decode(m, a);
	keep = a.keep;
	return ok;
}

// ---- the fixtures of several files' tests, written as the tests are: in the namespaces every test file uses

using namespace base;
using namespace protocol;

// node x of a layout, loaded at 1 s, request 1 from its requester; its shard's other node (home(x): nodes 0 - 3 are on
// shards 0 - 3) heard when the test says, its record saying the request's empty state usable: as far on as node x,
// and before it (lower-numbered), it stays by the guard's rule, and node x can be spared
struct RoleScene {
	Layout lay = ring_layout(2, 2, 10, 2, 0);		// S = 4: nodes 4 - 9 can be spared by the layout
	Settings set = settings_for_tests();
	FakeIo io;
	std::unique_ptr<Node> n;
	Request r;
	const int requester = 2 * lay.N;
	NodeRecord mate;
	int x;

	explicit RoleScene(int node) : x(node)
	{
		n = std::make_unique<Node>(lay, default_link, set, x, io, io);
		n->start(1 * S, 1, lay.stores[x]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		mate.shard = lay.home(x);
		mate.ready = true;
		mate.version = 1ull << 32;
		r.requester = requester;
		r.n_gen = 4;
		r.prompt.assign(20, 5);
		mate.requests = { RequestStatus{ 1, make_attempt(1, -1), -1, true } };
	}
	void mate_heard(uint64_t t)
	{
		mate.counter++;
		n->message(t, record_msg(mate, lay.home(x)));
	}
	void request(uint64_t t) { n->message(t, request_msg(r, make_attempt(1, -1), requester)); }
	// node `on`'s client's first poll of node x (its client endpoint's)
	Msg poll_of_client_on(int on, uint64_t t)
	{
		Cap cap;
		Client c(lay, set, cap, lay.client_of(on), client_start(set, 1, r.prompt, r.n_gen, {}, requester));
		c.start(t);
		c.tick(t);
		for (auto &[to, m] : cap.out)
			if (to == x && m.h.type == K_POLL)
				return m;
		return Msg{};
	}
};

inline const Msg *assign(const Cap &net, int *to = nullptr)
{
	const auto v = net.of(K_ASSIGN);
	if (v.size() != 1)
		return nullptr;
	if (to)
		*to = v[0]->first;
	return &v[0]->second;
}

// the K_PULLs a node sent, to whom
inline std::vector<std::pair<int, std::vector<PullItem>>> pulls_of(const FakeIo &io)
{
	std::vector<std::pair<int, std::vector<PullItem>>> v;
	for (const auto &[x, m] : io.out)
		if (m.h.type == K_PULL) {
			std::vector<PullItem> w;
			CHECK(read_pull(m, w));
			v.push_back({ x, w });
		}
	return v;
}

// the names of the REC_NO records a node sent to x
inline std::vector<ValueName> said_to(const FakeIo &io, int x)
{
	std::vector<ValueName> all;
	for (const auto &[y, m] : io.out)
		if (y == x && m.h.type == K_RECORD && why_of(m) == REC_NO) {
			NodeRecord r;
			std::vector<ValueName> names;
			CHECK(read_record(m, r, names));
			all.insert(all.end(), names.begin(), names.end());
		}
	return all;
}

// a value or one of its pieces as node src sends it, of request 1 in attempt 1
inline Msg value_from(const ValueName &n, std::vector<char> data, int src)
{
	Msg v = make_msg((uint16_t)K_VALUE, 1, 0, 0, 1);
	name_value(v.h, n);
	v.h.attempt = make_attempt(1, -1);
	v.h.src = src;
	v.data = std::move(data);
	return v;
}

// a pull by node src of request 1, its node having waited `waited` ms (-1: not said)
inline Msg pull_from(const std::vector<PullItem> &w, int src, int waited)
{
	Msg m = make_msg((uint16_t)K_PULL, 1, 0, 0, 0);
	m.h.attempt = make_attempt(1, -1);
	m.h.src = src;
	m.h.aux = waited + 1;
	m.data = pull_data(w);
	return m;
}

inline PullItem want(const ValueName &n, uint16_t how)
{
	PullItem w;
	w.name = n;
	w.how = how;
	return w;
}

// 2 stages of P shards (2 unless said), 4P nodes (node x on shard x mod 2P), the node under test node 4 (shard 0,
// stage 0, when P is 2), values in pieces of 2 bytes; request 1 begun (node 4 computes its step 0), then nodes 0, 1
// and 5 told ready, with request 1 usable at step -1
struct TestBed {
	Layout lay;
	Link link;
	Settings set;
	FakeIo io;
	std::unique_ptr<Node> n;
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	explicit TestBed(int self = 4, std::vector<int> domains = {}, int P = 2)
	{
		lay = ring_layout(2, P, 4 * P, 2, 0);
		set = settings_for_tests();
		set.assign_guard = false;
		link.datagram_max = 2;
		if (!domains.empty())
			lay.set_domains(domains);
		n = std::make_unique<Node>(lay, link, set, self, io, io);
		n->start(1 * S, 1, lay.stores[self]);
		n->loaded(1 * S + 1, n->membership().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.tokens = { 70 };
		n->message(++t, request_msg(q, make_attempt(1, -1), 8));
		for (int x : { 0, 1, 5 })
			if (x != self)
				told(x, x % lay.S, true);
	}
	void told(int x, int shard, bool usable, int32_t done = -1, bool catching = false)
	{
		NodeRecord r;
		r.shard = shard;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		RequestStatus said{ 1, make_attempt(1, -1), done, usable };
		said.catching = catching;
		r.requests.push_back(said);
		n->message(++t, record_msg(r, x));
	}
	// node x's answer to a question: of each of the names, that it has it (NAME_HAVE) or that it is on its way
	// (NAME_COMING, for aux - 1 ms more at most), or (no bits) that it has not
	void said(int x, const std::vector<ValueName> &names, uint8_t bits, int aux) { n->message(++t, said_msg(x, names, bits, aux)); }
	Msg said_msg(int x, const std::vector<ValueName> &names, uint8_t bits, int aux)
	{
		NodeRecord r;
		r.shard = x % lay.S;
		r.ready = true;
		r.version = 1u << 20;
		r.counter = ++counter;
		r.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, true });
		std::vector<ValueName> ns = names;
		for (ValueName &nm : ns)
			nm.kind |= bits;
		Msg m = make_msg((uint16_t)K_RECORD, 1, 0, 0, 0);
		m.h.flags = REC_NO;
		m.h.src = x;
		m.h.attempt = make_attempt(1, -1);
		m.h.aux = aux;
		m.data = record_data(r, ns);
		return m;
	}
	const NodeRequest &c() { return n->requests().at(1); }
};
