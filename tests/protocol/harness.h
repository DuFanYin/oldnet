// What the protocol's tests (main.cpp) share: CHECK, the layouts they use, a client's network and a client on
// given records (Cap, Scene), a node's surroundings (FakeIo), the messages they make up.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <string>

#include "protocol/client.h"
#include "protocol/node.h"

extern int checks;	// CHECKs passed (main.cpp)

#define CHECK(c)                                                                     \
	do {                                                                         \
		checks++;                                                            \
		if (!(c)) {                                                          \
			fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #c); \
			exit(1);                                                     \
		}                                                                    \
	} while (0)

// The tests' settings. The tests are written for no checkpoints (checkpoint_every 0): the tests of checkpoints set
// checkpoint_every themselves. relay_heard off: the messages the tests make up do not say whether their senders hear
// the node (HEARD), and a node would ask and answer them through others too (tested on its own: test_relay_heard and
// the like). chunks_kept 1: the tests of a prompt's values and checkpoints are written for one chunk kept, a
// checkpoint after every chunk (test_checkpoint_steps takes others)
inline Settings settings_for_tests()
{
	Settings set;
	set.checkpoint_every = 0;
	set.relay_heard = false;
	set.chunks_kept = 1;
	return set;
}

// the tests' link, unless a test says another: the default (100 Mbit, datagrams of 1200 bytes of data)
inline const Link default_link;

constexpr uint64_t S = 1000000000;	// a second: the poll period; gone_ms is four of them
constexpr uint64_t MS = 1000000;

// ---- a client on given records

struct Cap : Net {
	std::vector<std::pair<int, Msg>> out;
	std::vector<std::string> lines;
	void send(int to, Msg &&m) override { out.push_back({ to, std::move(m) }); }
	void datagram(int to, Msg &&m) override { out.push_back({ to, std::move(m) }); }
	void multicast(Msg &&, int) override {}
	void log(const std::string &l) override { lines.push_back(l); }

	std::vector<const std::pair<int, Msg> *> of(Kind k) const
	{
		std::vector<const std::pair<int, Msg> *> v;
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
// next. One client (endpoint 8), request 1: a prompt of one step, 4 tokens to generate. (G stages of 2 shards:
// 4 G nodes, node n and n + 2 G on shard n, the client endpoint 4 G.)
inline Settings scene_settings()
{
	Settings set = settings_for_tests();
	set.chunk_len = 64;	// the prompt of 20 tokens is one step
	return set;
}

struct Scene {
	Layout lay;
	Settings set;
	Cap net;
	ClientProtocol c;

	explicit Scene(int G = 2)
		: lay(ring_layout(G, 2, 4 * G, 2, 0)), set(scene_settings()), c(lay, set, net, 4 * G, 1, std::vector<int32_t>(20, 5), 4)
	{
		c.start(1 * S);
		c.tick(1 * S);	// the first poll
	}
	// node n's record: on its home shard, ready, request 1 in `attempt`, done up to `done`, holding its next
	// step's input or not
	Record rec(int n, bool usable = true, uint64_t attempt = make_attempt(1, -1), int32_t done = -1,
		   bool has_input = false) const
	{
		Record r;
		r.shard = lay.home(n);
		r.ready = true;
		r.version = 1u << 20;
		r.stores.assign(lay.stores[n].begin(), lay.stores[n].end());
		r.requests = { Said{ 1, attempt, done, usable, has_input } };
		return r;
	}
	std::map<int, Record> all(uint64_t attempt = make_attempt(1, -1)) const
	{
		std::map<int, Record> m;
		for (int n = 0; n < lay.N; n++)
			m[n] = rec(n, true, attempt);
		return m;
	}
	// node n's answer to the latest poll, or to the one `polls_late` before it (an answer that came late)
	void tell(uint64_t t, int n, const Record &r, uint16_t why = REC_POLL, int to = -1, uint32_t polls_late = 0)
	{
		Msg m = make_msg((uint16_t)K_RECORD, 0, c.poll_no - polls_late, 0, 0);
		m.h.flags = why;
		m.h.to = to;
		m.h.src = n;
		m.data = pack_record(r);
		c.message(t, std::move(m));
	}
	void token(uint64_t t, int from, int k, int32_t tok)
	{
		Msg m = make_msg((uint16_t)K_VALUE, 1, 0, 0, 0);
		set_name(m.h, Name{ V_TOKEN, 0, 0, c.M - 1 + k });
		m.h.src = from;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		c.message(t, std::move(m));
	}
	// the nodes of `who` answer the poll that is out, then the period at t runs
	void period(uint64_t t, const std::map<int, Record> &who)
	{
		for (const auto &[n, r] : who)
			tell(t - S / 2, n, r);
		net.out.clear();
		c.tick(t);
	}
};

// ---- a node on given messages

struct FakeIo : Io {
	std::vector<std::string> lines;
	int loads = 0, restores = 0;
	std::vector<std::vector<char>> blobs;	// the states restored, in order
	std::vector<std::pair<int, Msg>> out;	// what the node sent, to whom
	int reliably = 0;			// ... of it, over a connection
	void send(int to, Msg &&m) override
	{
		reliably++;
		out.emplace_back(to, std::move(m));
	}
	void datagram(int to, Msg &&m) override { out.emplace_back(to, std::move(m)); }
	std::vector<Msg> mc;			// what it multicast
	std::vector<int> mc_to;			// ... to which stage, each
	void multicast(Msg &&m, int g) override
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
	void compute(Job &&j) override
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
	void add(uint32_t r, uint32_t v, int32_t st, uint32_t a, std::vector<std::vector<char>> &&partials) override
	{
		std::vector<char> s(8, 0);
		for (const auto &p : partials)
			if (!p.empty())
				s[0] = (char)(s[0] + p[0]);
		sums.push_back(s);
		adds.push_back(Add{ r, v, st, a, std::move(partials), s });
		to_give.push_back(adds.back());
	}
	void give_sums(NodeProtocol &n, uint64_t t)
	{
		for (Add &a : to_give)
			n.sum_made(t, n.load_epoch, a.req_id, a.state_version, a.step, a.allreduce, std::move(a.sum));
		to_give.clear();
	}
	std::vector<std::vector<char>> sums;	// what the compute side was given to go on
	void sum_in(uint32_t, uint32_t, int32_t, uint32_t, std::vector<char> &&s) override { sums.push_back(std::move(s)); }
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
	void add_slice(uint32_t r, uint32_t v, int32_t st, uint32_t a, uint32_t sl, std::vector<std::vector<char>> &&slices) override
	{
		std::vector<char> s(slices.empty() ? 0 : slices[0].size(), 0);
		for (const auto &p : slices)
			if (!p.empty() && !s.empty())
				s[0] = (char)(s[0] + p[0]);
		slice_adds.push_back(AddSlice{ r, v, st, a, sl, std::move(slices), s });
		slices_to_give.push_back(slice_adds.back());
	}
	void give_slices(NodeProtocol &n, uint64_t t)
	{
		const auto give = std::move(slices_to_give);
		slices_to_give.clear();
		for (const AddSlice &a : give)
			n.slice_made(t, n.load_epoch, a.req_id, a.state_version, a.step, a.allreduce, a.slice, std::vector<char>(a.sum));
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
	bool checkpoint_put(uint32_t c, int q, int32_t i, std::vector<char> &&d) override
	{
		if (flash_full)
			return false;
		flash[{ c, q, i }] = std::move(d);
		return true;
	}
	std::vector<std::tuple<uint32_t, int, int32_t>> reads;	// asked of the storage, told by give_reads
	void checkpoint_read(uint32_t c, int q, int32_t i) override { reads.push_back({ c, q, i }); }
	void give_reads(NodeProtocol &n, uint64_t t)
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

// a client's K_REQUEST message for request `req_id`, in attempt `attempt`
inline Msg request_msg(const Request &q, uint64_t attempt, int src, uint32_t req_id = 1)
{
	Msg m = make_msg((uint16_t)K_REQUEST, req_id, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = pack_request(q);
	return m;
}

// a client's assignment of a node to `shard`, the node's record at version `version` seen
inline Msg assign_msg(int shard, uint64_t version, int src, const std::vector<Keep> &keep)
{
	Msg m = make_msg((uint16_t)K_ASSIGN, 0, 0, -1, 0);
	m.h.to = shard;
	m.h.attempt = version;
	m.h.src = src;
	m.data = pack_keep(keep);
	return m;
}

// why a record that a node sent was told, the HEARD bit aside
inline uint16_t why_of(const Msg &m)
{
	return (uint16_t)(m.h.flags & ~HEARD);
}

// node src's record, told for `why` (REC_*)
inline Msg record_msg(const Record &r, int src, uint16_t why = REC_PERIODIC)
{
	Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	m.h.flags = why;
	m.h.src = src;
	m.data = pack_record(r);
	return m;
}

// other nodes' records passed on by node src (REC_OF): for each, the node, its shard, whether it is
// ready and the record's version
struct PassedOn {
	int node;
	int32_t shard;
	bool ready;
	uint64_t version;
};

inline Msg passed_on_msg(const std::vector<PassedOn> &recs, int src)
{
	Writer w;
	w.put<int32_t>((int32_t)recs.size());
	for (const PassedOn &p : recs) {
		w.put<int32_t>(p.node);
		w.put<int32_t>(p.shard);
		w.put<uint32_t>(p.ready);
		w.put<uint64_t>(p.version);
	}
	Msg m = make_msg((uint16_t)K_RECORD, 0, 0, 0, 0);
	m.h.flags = REC_OF;
	m.h.src = src;
	m.data = std::move(w.d);
	return m;
}
