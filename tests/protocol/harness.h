// What the protocol's tests share: the layouts they use; the device's runtime a test plays (TestRuntime), a coordinator's
// network on it (Cap) and a node's surroundings (FakeIo); the endpoints a test puts on it (TestNode, TestCoordinator,
// TestRequester); a coordinator on given records (Scene); the messages they make up.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <print>
#include <set>
#include <source_location>
#include <string>

#include "protocol/coordinator/coordinator.h"
#include "protocol/device/coordinator_roles.h"
#include "protocol/node/node.h"
#include "protocol/node/pushing/pushing_nodes.h"
#include "protocol/requester/requester.h"
#include "protocol/succession.h"
#include "tests/check.h"

namespace protocol {

// Data made or read by hand, as a message carries it (plain little-endian numbers, as the wire): what a test writes that
// no encode does (a stage's input of its own), or reads that no decode gives
struct WireWriter {
	std::vector<char> d;
	template <class T> void put(const T &x)
	{
		const size_t at = d.size();
		d.resize(at + sizeof(T));
		memcpy(d.data() + at, &x, sizeof(T));
	}
};
struct WireReader {
	const char *p;
	size_t left;
	bool ok = true;
	WireReader(const std::vector<char> &d, size_t from = 0) : p(d.data() + from), left(d.size() - from) {}
	template <class T> T get()
	{
		T x{};
		if (left < sizeof(T)) {
			ok = false;
			left = 0;
			return x;
		}
		memcpy(&x, p, sizeof(T));
		p += sizeof(T);
		left -= sizeof(T);
		return x;
	}
};

// A layout whose storage is a ring of homes, each node its home shard and the c - 1 after it (in shard order, round): the
// protocol's tests' fixture, whatever the system places (block_layout). The protocol reads only what each node stores.
inline Layout ring_layout(int G, int P, int N, int c)
{
	Layout layout = block_layout(G, P, N, c);
	for (int n = 0; n < N; n++) {
		layout.stores[n].clear();
		for (int j = 0; j < std::min(c, layout.S); j++)
			layout.stores[n].insert((layout.home(n) + j) % layout.S);
	}
	return layout;
}

}	// namespace protocol

// The tests' settings. The tests are written for no checkpoints (checkpoint_every 0): the tests of checkpoints set
// checkpoint_every themselves. retention_chunks 1: the tests of a prompt's values are written for one chunk kept
inline protocol::Settings settings_for_tests()
{
	protocol::Settings set;
	set.checkpoint_every = 0;
	set.retention_chunks = 1;
	return set;
}

// the tests' link, unless a test says another: the network's default (device/network.h)
inline const protocol::Link default_link;


// A request's coordinator as a node starts it (protocol/io.h, CoordinatorStart): the request (cut in the settings' chunks), the
// tokens the node has, the first attempt
inline protocol::CoordinatorStart coordinator_start(const protocol::Settings &set, uint32_t request_id, std::vector<int32_t> prompt, int n_gen,
					  std::vector<int32_t> tokens = {}, int requester = -1)
{
	protocol::CoordinatorStart s;
	s.request_id = request_id;
	s.request.requester = requester;
	s.request.prompt = std::move(prompt);
	s.request.n_gen = n_gen;
	s.request.chunk_len = set.chunk_len;
	s.request.tokens = std::move(tokens);
	return s;
}

constexpr uint64_t S = 1000000000;	// a second: the poll period; failure_timeout_ms is four of them
constexpr uint64_t ns_per_ms = 1000000;

// ---- the device's runtime, as a test plays it

// What runtime/ and the simulator are to a device, for the endpoints a test puts on it (TestNode, TestCoordinator,
// TestRequester): the device's time, which only goes on; the wakes they ask for (NodeNetwork::wake_at), each given at its
// time before any event after it; what their link up lets go, each datagram when it was let go and when it left the
// link, at the link's rate behind those before it (the test's own reckoning of the device's link, not the endpoint's,
// so that what an endpoint says of its link is checked against it). Every event comes at a time
// (an endpoint's events go through at), and a test looks at what was sent once the link up has taken all it was given
// (settle, then sent): a look while some waits is the test's mistake, as what has not gone yet would pass for not sent.
// A test of the link's pace looks on the way, and says so (sent_so_far).
// a check of the runtime's rules, failed at the test's line that broke it (w), not the runtime's
inline void rule(bool ok, std::string_view c, const std::string &what, const std::source_location &w)
{
	tests::checks++;
	if (!ok) {
		tests::failed(w.file_name(), (int)w.line(), c, what);
		throw tests::Failed{};
	}
}
using Where = std::source_location;

struct TestRuntime : protocol::NodeNetwork {
	uint64_t now = 0;		// the device's time: of the last event or wake
	std::vector<uint64_t> wakes;	// the times its endpoints asked to be woken at, in the order asked

	void wake_at(uint64_t t) override
	{
		wakes.push_back(t);
		due.insert(t);
	}
	void datagram(int to, protocol::Msg &&m) override
	{
		if (link)
			link_free_ = std::max(link_free_, now) + link->up_ns(m.data.size());
		out_left.push_back(link_free_);
		out.emplace_back(to, std::move(m));
		out_at.push_back(now);
	}
	// an endpoint on the device, while it is: how the runtime wakes it (its own event, not a test's), its link up and the
	// device's link (every endpoint's the same: else the link is not reckoned)
	void attach(const void *e, std::function<void(uint64_t)> woken, const protocol::Uplink &up, const protocol::Link &k)
	{
		link = endpoints.empty() || link == &k ? &k : nullptr;
		endpoints.push_back(Endpoint{ e, std::move(woken), &up });
	}
	void detach(const void *e)
	{
		std::erase_if(endpoints, [&](const Endpoint &x) { return x.e == e; });
	}

	// time goes on to t, an event's: each wake asked up to then given first, at its time, to every endpoint (one woken
	// when it did not ask lets go only what may go). The time, for the event
	uint64_t at(uint64_t t, Where w = Where::current())
	{
		rule(t >= now, "t >= now", std::format("an event at {} ns while the device's time is {}: time only goes on", t, now), w);
		while (!due.empty() && *due.begin() <= t) {
			now = std::max(now, *due.begin());
			due.erase(due.begin());
			for (size_t i = 0; i < endpoints.size(); i++)
				endpoints[i].woken(now);
		}
		now = std::max(now, t);
		return now;
	}
	// the earliest wake asked, given: time goes on to it (false: none asked)
	bool next()
	{
		if (due.empty())
			return false;
		at(std::max(now, *due.begin()));
		return true;
	}
	// what waits for the link up goes: time goes on through the wakes asked, while some waits. The device's time then
	uint64_t settle(Where w = Where::current())
	{
		for (int i = 0; waiting(); i++)
			rule(i < 100000 && next(), "next()", "something waits for the link up, and no wake asked", w);
		return now;
	}
	bool waiting() const
	{
		return std::any_of(endpoints.begin(), endpoints.end(), [](const Endpoint &e) { return e.up->waiting() > 0; });
	}

	// what its endpoints sent, to whom, the link up having taken all (settle first)
	const std::vector<std::pair<int, protocol::Msg>> &sent(Where w = Where::current()) const
	{
		rule(!waiting(), "!waiting()", "a look at what was sent while some waits for the link up (it would pass for not sent): settle first", w);
		return out;
	}
	// ... forgotten: what they send next is what a test looks at (nothing waits: it would pass for what comes next)
	void forget_sent(Where w = Where::current())
	{
		rule(!waiting(), "!waiting()", "what was sent forgotten while some waits for the link up (it would pass for what comes next): settle first", w);
		forget_sent_so_far();
	}
	// The network, as a test plays it, and the endpoints it reaches: what its endpoints send goes to f (to whom, the
	// message) as it leaves, the link up let go on through the wakes asked, up to `until` (none: until all has gone); f
	// may give them events (another endpoint's answer, at the device's time), whose sends come to f too. What went to
	// f is forgotten; what has not left yet goes to f in a later deliver
	template <class F> void deliver(F &&f, uint64_t until = UINT64_MAX, Where w = Where::current())
	{
		for (size_t i = 0;;) {
			for (; i < out.size(); i++) {
				const std::pair<int, protocol::Msg> x = out[i];	// a copy: f's events add to out
				f(x.first, x.second);
			}
			if (!waiting() || (!due.empty() && *due.begin() > until))
				break;
			rule(next(), "next()", "something waits for the link up, and no wake asked", w);
		}
		forget_sent_so_far();
	}
	// on the way (a test of the link's pace): what has gone so far; when the i-th was let go (the time of the event or the
	// wake it went in) and when it had left the link; forgotten
	const std::vector<std::pair<int, protocol::Msg>> &sent_so_far() const { return out; }
	uint64_t sent_at(size_t i) const { return out_at.at(i); }
	uint64_t left_at(size_t i, Where w = Where::current()) const
	{
		rule(link != nullptr, "link", "the device's link is not reckoned: its endpoints' links differ", w);
		return out_left.at(i);
	}
	// when all it let go will have left the link
	uint64_t link_free(Where w = Where::current()) const
	{
		rule(link != nullptr, "link", "the device's link is not reckoned: its endpoints' links differ", w);
		return link_free_;
	}
	void forget_sent_so_far()
	{
		out.clear();
		out_at.clear();
		out_left.clear();
	}

private:
	struct Endpoint {
		const void *e;
		std::function<void(uint64_t)> woken;
		const protocol::Uplink *up;
	};
	std::vector<Endpoint> endpoints;
	std::multiset<uint64_t> due;	// the wakes asked and not given yet
	std::vector<std::pair<int, protocol::Msg>> out;
	std::vector<uint64_t> out_at, out_left;
	const protocol::Link *link = nullptr;	// the device's
	uint64_t link_free_ = 0;		// when all let go has left it
};

// ---- a coordinator's network

struct Cap : TestRuntime {
	std::vector<std::string> lines;
	protocol::PollMsg poll;		// the latest poll it sent (number 0: none yet)
	void datagram(int to, protocol::Msg &&m) override
	{
		protocol::PollMsg p;
		if (m.h.type == protocol::MsgKind::poll && protocol::decode(m, p) && p.number >= poll.number)
			poll = p;
		TestRuntime::datagram(to, std::move(m));
	}
	void log(const std::string &l) override { lines.push_back(l); }

	// of what it sent, kind k's (sent: the link up having taken all)
	std::vector<const std::pair<int, protocol::Msg> *> of(protocol::MsgKind k, Where w = Where::current()) const
	{
		std::vector<const std::pair<int, protocol::Msg> *> v;
		for (const auto &x : sent(w))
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

// ---- a node's surroundings

// a node's surroundings: its network, compute side and storage, and its device's coordinators (CoordinatorRoleHost: the
// coordinators it was asked to hold, and to hold no more)
struct FakeIo : TestRuntime, protocol::ComputeSide, protocol::NodeStorage, protocol::CoordinatorRoleHost {
	std::vector<std::string> lines;
	std::vector<protocol::CoordinatorStart> begun;
	std::vector<uint32_t> ended;
	void coordinator_begins(uint64_t, protocol::CoordinatorStart &&s) override { begun.push_back(std::move(s)); }
	void coordinator_ends(uint64_t, uint32_t r) override { ended.push_back(r); }
	int loads = 0, restores = 0;
	std::vector<int> loaded_shards;		// the shards it was asked to load, in order
	std::vector<std::vector<char>> blobs;	// the KV caches restored, in order
	// of what it sent (sent: the link up having taken all), value n's messages (its pieces, their parity), to whom
	std::vector<std::pair<int, const protocol::Msg *>> of_value(const protocol::ValueName &n, Where w = Where::current()) const
	{
		std::vector<std::pair<int, const protocol::Msg *>> v;
		for (const auto &[x, m] : sent(w))
			if (m.h.type == protocol::MsgKind::value && protocol::name_of(m.h) == n)
				v.emplace_back(x, &m);
		return v;
	}
	void log(const std::string &l) override { lines.push_back(l); }
	std::vector<std::pair<uint32_t, int32_t>> jobs;	// the steps given to compute: request, step
	std::vector<bool> again;			// ... and whether the next step is of as many tokens
	std::vector<bool> finals;			// ... and whether its head runs
	std::vector<std::vector<char>> job_rows;	// ... and the rows of the tables it came with
	void compute(protocol::StepJob &&j) override
	{
		jobs.emplace_back(j.request_id, j.step);
		again.push_back(j.again);
		finals.push_back(j.final);
		job_rows.push_back(std::move(j.rows));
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
		uint32_t request_id, kv_cache_version;
		int32_t step;
		uint32_t allreduce;
		std::vector<std::vector<char>> partials;
		std::vector<char> sum;
	};
	std::vector<Add> adds, to_give;
	void allreduce_in(uint32_t r, uint32_t v, int32_t st, uint32_t a, protocol::AllreduceInput &&in) override
	{
		switch (in.what) {
		case protocol::AllreduceInput::Kind::partials:
			add(r, v, st, a, std::move(in.parts));
			return;
		case protocol::AllreduceInput::Kind::slice:
			add_slice(r, v, st, a, in.slice, std::move(in.parts));
			return;
		case protocol::AllreduceInput::Kind::sum:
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
	template <class N> void give_sums(N &n, uint64_t t)
	{
		for (Add &a : to_give)
			n.sum_out(t, n.assignment().load_epoch(), a.request_id, a.kv_cache_version, a.step, a.allreduce, std::move(a.sum));
		to_give.clear();
	}
	std::vector<std::vector<char>> sums;	// what the compute side was given to go on
	// a slice of the partial sums given to add: that slice of the sum (of their size, their first bytes added), given
	// back when the test says (give_slices)
	struct AddSlice {
		uint32_t request_id, kv_cache_version;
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
	template <class N> void give_slices(N &n, uint64_t t)
	{
		const auto give = std::move(slices_to_give);
		slices_to_give.clear();
		for (const AddSlice &a : give)
			n.sum_out(t, n.assignment().load_epoch(), a.request_id, a.kv_cache_version, a.step, a.allreduce, std::vector<char>(a.sum));
	}
	void forget(uint32_t) override {}
	int snapshots = 0;
	void snapshot(uint32_t, uint32_t) override { snapshots++; }
	void restore(uint32_t, uint32_t, int32_t, std::vector<char> &&blob) override
	{
		restores++;
		blobs.push_back(std::move(blob));
	}
	void load(int q, uint32_t) override
	{
		loads++;
		loaded_shards.push_back(q);
	}
	// a shard's weights as a storage holds them (one range: a test of pulling says more, with pieces of a datagram's size)
	uint64_t shard_size = 64;
	uint64_t shard_bytes(int) const override { return shard_size; }
	// the all-reduces' partial sums, bytes a token, on every stage (none: every one goes whole)
	std::vector<protocol::AllreduceBytes> allreduce_sizes;
	const std::vector<protocol::AllreduceBytes> &allreduce_bytes(int) const override { return allreduce_sizes; }
	// ... of a stage's handoff, on every stage before the last with several shards a stage (none: it goes whole)
	protocol::AllreduceBytes handoff_size{ 0, 4 };
	protocol::AllreduceBytes handoff_bytes(int) const override { return handoff_size; }
	// the tokens before a step's its rows of a table stage's are of (the PLE table's n-grams)
	int history = 2;
	int rows_history(int g) const override { return g == 0 ? history : 0; }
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
	bool checkpoint_room(size_t incoming, size_t bytes) const override
	{
		return !flash_full && (incoming == 0 || incoming + bytes <= flash_room);
	}
	// asked of the storage, told by give_reads: each once while it is read, as a storage reads it (asked again: in a
	// step's turn, start); those asked to start from
	std::vector<std::tuple<uint32_t, int, int32_t>> reads;
	std::set<std::tuple<uint32_t, int, int32_t>> reads_to_start;
	void checkpoint_read(uint32_t c, int q, int32_t i, bool start) override
	{
		if (std::find(reads.begin(), reads.end(), std::tuple<uint32_t, int, int32_t>{ c, q, i }) == reads.end())
			reads.push_back({ c, q, i });
		if (start)
			reads_to_start.insert({ c, q, i });
	}
	template <class N> void give_reads(N &n, uint64_t t)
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
	void incarnation_put(uint32_t v) override { incarnation = v; }
	// a shard's ranges asked to be read (shard, range, bytes) and written (shard, range); the shards said stored. The test
	// answers them (TestNode::shard_read_done, shard_written)
	std::vector<std::tuple<int, int, size_t>> range_reads;
	std::vector<std::pair<int, int>> range_writes;
	std::set<int> shards_stored;
	void shard_read(int q, int r, uint64_t, size_t bytes) override { range_reads.emplace_back(q, r, bytes); }
	void shard_write(int q, int r, uint64_t, std::vector<char> &&) override { range_writes.emplace_back(q, r); }
	void shard_stored(int q) override { shards_stored.insert(q); }
	// a step's rows of the tables asked to be read for a node (request, stage, step, T, tokens). The test answers them
	// (TestNode::rows_read_done)
	std::vector<std::tuple<uint32_t, int, int32_t, int, std::vector<int32_t>>> rows_reads;
	void rows_read(uint32_t c, int g, int32_t i, int T, std::vector<int32_t> &&tokens) override { rows_reads.emplace_back(c, g, i, T, std::move(tokens)); }
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
	}
};


// ---- the endpoints a test puts on a device

// A node, a coordinator, or a requester, with its device's link up of its own (protocol/link.h): a protocol::Device's
// parts, alone, as a test makes them, on the runtime a test plays. Their events go as the runtime gives them: at their
// time, after every wake asked before it (TestRuntime::at); woken is the runtime's, not a test's
struct UplinkOf {
	protocol::Uplink uplink;
	explicit UplinkOf(const protocol::Link &k) : uplink(k) {}
};
struct TestNode : UplinkOf, protocol::Node {
	TestNode(const protocol::Layout &l, const protocol::Link &k, const protocol::Settings &s, int id, FakeIo &io)
		: UplinkOf(k), Node(l, k, s, id, io, uplink, io, io, io), rt(io)
	{
		rt.attach(this, [this](uint64_t t) { Node::woken(t); }, uplink, k);
	}
	~TestNode() { rt.detach(this); }
	TestNode(const TestNode &) = delete;
	TestNode &operator=(const TestNode &) = delete;

	void start(uint64_t t, uint32_t incarnation, const std::set<int> &stored, const std::vector<protocol::StoredCheckpoint> &checkpointed = {}, Where w = Where::current())
	{
		Node::start(rt.at(t, w), incarnation, stored, checkpointed);
	}
	void message(uint64_t t, protocol::Msg &&m, Where w = Where::current()) { Node::message(rt.at(t, w), std::move(m)); }
	void tick(uint64_t t, Where w = Where::current()) { Node::tick(rt.at(t, w)); }
	void woken(uint64_t t) = delete;
	void partial_out(uint64_t t, uint32_t e, uint32_t r, uint32_t v, int32_t step, uint32_t a, std::vector<char> &&partial, size_t own = 0, Where w = Where::current())
	{
		Node::partial_out(rt.at(t, w), e, r, v, step, a, std::move(partial), own);
	}
	void sum_out(uint64_t t, uint32_t e, uint32_t r, uint32_t v, int32_t step, uint32_t a, std::vector<char> &&sum, Where w = Where::current())
	{
		Node::sum_out(rt.at(t, w), e, r, v, step, a, std::move(sum));
	}
	void done(uint64_t t, uint32_t e, uint32_t r, uint32_t v, int32_t step, protocol::StepResult &&result, Where w = Where::current())
	{
		Node::done(rt.at(t, w), e, r, v, step, std::move(result));
	}
	void hidden_out(uint64_t t, uint32_t e, uint32_t r, uint32_t v, int32_t step, std::vector<char> &&hidden, Where w = Where::current())
	{
		Node::hidden_out(rt.at(t, w), e, r, v, step, std::move(hidden));
	}
	void head_made(uint64_t t, uint32_t e, uint32_t r, int32_t step, std::vector<char> &&argmax, Where w = Where::current())
	{
		Node::head_made(rt.at(t, w), e, r, step, std::move(argmax));
	}
	void kv_cache_lost(uint64_t t, uint32_t e, uint32_t r, uint32_t v, Where w = Where::current()) { Node::kv_cache_lost(rt.at(t, w), e, r, v); }
	void snapshot_ready(uint64_t t, uint32_t e, uint32_t r, uint32_t v, int32_t n_past, std::vector<char> &&blob, Where w = Where::current())
	{
		Node::snapshot_ready(rt.at(t, w), e, r, v, n_past, std::move(blob));
	}
	void checkpoint_read_done(uint64_t t, uint32_t r, int32_t q, int32_t step, bool ok, std::vector<char> &&data, Where w = Where::current())
	{
		Node::checkpoint_read_done(rt.at(t, w), r, q, step, ok, std::move(data));
	}
	void checkpoint_written(uint64_t t, uint32_t r, int32_t q, int32_t step, Where w = Where::current()) { Node::checkpoint_written(rt.at(t, w), r, q, step); }
	void loaded(uint64_t t, uint32_t e, bool ok, Where w = Where::current()) { Node::loaded(rt.at(t, w), e, ok); }
	void shard_read_done(uint64_t t, int q, int r, bool ok, std::vector<char> &&data, Where w = Where::current())
	{
		Node::shard_read_done(rt.at(t, w), q, r, ok, std::move(data));
	}
	void shard_written(uint64_t t, int q, int r, Where w = Where::current()) { Node::shard_written(rt.at(t, w), q, r); }
	void rows_read_done(uint64_t t, uint32_t c, int g, int32_t i, bool ok, std::vector<char> &&data, Where w = Where::current())
	{
		Node::rows_read_done(rt.at(t, w), c, g, i, ok, std::move(data));
	}
	void coordinator_ended(uint64_t t, uint32_t r, Where w = Where::current()) { Node::coordinator_ended(rt.at(t, w), r); }

	TestRuntime &rt;
};
struct TestCoordinator : UplinkOf, protocol::Coordinator {
	TestCoordinator(const protocol::Layout &l, const protocol::Settings &s, TestRuntime &io, int id, protocol::CoordinatorStart &&start,
			const protocol::Link &k = default_link)
		: UplinkOf(k), Coordinator(l, s, io, uplink, id, std::move(start)), rt(io)
	{
		rt.attach(this, [this](uint64_t t) { Coordinator::woken(t); }, uplink, k);
	}
	~TestCoordinator() { rt.detach(this); }
	TestCoordinator(const TestCoordinator &) = delete;
	TestCoordinator &operator=(const TestCoordinator &) = delete;

	void start(uint64_t t, Where w = Where::current()) { Coordinator::start(rt.at(t, w)); }
	void message(uint64_t t, protocol::Msg &&m, Where w = Where::current()) { Coordinator::message(rt.at(t, w), std::move(m)); }
	void tick(uint64_t t, Where w = Where::current()) { Coordinator::tick(rt.at(t, w)); }
	void woken(uint64_t t) = delete;

	TestRuntime &rt;
};
struct TestRequester : UplinkOf, protocol::Requester {
	TestRequester(const protocol::Layout &l, const protocol::Settings &s, TestRuntime &io, int id, uint32_t request_id, std::vector<int32_t> prompt,
		      int n_gen, const protocol::Link &k = default_link)
		: UplinkOf(k), Requester(l, s, io, uplink, id, request_id, std::move(prompt), n_gen), rt(io)
	{
		rt.attach(this, [this](uint64_t t) { Requester::woken(t); }, uplink, k);
	}
	~TestRequester() { rt.detach(this); }
	TestRequester(const TestRequester &) = delete;
	TestRequester &operator=(const TestRequester &) = delete;

	void start(uint64_t t, Where w = Where::current()) { Requester::start(rt.at(t, w)); }
	void message(uint64_t t, protocol::Msg &&m, Where w = Where::current()) { Requester::message(rt.at(t, w), std::move(m)); }
	void tick(uint64_t t, Where w = Where::current()) { Requester::tick(rt.at(t, w)); }
	void woken(uint64_t t) = delete;

	TestRuntime &rt;
};

// what node n concludes of the records of request d, as n is in it (pushing_nodes.h, NodeContext): the tensor-parallel
// groups; whether n, or node x, pushes its shard's values by them (TensorParallelGroups::busy); whether node x is
// catching up
inline protocol::TensorParallelGroups groups_of(const protocol::Node &n, const protocol::RequestDelivery &d)
{
	return protocol::TensorParallelGroups(d, n.assignment().context(), n.link);
}
inline bool pushes_by_record(const protocol::Node &n, const protocol::RequestDelivery &d, int x)
{
	return groups_of(n, d).busy(x);
}
inline bool pushes_by_record(const protocol::Node &n, const protocol::RequestDelivery &d)
{
	return pushes_by_record(n, d, n.id);
}
// The compute side's end of node n's step of request_id, as the compute side ends one (protocol/io.h): before the last
// stage, what its stage hands on (as soon as it is made: Node::hidden_out), and with several shards a stage its partial
// sum of the handoff (handoff_token bytes a token: FakeIo::handoff_size's), then the step done
inline void step_done(TestNode &n, uint64_t t, uint32_t request_id, uint32_t kv_cache_version, int32_t step, std::vector<char> hidden = { 1 },
		      protocol::StepResult d = {}, size_t handoff_token = 4)
{
	const int32_t q = n.assignment().shard();
	if (!n.layout.last_stage(q)) {
		n.hidden_out(t, n.assignment().load_epoch(), request_id, kv_cache_version, step, std::move(hidden));
		const auto c = n.requests().find(request_id);
		if (n.layout.P > 1 && c != n.requests().end())
			n.partial_out(t, n.assignment().load_epoch(), request_id, kv_cache_version, step, protocol::handoff_allreduce,
				      std::vector<char>(handoff_token * (size_t)c->second.request.computing().T(), 1), 0);
	}
	n.done(t, n.assignment().load_epoch(), request_id, kv_cache_version, step, std::move(d));
}

// what node n heard from each endpoint (Contacts), as its parts read it
inline const protocol::Contacts &contacts_of(const protocol::Node &n)
{
	return n.assignment().context().contacts;
}
inline bool catching_up(const protocol::Node &n, const protocol::RequestDelivery &d, int x)
{
	return protocol::catching_up(d, x, n.assignment().context());
}
// ... and of its own KV cache of c: whether it can progress; where n takes it from, with none, of the checkpoints its storage
// holds; whether n pulls a checkpoint to take (start_source, fetching)
inline bool can_progress(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return protocol::can_progress_from(c, n.assignment().ready());
}
inline protocol::KvCacheSource::Source start_source(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return start_source(c, n.checkpoints().of(c.id()), n.assignment().context());
}
inline bool fetching(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return fetching(c, n.checkpoints().of(c.id()), n.assignment().context());
}


// 2 stages of 2 shards, 8 nodes: nodes n and n + 4 are on shard n; node n stores shards n mod 4 and the
// next. One coordinator (endpoint 8, on node 0's device), request 1: a prompt of one step, 4 tokens to generate. (G stages
// of 2 shards: 4 G nodes, node n and n + 2 G on shard n, the coordinator endpoint 4 G.)
inline protocol::Settings scene_settings()
{
	protocol::Settings set = settings_for_tests();
	set.chunk_len = 64;	// the prompt of 20 tokens is one step
	return set;
}

struct Scene {
	protocol::Layout layout;
	protocol::Settings set;
	Cap net;
	TestCoordinator c;
	const uint64_t &now = net.now;	// the device's time: of the coordinator's last event or wake

	// G stages of two shards, two nodes each; request 1 of a prompt of one step and n_gen tokens (step k gives token k)
	explicit Scene(int G = 2, int n_gen = 4)
		: layout(protocol::ring_layout(G, 2, 4 * G, 2)), set(scene_settings()),
		  c(layout, set, net, 4 * G, coordinator_start(set, 1, std::vector<int32_t>(20, 5), n_gen))
	{
		c.start(1 * S);
		c.tick(1 * S);	// the first poll
		net.settle();
	}
	// node n's record: on its home shard, ready, request 1 in `attempt`, done up to `done`, holding its next
	// step's input or not
	protocol::NodeRecord rec(int n, bool can_progress = true, uint64_t attempt = protocol::make_attempt(1, -1), int32_t done = -1,
		   bool has_input = false) const
	{
		protocol::NodeRecord r;
		r.shard = layout.home(n);
		r.ready = true;
		r.version = 1u << 20;
		r.stores.assign(layout.stores[n].begin(), layout.stores[n].end());
		r.requests = { protocol::RequestStatus{ 1, attempt, done, can_progress, has_input } };
		return r;
	}
	std::map<int, protocol::NodeRecord> all(uint64_t attempt = protocol::make_attempt(1, -1)) const
	{
		std::map<int, protocol::NodeRecord> m;
		for (int n = 0; n < layout.N; n++)
			m[n] = rec(n, true, attempt);
		return m;
	}
	// node n's answer to the latest poll, or to the one `polls_late` before it (an answer that came late)
	void tell(uint64_t t, int n, const protocol::NodeRecord &r, uint16_t why = protocol::rec_poll, int to = -1, uint32_t polls_late = 0)
	{
		protocol::Msg m = protocol::make_msg(protocol::MsgKind::record, 1, 0, 0, 0);
		protocol::RecordMsg x;
		x.why = why;
		x.echo = net.poll.number - polls_late;
		x.refused = to;
		x.record = r;
		protocol::encode(m, x);
		m.h.src = n;
		c.message(t, std::move(m));
	}
	// the tokens from the first the coordinator lacks to k - 1, from node `from`, at t
	void tokens(uint64_t t, int k, int from = 3)
	{
		for (int i = (int)c.tokens().out().size(); i < k; i++)
			token(t, from, i, 7);
	}
	void token(uint64_t t, int from, int k, int32_t tok)
	{
		protocol::Msg m = protocol::make_msg(protocol::MsgKind::value, 1, 0, 0, 0);
		protocol::encode(m.h, protocol::token_header(c.M - 1 + k));
		m.h.src = from;
		m.data.resize(4);
		memcpy(m.data.data(), &tok, 4);
		c.message(t, std::move(m));
	}
	// the nodes of `who` that the poll out went to answer it (the others are not asked: Coordinator::poll), then the
	// period at t runs, and what it sends goes (a period's polls and questions take a few milliseconds of the link up;
	// the next event comes half a second on)
	void period(uint64_t t, const std::map<int, protocol::NodeRecord> &who)
	{
		net.settle();
		std::set<int> polled;
		for (const auto *p : net.of(protocol::MsgKind::poll))
			polled.insert(p->first);
		for (const auto &[n, r] : who)
			if (polled.count(n))
				tell(t - S / 2, n, r);
		net.settle();
		net.forget_sent();
		c.tick(t);
		net.settle();
	}
};

// a MsgKind::request message for request `request_id` (its requester's, or a node's), in attempt `attempt`
inline protocol::Msg request_msg(const protocol::Request &q, uint64_t attempt, int src, uint32_t request_id = 1)
{
	protocol::Msg m = protocol::make_msg(protocol::MsgKind::request, request_id, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = protocol::pack_request(q);
	return m;
}

// a coordinator's assignment of a node to `shard`, the node's record at version `version` seen
inline protocol::Msg assign_msg(int shard, uint64_t version, int src, const std::vector<protocol::NodeProgress> &keep)
{
	protocol::Msg m = protocol::make_msg(protocol::MsgKind::assign, 0, 0, 0, 0);
	protocol::encode(m, protocol::AssignMsg{ shard, version, keep });
	m.h.src = src;
	return m;
}

// a coordinator's poll of request r in `attempt`, from src: its completed checkpoint, the last stage's step it knows (-1:
// not said), the locations of the shard's start; the lowest progress the attempt's start, no place, no tokens
inline protocol::Msg poll_msg(uint32_t r, uint64_t attempt, int32_t completed = -1, int32_t last = -1, std::vector<int> locations = {},
			      int src = 8)
{
	protocol::Msg m = protocol::make_msg(protocol::MsgKind::poll, r, 0, 0, 0);
	m.h.attempt = attempt;
	m.h.src = src;
	protocol::encode(m, protocol::PollMsg{ r, completed, protocol::attempt_start(attempt), last, false, false, false, protocol::PollData{ -1, 0, {}, {}, std::move(locations) } });
	return m;
}

// why a record that a node sent was told, the heard_flag bit aside
inline uint16_t why_of(const protocol::Msg &m)
{
	return protocol::why_of(m.h);
}

// node src's record, told for `why` (REC_*); one to a coordinator names its request (request_id)
inline protocol::Msg record_msg(const protocol::NodeRecord &r, int src, uint16_t why = protocol::rec_told, uint32_t request_id = 0)
{
	protocol::Msg m = protocol::make_msg(protocol::MsgKind::record, request_id, 0, 0, 0);
	protocol::RecordMsg x;
	x.why = why;
	x.record = r;
	protocol::encode(m, x);
	m.h.src = src;
	return m;
}

// the status of the one request in each record a node told node x for `why` (REC_*), in order
inline std::vector<protocol::RequestStatus> told_status(const FakeIo &io, int x, uint16_t why = protocol::rec_told, Where w = Where::current())
{
	std::vector<protocol::RequestStatus> out;
	for (const auto &[y, m] : io.sent(w)) {
		protocol::RecordMsg r;
		if (y == x && m.h.type == protocol::MsgKind::record && why_of(m) == why && protocol::decode(m, r) && r.record.requests.size() == 1)
			out.push_back(r.record.requests[0]);
	}
	return out;
}

// node src's KV cache of request 1 on shard q after step `step`, as KV cache transfer sends it
inline protocol::Msg kv_cache_from(int src, int q, uint64_t attempt, int32_t step, const protocol::Snapshot &st)
{
	protocol::Msg m = protocol::make_msg(protocol::MsgKind::kv_cache, 1, (uint32_t)step, 0, 0);
	protocol::encode(m.h, protocol::BulkHeader{ protocol::ValueName{ protocol::v_kv_cache, 0, q, step, 0 } });
	m.h.attempt = attempt;
	m.h.src = src;
	m.data = protocol::pack_snapshot(st);
	return m;
}

// other nodes' records passed on by node src (rec_of): for each, the node, its shard, whether it is
// ready and the record's version
inline protocol::Msg passed_on_msg(const std::vector<protocol::RecordOf> &recs, int src)
{
	protocol::Msg m = protocol::make_msg(protocol::MsgKind::record, 0, 0, 0, 0);
	protocol::encode(m, protocol::RecordsOfMsg{ -1, false, recs });
	m.h.src = src;
	return m;
}

// The tests build and read the messages' data through the messages' types (msg.h); these are the shapes they use most.

// names the value a message carries (MsgKind::value, MsgKind::checkpoint, MsgKind::kv_cache), its header's other fields as they are
inline void name_value(protocol::MsgHeader &h, const protocol::ValueName &n)
{
	if (h.type == protocol::MsgKind::value) {
		protocol::ValueHeader v = protocol::value_header(h);
		v.name = n;
		protocol::encode(h, v);
	} else {
		protocol::BulkHeader b = protocol::bulk_header(h);
		b.name = n;
		protocol::encode(h, b);
	}
}

// a record's data (MsgKind::record), with the names that go with it; the record and the names a MsgKind::record carries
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

// a pull's data (MsgKind::pull): what it wants, or questions alone (as a coordinator or a requester asks); what a pull wants, and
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

// a coordinator's poll (MsgKind::poll): what its header says, and its data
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

// the nodes that stay, by request, in an assignment (MsgKind::assign)
inline bool read_keep(const protocol::Msg &m, std::vector<protocol::NodeProgress> &keep)
{
	protocol::AssignMsg a;
	const bool ok = protocol::decode(m, a);
	keep = a.farthest;
	return ok;
}

// ---- the fixtures of several files' tests, written as the tests are: in the namespaces every test file uses

using namespace protocol;

// node x of a layout, loaded at 1 s, request 1 from its requester; its shard's other node (home(x): nodes 0 - 3 are on
// shards 0 - 3) heard when the test says, its record saying the request's empty KV cache able to progress: as far on as node x,
// and before it (lower-numbered), it stays by the guard's rule, and node x can be spared
struct RoleScene {
	Layout layout = ring_layout(2, 2, 10, 2);		// S = 4: nodes 4 - 9 can be spared by the layout
	Settings set = settings_for_tests();
	FakeIo io;
	std::unique_ptr<TestNode> n;
	Request r;
	const int requester = 2 * layout.N;
	NodeRecord mate;
	int x;

	explicit RoleScene(int node) : x(node)
	{
		n = std::make_unique<TestNode>(layout, default_link, set, x, io);
		n->start(1 * S, 1, layout.stores[x]);
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		mate.shard = layout.home(x);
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
		n->message(t, record_msg(mate, layout.home(x)));
	}
	void request(uint64_t t) { n->message(t, request_msg(r, make_attempt(1, -1), requester)); }
	// node `on`'s coordinator's first poll of node x (its coordinator endpoint's)
	Msg poll_of_coordinator_on(int on, uint64_t t)
	{
		Cap cap;
		TestCoordinator c(layout, set, cap, layout.coordinator_of(on), coordinator_start(set, 1, r.prompt, r.n_gen, {}, requester));
		c.start(t);
		c.tick(t);
		cap.settle();
		for (auto &[to, m] : cap.sent())
			if (to == x && m.h.type == MsgKind::poll)
				return m;
		return Msg{};
	}
};

inline const Msg *assign(const Cap &net, int *to = nullptr)
{
	const auto v = net.of(MsgKind::assign);
	if (v.size() != 1)
		return nullptr;
	if (to)
		*to = v[0]->first;
	return &v[0]->second;
}

// the K_PULLs a node sent, to whom
inline std::vector<std::pair<int, std::vector<PullItem>>> pulls_of(const FakeIo &io, Where w = Where::current())
{
	std::vector<std::pair<int, std::vector<PullItem>>> v;
	for (const auto &[x, m] : io.sent(w))
		if (m.h.type == MsgKind::pull) {
			std::vector<PullItem> w;
			CHECK(read_pull(m, w));
			v.push_back({ x, w });
		}
	return v;
}

// the nodes value n of request d is promised to, and whether each asked for it (none: not promised)
inline std::map<int, bool> promised_to(const RequestDelivery &d, const ValueName &n)
{
	for (const auto &[p, by] : d.promised.all())
		if (p == n)
			return by;
	return {};
}
// a pull the node sent asks for value n (or pieces of it)
inline bool pulled_value(const FakeIo &io, const ValueName &n, Where where = Where::current())
{
	for (const auto &[x, w] : pulls_of(io, where))
		for (const PullItem &i : w)
			if (i.name == n)
				return true;
	return false;
}

// the names of the rec_no records a node sent to x
inline std::vector<ValueName> said_to(const FakeIo &io, int x, Where w = Where::current())
{
	std::vector<ValueName> all;
	for (const auto &[y, m] : io.sent(w))
		if (y == x && m.h.type == MsgKind::record && why_of(m) == rec_no) {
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
	Msg v = make_msg(MsgKind::value, 1, 0, 0, 1);
	name_value(v.h, n);
	v.h.attempt = make_attempt(1, -1);
	v.h.src = src;
	v.data = std::move(data);
	return v;
}

// shard q's partial sum of its stage's handoff of step i of T tokens at pos (handoff_token bytes a token: FakeIo::
// handoff_size's, each `fill`), of request 1 in attempt 1, as node src sends it to the next stage
inline Msg handoff_from(int q, int32_t i, int32_t pos, int T, int src, size_t handoff_token = 4, char fill = 1)
{
	Msg v = value_from(ValueName{ v_partial, handoff_allreduce, q, i }, std::vector<char>(handoff_token * (size_t)T, fill), src);
	ValueHeader h = value_header(v.h);
	h.step.pos = pos;
	h.step.T = T;
	encode(v.h, h);
	return v;
}

// a value's datagrams as a node sends them (PieceRun): m alone when its data fits one of max bytes, else its pieces
inline std::vector<Msg> datagrams(const Msg &m, size_t max)
{
	return PieceRun::of(m.h, bytes_of(std::vector<char>(m.data)), max).msgs();
}
// the parity piece of m in pieces of max bytes (more than one), as a node sends it after them
inline Msg parity_piece(const Msg &m, size_t max)
{
	PieceRun r = PieceRun::of(m.h, bytes_of(std::vector<char>(m.data)), max);
	r.last = 0;
	r.with_parity = true;
	r.parity = bytes_of(parity_bytes(m.data, max));
	std::vector<Msg> v = r.msgs();
	CHECK(v.size() == 1);
	return v[0];
}
// the node asked to be woken at t (NodeNetwork::wake_at)
inline bool wake_asked(const FakeIo &io, uint64_t t)
{
	return std::find(io.wakes.begin(), io.wakes.end(), t) != io.wakes.end();
}

// a pull by node src of request 1, its node having waited `waited` ms (-1: not said); src hears the node (heard_flag)
inline Msg pull_from(const std::vector<PullItem> &w, int src, int waited)
{
	Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
	m.h.attempt = make_attempt(1, -1);
	m.h.src = src;
	set_heard(m.h, true);
	m.h.aux = waited + 1;
	m.data = pull_data(w);
	return m;
}

inline PullItem want(const ValueName &n, PullMode how)
{
	PullItem w;
	w.name = n;
	w.how = how;
	return w;
}

// 2 stages of P shards (2 unless said), 4P nodes (node x on shard x mod 2P), the node under test node 4 (shard 0,
// stage 0, when P is 2), values in pieces of 2 bytes; request 1 begun with the generated tokens `tokens` (node 4
// computes its step 0), then nodes 0, 1 and 5 told ready, with request 1 able to progress at step -1
struct TestBed {
	Layout layout;
	Link link;
	Settings set;
	FakeIo io;
	std::unique_ptr<TestNode> n;
	uint64_t t = 2 * S;
	uint32_t counter = 0;
	struct Place {
		int32_t shard;
		uint64_t version;
	};
	std::map<int, Place> placed;	// where each node told of is, and its record's version
	explicit TestBed(int self = 4, int P = 2, std::vector<int32_t> tokens = { 70 })
	{
		layout = ring_layout(2, P, 4 * P, 2);
		set = settings_for_tests();
		link.piece_bytes = 2;	// a value's pieces: messages at the network's size
		n = std::make_unique<TestNode>(layout, link, set, self, io);
		n->start(1 * S, 1, layout.stores[self]);
		n->loaded(1 * S + 1, n->assignment().load_epoch(), true);
		Request q;
		q.n_gen = 8;
		q.prompt.assign(1, 5);
		q.tokens = std::move(tokens);
		n->message(++t, request_msg(q, make_attempt(1, -1), 8));
		for (int x : { 0, 1, 5 })
			if (x != self)
				told(x, x % layout.S, true);
	}
	// node x's record of request 1: on `shard`, its step done `done`, catching up (RequestStatus::catching)
	void told(int x, int shard, bool can_progress, int32_t done = -1, bool catching = false)
	{
		NodeRecord r;
		Place &w = placed.try_emplace(x, Place{ shard, 1u << 20 }).first->second;
		if (w.shard != shard)	// a node moved: a later version of its record
			w = Place{ shard, w.version + 1 };
		r.shard = shard;
		r.ready = true;
		r.version = w.version;
		r.counter = ++counter;
		RequestStatus said{ 1, make_attempt(1, -1), done, can_progress };
		said.catching = catching;
		r.requests.push_back(said);
		n->message(next(), record_msg(r, x));
	}
	// this node computes request 1's steps up to k, each done `each` after the one before, begun as that one was done
	// (the tokens it was given are its input)
	void step_to(int32_t k, uint64_t each = 1)
	{
		const NodeRequest &c = this->c();
		while (c.kv_cache().done() < k) {
			CHECK(c.computing().on() && c.computing().step() == c.kv_cache().done() + 1);
			step_done(*n, t += each, 1, c.kv_cache().version(), c.computing().step());
		}
	}
	// node x's answer to a question: of each of the names, that it has it (name_have) or that it is in flight
	// (name_in_flight, for aux - 1 ms more at most), or (no bits) that it has not
	void said(int x, const std::vector<ValueName> &names, uint8_t bits, int aux) { n->message(next(), said_msg(x, names, bits, aux)); }
	Msg said_msg(int x, const std::vector<ValueName> &names, uint8_t bits, int aux)
	{
		NodeRecord r;
		const auto w = placed.find(x);
		r.shard = w != placed.end() ? w->second.shard : x % layout.S;
		r.ready = true;
		r.version = w != placed.end() ? w->second.version : 1u << 20;
		r.counter = ++counter;
		r.requests.push_back(RequestStatus{ 1, make_attempt(1, -1), -1, true });
		std::vector<ValueName> ns = names;
		for (ValueName &nm : ns)
			nm.kind |= bits;
		Msg m = make_msg(MsgKind::record, 1, 0, 0, 0);
		m.h.flags = rec_no;
		m.h.src = x;
		m.h.attempt = make_attempt(1, -1);
		m.h.aux = aux;
		m.data = record_data(r, ns);
		return m;
	}
	const RequestDelivery &d() { return n->requests().at(1); }
	const NodeRequest &c() { return d().request; }
	// what the node sent has gone (TestRuntime::settle), the test's time on to the device's; fresh: and forgotten,
	// before the event a test looks at
	void settle(Where w = Where::current()) { t = std::max(t, io.settle(w)); }
	// the time of the next event: just after the test's and the device's (which goes on past it as the link takes what was
	// sent: TestRuntime::settle, deliver)
	uint64_t next() { return t = std::max(t, io.now) + 1; }
	void fresh(Where w = Where::current())
	{
		settle(w);
		io.forget_sent(w);
	}

};
