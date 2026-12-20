// What the protocol's tests share: the layouts they use, a coordinator's network and a coordinator on
// given records (Cap, Scene), a node's surroundings (FakeIo), the messages they make up.
#pragma once
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <print>
#include <string>

#include "protocol/coordinator/coordinator.h"
#include "protocol/device/coordinator_roles.h"
#include "protocol/node/node.h"
#include "protocol/node/pushing/pushing_nodes.h"
#include "protocol/requester/requester.h"
#include "protocol/succession.h"
#include "tests/check.h"

namespace protocol {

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

// the tests' link, unless a test says another: the default (100 Mbit, datagrams of 1168 bytes of data)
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

// what node n concludes of the records of request d, as n is in it (pushing_nodes.h, NodeContext): the tensor-parallel
// groups; whether n, or node x, pushes its shard's values by them (TensorParallelGroups::busy); whether node x is
// catching up
inline protocol::TensorParallelGroups groups_of(const protocol::Node &n, const protocol::RequestDelivery &d)
{
	return protocol::TensorParallelGroups(d, n.pushing().records_for_pushing(d.request.id()), n.assignment().context(), n.link);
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
inline void step_done(protocol::Node &n, uint64_t t, uint32_t request_id, uint32_t kv_cache_version, int32_t step, std::vector<char> hidden = { 1 },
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
	return protocol::catching_up(d, n.pushing().records_for_pushing(d.request.id()), x, n.assignment().context());
}
// how late node n is now, as it measures it when it tells its neighbours (pushing_nodes.h, lateness)
inline int32_t lateness(const protocol::Node &n, const protocol::NodeRequest &c)
{
	return protocol::lateness(c, n.assignment().context());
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
constexpr uint64_t ns_per_ms = 1000000;

// ---- a coordinator on given records

struct Cap : protocol::NodeNetwork {
	std::vector<std::pair<int, protocol::Msg>> out;
	std::vector<std::string> lines;
	protocol::PollMsg poll;		// the latest poll it sent (number 0: none yet)
	void send(int to, protocol::Msg &&m) override { sent(to, std::move(m)); }
	void datagram(int to, protocol::Msg &&m) override { sent(to, std::move(m)); }
	void sent(int to, protocol::Msg &&m)
	{
		protocol::PollMsg p;
		if (m.h.type == protocol::MsgKind::poll && protocol::decode(m, p) && p.number >= poll.number)
			poll = p;
		out.push_back({ to, std::move(m) });
	}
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
	protocol::Coordinator c;
	uint64_t now = 1 * S;	// when it last gave the coordinator an event

	// G stages of two shards, two nodes each; request 1 of a prompt of one step and n_gen tokens (step k gives token k)
	explicit Scene(int G = 2, int n_gen = 4)
		: layout(protocol::ring_layout(G, 2, 4 * G, 2)), set(scene_settings()),
		  c(layout, set, net, 4 * G, coordinator_start(set, 1, std::vector<int32_t>(20, 5), n_gen))
	{
		c.start(1 * S);
		c.tick(1 * S);	// the first poll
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
		c.message(now = t, std::move(m));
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
		c.message(now = t, std::move(m));
	}
	// the nodes of `who` answer the poll that is out, then the period at t runs
	void period(uint64_t t, const std::map<int, protocol::NodeRecord> &who)
	{
		for (const auto &[n, r] : who)
			tell(t - S / 2, n, r);
		net.out.clear();
		c.tick(now = t);
	}
};

// ---- a node on given messages

// a node's surroundings: its network, compute side and storage, and its device's coordinators (CoordinatorRoleHost: the
// coordinators it was asked to hold, and to hold no more)
struct FakeIo : protocol::NodeNetwork, protocol::ComputeSide, protocol::NodeStorage, protocol::CoordinatorRoleHost {
	std::vector<std::string> lines;
	std::vector<protocol::CoordinatorStart> begun;
	std::vector<uint32_t> ended;
	void coordinator_begins(uint64_t, protocol::CoordinatorStart &&s) override { begun.push_back(std::move(s)); }
	void coordinator_ends(uint64_t, uint32_t r) override { ended.push_back(r); }
	int loads = 0, restores = 0;
	std::vector<std::vector<char>> blobs;	// the KV caches restored, in order
	std::vector<std::pair<int, protocol::Msg>> out;	// what the node sent, to whom
	int reliably = 0;			// ... of it, over a connection
	void send(int to, protocol::Msg &&m) override
	{
		reliably++;
		out.emplace_back(to, std::move(m));
	}
	void datagram(int to, protocol::Msg &&m) override { out.emplace_back(to, std::move(m)); }
	// of what it sent, value n's messages (its pieces, their parity), to whom
	std::vector<std::pair<int, const protocol::Msg *>> of_value(const protocol::ValueName &n) const
	{
		std::vector<std::pair<int, const protocol::Msg *>> v;
		for (const auto &[x, m] : out)
			if (m.h.type == protocol::MsgKind::value && protocol::name_of(m.h) == n)
				v.emplace_back(x, &m);
		return v;
	}
	std::vector<uint64_t> wakes;		// when the node asked to be woken (woken)
	void wake_at(uint64_t t) override { wakes.push_back(t); }
	void log(const std::string &l) override { lines.push_back(l); }
	std::vector<std::pair<uint32_t, int32_t>> jobs;	// the steps given to compute: request, step
	std::vector<bool> again;			// ... and whether the next step is of as many tokens
	std::vector<bool> finals;			// ... and whether its head runs
	void compute(protocol::StepJob &&j) override
	{
		jobs.emplace_back(j.request_id, j.step);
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
	void give_sums(protocol::Node &n, uint64_t t)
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
	void give_slices(protocol::Node &n, uint64_t t)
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
	void load(int, int, uint32_t) override { loads++; }
	// the all-reduces' partial sums, bytes a token, on every stage (none: every one goes whole)
	std::vector<protocol::AllreduceBytes> allreduce_sizes;
	const std::vector<protocol::AllreduceBytes> &allreduce_bytes(int) const override { return allreduce_sizes; }
	// ... of a stage's handoff, on every stage before the last with several shards a stage (none: it goes whole)
	protocol::AllreduceBytes handoff_size{ 0, 4 };
	protocol::AllreduceBytes handoff_bytes(int) const override { return handoff_size; }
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
	void incarnation_put(uint32_t v) override { incarnation = v; }
	bool logged(const std::string &what) const
	{
		for (const std::string &l : lines)
			if (l.find(what) != std::string::npos)
				return true;
		return false;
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
	protocol::encode(m, protocol::AssignMsg{ shard, version, -1, keep });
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
	protocol::encode(m, protocol::PollMsg{ r, completed, protocol::attempt_start(attempt), last, false,
					       protocol::PollData{ -1, 0, {}, {}, std::move(locations) } });
	return m;
}

// why a record that a node sent was told, the heard_flag bit aside
inline uint16_t why_of(const protocol::Msg &m)
{
	return protocol::why_of(m.h);
}

// node src's record, told for `why` (REC_*); one to a coordinator names its request (request_id)
inline protocol::Msg record_msg(const protocol::NodeRecord &r, int src, uint16_t why = protocol::rec_periodic, uint32_t request_id = 0)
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
inline std::vector<protocol::RequestStatus> told_status(const FakeIo &io, int x, uint16_t why = protocol::rec_periodic)
{
	std::vector<protocol::RequestStatus> out;
	for (const auto &[y, m] : io.out) {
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
	std::unique_ptr<Node> n;
	Request r;
	const int requester = 2 * layout.N;
	NodeRecord mate;
	int x;

	explicit RoleScene(int node) : x(node)
	{
		n = std::make_unique<Node>(layout, default_link, set, x, io, io, io, io);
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
		Coordinator c(layout, set, cap, layout.coordinator_of(on), coordinator_start(set, 1, r.prompt, r.n_gen, {}, requester));
		c.start(t);
		c.tick(t);
		for (auto &[to, m] : cap.out)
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
inline std::vector<std::pair<int, std::vector<PullItem>>> pulls_of(const FakeIo &io)
{
	std::vector<std::pair<int, std::vector<PullItem>>> v;
	for (const auto &[x, m] : io.out)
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
inline bool pulled_value(const FakeIo &io, const ValueName &n)
{
	for (const auto &[x, w] : pulls_of(io))
		for (const PullItem &i : w)
			if (i.name == n)
				return true;
	return false;
}

// the names of the rec_no records a node sent to x
inline std::vector<ValueName> said_to(const FakeIo &io, int x)
{
	std::vector<ValueName> all;
	for (const auto &[y, m] : io.out)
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
	return PieceRun::of(m.h, m.data, max).msgs();
}
// the parity piece of m in pieces of max bytes (more than one), as a node sends it after them
inline Msg parity_piece(const Msg &m, size_t max)
{
	const std::vector<char> p = parity_bytes(m.data, max);
	PieceRun r = PieceRun::of(m.h, m.data, max);
	r.last = 0;
	r.with_parity = true;
	r.parity = &p;
	std::vector<Msg> v = r.msgs();
	CHECK(v.size() == 1);
	return v[0];
}
// node n woken at each time it asked to be (NodeNetwork::wake_at; the last asked since io.wakes was cleared), while it
// asks again: what waits for its link up goes. How many times
inline int woken_while_asked(Node &n, FakeIo &io, int most = 8)
{
	int k = 0;
	for (size_t seen = 0; io.wakes.size() > seen; k++) {
		CHECK(k < most);
		seen = io.wakes.size();
		n.woken(io.wakes.back());
	}
	return k;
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
	std::unique_ptr<Node> n;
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
		link.datagram_max = 2;
		n = std::make_unique<Node>(layout, link, set, self, io, io, io, io);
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
	// node x's record of request 1: on `shard`, its step done `done` (its compute side took took_ms on it), catching up, as late
	// as it says (RequestStatus::for_pushing)
	void told(int x, int shard, bool can_progress, int32_t done = -1, bool catching = false, int32_t late_ms = 0, int32_t took_ms = -1)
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
		said.for_pushing = catching ? catching_said : late_ms;
		said.took_ms = took_ms;
		r.requests.push_back(said);
		n->message(++t, record_msg(r, x));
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
	void said(int x, const std::vector<ValueName> &names, uint8_t bits, int aux) { n->message(++t, said_msg(x, names, bits, aux)); }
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
};
