// Tests of the messages on the wire (protocol/msg.h): each kind's type, encoded and decoded.
#include "tests/protocol/harness.h"

using namespace protocol;

static bool same(const NodeRecord &a, const NodeRecord &b)
{
	if (a.shard != b.shard || a.ready != b.ready || a.version != b.version || a.counter != b.counter || a.stores != b.stores ||
	    a.checkpoints != b.checkpoints || a.requests.size() != b.requests.size() || a.heard.size() != b.heard.size())
		return false;
	for (size_t i = 0; i < a.requests.size(); i++)
		if (a.requests[i].request_id != b.requests[i].request_id || a.requests[i].attempt != b.requests[i].attempt || a.requests[i].done != b.requests[i].done ||
		    a.requests[i].can_progress != b.requests[i].can_progress || a.requests[i].has_input != b.requests[i].has_input ||
		    a.requests[i].tokens != b.requests[i].tokens ||
		    a.requests[i].over != b.requests[i].over || a.requests[i].retained_stages != b.requests[i].retained_stages ||
		    a.requests[i].catching != b.requests[i].catching)
			return false;
	for (size_t i = 0; i < a.heard.size(); i++) {
		const NeighbourReport &x = a.heard[i], &y = b.heard[i];
		if (x.node != y.node || x.ago_ms != y.ago_ms || x.shard != y.shard || x.ready != y.ready || x.version != y.version ||
		    x.counter != y.counter || x.has_said != y.has_said || x.said.attempt != y.said.attempt || x.said.done != y.said.done ||
		    x.said.can_progress != y.said.can_progress || x.said.has_input != y.said.has_input ||
		    x.said.over != y.said.over)
			return false;
	}
	return true;
}

template <class F> static bool every_prefix_fails(const std::vector<char> &d, F unpack)
{
	for (size_t n = 0; n < d.size(); n++)
		if (unpack(std::vector<char>(d.begin(), d.begin() + n)))
			return false;
	return true;
}

TEST(packing)
{
	NodeRecord r;
	r.shard = 7;
	r.ready = true;
	r.version = 3u << 20 | 5;
	r.counter = 99;
	r.stores = { 7, 8, 11 };
	r.checkpoints = { CheckpointEntry{ 1, 7, 0 }, CheckpointEntry{ 1, 3, 32, false } };
	r.requests = { RequestStatus{ 1, 4, 17, true, true, 18, false, { 2, 3 }, true },
		       RequestStatus{ 2, 1ULL << 40, no_step, false, false, 0, true },
		       RequestStatus{ 9, 1, -1, true, false, 0x7fffffff, false, { 0 } } };
	r.heard = { NeighbourReport{ 4, 120, 3, true, 2u << 20 | 1, 41, true, RequestStatus{ 1, 4, 16, false, true, 0, false } },
		    NeighbourReport{ 6, -1, -1, false, 0, 0, false, RequestStatus{} } };
	const std::vector<ValueName> names = { ValueName{ v_partial, 3, 5, 12 }, ValueName{ v_hidden, 0, 2, 12 }, ValueName{ v_token, 0, 0, 30 },
					  ValueName{ v_request, 0, 0, 0 }, ValueName{ v_kv_cache, 0, 4, 9 } };
	// a message's data cut short anywhere is refused, by its kind's decode
	auto cut_fails = [](const Msg &m, const std::function<bool(const Msg &)> &decodes) {
		return every_prefix_fails(m.data, [&](const std::vector<char> &x) {
			Msg k = m;
			k.data = x;
			return decodes(k);
		});
	};

	// a node's record (MsgKind::record): why it is told and what goes with it in the header (a poll's number, the shard refused,
	// a "no"'s time in flight); the record, then the names, in the data
	{
		Msg m = make_msg(MsgKind::record, 1, 0, 0, 0);
		RecordMsg a, b;
		a.why = rec_no;
		a.in_flight_ms = 250;
		a.record = r;
		a.names = names;
		encode(m, a);
		CHECK(m.h.flags == rec_no && why_of(m.h) == rec_no && m.h.aux == 251 && m.h.step == 0 && m.h.to == -1);
		CHECK(decode(m, b) && b.why == rec_no && b.in_flight_ms == 250 && same(r, b.record) && b.names == names);
		CHECK(cut_fails(m, [](const Msg &k) {
			RecordMsg c;
			return decode(k, c);
		}));
		a = RecordMsg{};
		a.why = rec_poll;
		a.echo = 77;
		encode(m, a);
		CHECK(m.h.flags == rec_poll && m.h.step == 77 && m.h.aux == 0 && decode(m, b) && b.why == rec_poll && b.echo == 77 &&
		      b.in_flight_ms == -1 && same(NodeRecord{}, b.record) && b.names.empty());
		a.why = rec_refuse;
		a.echo = 0;
		a.refused = 6;
		encode(m, a);
		CHECK(m.h.flags == rec_refuse && m.h.to == 6 && decode(m, b) && b.refused == 6);
		// ... a name with an answer's bits on its kind too
		a.why = rec_no;
		a.names = { ValueName{ (uint8_t)(v_kv_cache | name_in_flight), 0, 4, 9 } };
		encode(m, a);
		CHECK(decode(m, b) && b.names == a.names);
	}
	// heard_flag stays beside what a kind writes in flags, and comes off where the message arrives
	{
		Msg m = make_msg(MsgKind::record, 0, 0, 0, 0);
		set_heard(m.h, true);
		RecordMsg a;
		a.why = rec_no;
		encode(m, a);
		CHECK(m.h.flags == (rec_no | heard_flag) && why_of(m.h) == rec_no);
		CHECK(take_heard(m.h) && m.h.flags == rec_no && !take_heard(m.h) && m.h.flags == rec_no);
		set_heard(m.h, false);
		CHECK(m.h.flags == rec_no);
	}
	// a pull (MsgKind::pull): how long the sender has waited (a duration: 1 + whole milliseconds, at most INT32_MAX, 0 not said),
	// then what it wants of each value: a question (a name alone), all its pieces, or some of them
	{
		PullItem these;
		these.name = ValueName{ v_checkpoint, 0, 3, 32 };
		these.how = PullMode::these;
		these.count = 40;
		these.first = 16;
		these.pieces = { 0x81, 0x02 };
		PullItem all = question(ValueName{ v_partial, 2, 5, 12, 3 });
		all.how = PullMode::all;
		PullMsg a, b;
		for (const ValueName &n : names)
			a.items.push_back(question(n));
		a.items.push_back(all);
		a.items.push_back(these);
		Msg m = make_msg(MsgKind::pull, 1, 0, 0, 0);
		for (const auto &[ms, aux] : std::vector<std::pair<int64_t, int32_t>>{
			     { -1, 0 }, { 0, 1 }, { 41, 42 }, { INT32_MAX, INT32_MAX }, { INT64_MAX, INT32_MAX } }) {
			a.waited_ms = ms;
			encode(m, a);
			CHECK(m.h.aux == aux && decode(m, b) && b.waited_ms == (aux ? aux - 1 : -1));
		}
		CHECK(b.items.size() == a.items.size());
		for (size_t k = 0; k < a.items.size(); k++)
			CHECK(b.items[k].name == a.items[k].name && b.items[k].how == a.items[k].how);
		CHECK(b.items.back().count == 40 && b.items.back().first == 16 && b.items.back().pieces == these.pieces &&
		      b.items.back().wants(16) && b.items.back().wants(23) && b.items.back().wants(25) && !b.items.back().wants(17) &&
		      !b.items.back().wants(15));
		CHECK(cut_fails(m, [](const Msg &k) {
			PullMsg c;
			return decode(k, c);
		}));
		// a count that the data cannot hold is refused, not allocated
		for (int32_t k : { INT32_MAX, -1 }) {
			WireWriter w;
			w.put<int32_t>(k);
			m.data = w.d;
			AssignMsg c;
			CHECK(!decode(m, b));
			m.h.type = MsgKind::assign;
			CHECK(!decode(m, c));
			m.h.type = MsgKind::pull;
		}
	}
	// a coordinator's poll (MsgKind::poll): its number, the completed checkpoint, the lowest progress, the last stage's step
	// it knows and whether it is done in the header; the node's place in the order of succession, the tokens from the
	// first it lacks, the nodes it asks of and the locations it tells in the data, each section counted, none left out
	{
		PollMsg a{ 17, 32, 16, 40, false, false, false, PollData{ 2, 5, { 70, 71 }, { 3, 0, 447 }, { 5, 9, 2 } } }, b;
		Msg m = make_msg(MsgKind::poll, 1, 0, 0, 0);
		encode(m, a);
		CHECK(m.h.step == 17 && m.h.pos == 32 && m.h.aux == 16 && m.h.aux2 == 41 && m.h.flags == 0);
		CHECK(decode(m, b) && b.number == 17 && b.completed_checkpoint == 32 && b.lowest_progress == 16 && b.last_stage_progress == 40 && !b.done &&
		      b.data.place == 2 && b.data.tokens_from == 5 && b.data.tokens == a.data.tokens && b.data.about == a.data.about &&
		      b.data.locations == a.data.locations);
		for (size_t k = 0; k < m.data.size(); k++) {	// a cut poll is refused, its header read all the same
			Msg c = m;
			c.data.resize(k);
			CHECK(!decode(c, b) && b.number == 17);
		}
		a = PollMsg{ 0, -1, -1, -1, true, false, false, PollData{ -1, 0, {}, { 3 }, {} } };
		encode(m, a);
		CHECK(m.h.flags == poll_done && m.h.aux2 == 0 && decode(m, b) && b.done && b.last_stage_progress == -1 && b.data.place == -1 &&
		      b.data.tokens.empty() && b.data.about == std::vector<int>{ 3 } && b.data.locations.empty());
		encode(m, PollMsg{});
		CHECK(m.data.size() == 20);
	}
	// an assignment (MsgKind::assign): the shard and the version of the node's record seen (in attempt: it is of no request) in
	// the header; by request, the node that stays, in the data
	{
		AssignMsg a{ 5, 3ULL << 32 | 7, { { 1, 4, make_attempt(3, -1), 17 }, { 7, -1, 0, no_step } } }, b;
		Msg m = make_msg(MsgKind::assign, 0, 0, 0, 0);
		encode(m, a);
		CHECK(m.h.to == 5 && m.h.attempt == (3ULL << 32 | 7));
		CHECK(decode(m, b) && b.shard == 5 && b.version == (3ULL << 32 | 7) && b.farthest == a.farthest);
		CHECK(cut_fails(m, [](const Msg &k) {
			AssignMsg c;
			return decode(k, c);
		}));
	}

	// a checkpoint: the request's steps, the position, and the compute side's bytes (whatever is left is those)
	Snapshot sv, sv2;
	sv.M = 2;
	sv.last = 40;
	sv.n_past = 70;
	sv.blob = { 'a', 'b', 'c' };
	const std::vector<char> sd = pack_snapshot(sv);
	CHECK(sd.size() == 15 && unpack_snapshot(sd, sv2) && sv2.M == 2 && sv2.last == 40 && sv2.n_past == 70 && sv2.blob == sv.blob);
	for (size_t k = 0; k < 12; k++)
		CHECK(!unpack_snapshot(std::vector<char>(sd.begin(), sd.begin() + k), sv2));
	CHECK(attempt_count(make_attempt(3, 8)) == 3 && attempt_start(make_attempt(3, 8)) == 8 && attempt_start(make_attempt(1, -1)) == -1);
	CHECK(make_attempt(2, -1) < make_attempt(2, 0) && make_attempt(2, 100) < make_attempt(3, -1));

	Request q, q2;
	q.n_gen = 16;
	q.chunk_len = 32;
	q.prompt = { 5, 6, 7, 8, 9 };
	q.tokens = { 100, 101 };
	CHECK(unpack_request(pack_request(q), q2) && q2.n_gen == 16 && q2.chunk_len == 32 && q2.prompt == q.prompt && q2.tokens == q.tokens);
	CHECK(every_prefix_fails(pack_request(q), [](const std::vector<char> &x) {
		Request b;
		return unpack_request(x, b);
	}));

	// a value's header (MsgKind::value): its name, with its step's position and tokens, final_flag and again_flag beside it (an
	// all-reduce's number up to 255); the bits a value does not use (0x1000, 0x4000) stay clear; a name alone has none of
	// them. A checkpoint's and a KV cache's (MsgKind::checkpoint, MsgKind::kv_cache): the name alone, as a value's
	std::vector<ValueName> in_header = names;
	in_header.push_back(ValueName{ v_sum, 255, 3, 7 });
	in_header.push_back(ValueName{ v_sum, 2, 3, 7, 4 });
	for (const ValueName &n : in_header)
		for (bool final : { false, true })
			for (bool again : { false, true }) {
				MsgHeader h = make_msg(MsgKind::value, 0, 0, 0, 0).h;
				ValueHeader v;
				v.name = n;
				v.step = ValueStep{ 96, 32, final, again };
				encode(h, v);
				const ValueHeader w = value_header(h);
				CHECK(w.name == n && name_of(h) == n && ((h.flags & final_flag) != 0) == final && ((h.flags & again_flag) != 0) == again &&
				      (h.flags & 0x5000) == 0 && h.pos == 96 && h.T == 32 && w.step.pos == 96 && w.step.T == 32 &&
				      w.step.final == final && w.step.again == again);
				MsgHeader g = make_msg(MsgKind::checkpoint, 0, 0, 0, 0).h;
				encode(g, BulkHeader{ n });
				CHECK(name_of(g) == n && bulk_header(g).name == n && bulk_header(g).in_flight_ms == -1 && g.aux == 0 &&
				      (g.flags & (final_flag | again_flag)) == 0 && g.pos == 0 && g.T == 0);
			}
	// ... its aux and aux2: of a partial sum or a sum, the sender's all-reduces with their sum; of its first piece sent in
	// turn, when the rest will have left; the last stage's step the sender knows; of a token, whether made in the attempt
	{
		const ValueName n{ v_partial, 2, 3, 9 };
		MsgHeader h = make_msg(MsgKind::value, 0, 0, 0, 0).h;
		ValueHeader v;
		v.name = n;
		v.allreduces_done = 2;
		v.last_stage_step = 8;
		encode(h, v);
		ValueHeader w = value_header(h);
		CHECK(h.aux == 2 && h.aux2 == 9 && w.allreduces_done == 2 && w.in_turn_ms == -1 && w.last_stage_step == 8);
		w.in_turn_ms = 1500;	// its first piece sent in turn: aux says when the rest will have left
		encode(h, w);
		w = value_header(h);
		CHECK((h.flags & in_turn_flag) && h.aux == 1501 && w.in_turn_ms == 1500 && w.allreduces_done == 0 && w.name == n &&
		      w.last_stage_step == 8);
		v = ValueHeader{};
		v.name = n;
		encode(h, v);
		CHECK(h.aux2 == 0 && h.aux == 0 && !(h.flags & in_turn_flag) && value_header(h).last_stage_step == -1);
		v.name = ValueName{ v_token, 0, 0, 30 };	// a token's
		v.made_in_attempt = true;
		encode(h, v);
		CHECK(h.aux2 == 1 && value_header(h).made_in_attempt && token_header(30).name == v.name);
		v.made_in_attempt = false;
		encode(h, v);
		CHECK(h.aux2 == 0 && !value_header(h).made_in_attempt);
	}
	// a KV cache said to be in flight (MsgKind::kv_cache without data), an ask for the KV cache, a relay's target and the
	// address the network carries
	{
		MsgHeader h = make_msg(MsgKind::kv_cache, 0, 0, 0, 0).h;
		encode(h, BulkHeader{ ValueName{ v_kv_cache, 0, 4, 9 }, 0 });
		CHECK(h.aux == 1 && bulk_header(h).in_flight_ms == 0 && bulk_header(h).name == (ValueName{ v_kv_cache, 0, 4, 9 }));
		Msg m = make_msg(MsgKind::kv_cache_ask, 0, 0, 0, 0);
		encode(m, KvCacheAskMsg{ no_step });
		CHECK(m.h.step == (uint32_t)no_step && kv_cache_ask(m).done == no_step);
		encode(m, KvCacheAskMsg{ 12 });
		CHECK(m.h.step == 12 && kv_cache_ask(m).done == 12);
		MsgHeader r = make_msg(MsgKind::relay, 0, 0, 0, 0).h;
		encode(r, RelayHeader{ 9, NetworkAddress{ 4242, 0x0100007f } });
		CHECK(r.pos == 9 && r.aux == 4242 && r.aux2 == 0x0100007f && relay_header(r).to == 9 && relay_header(r).carried.port == 4242 &&
		      relay_header(r).carried.ipv4 == 0x0100007f);
	}
	// a token's data, a stage's input's
	CHECK(token_in(pack_token(73)) == 73 && pack_token(73).size() == 4 && pack_token(no_token).empty() &&
	      token_in({}) == no_token && token_in(std::vector<char>(3)) == no_token);
	{
		const std::vector<char> bytes{ 1, 2, 3 };
		const std::vector<char> d = pack_hidden(5, 20, { 7, 8 }, bytes);
		int32_t M = 0, last = 0;
		std::vector<int32_t> toks;
		std::vector<char> got;
		CHECK(d.size() == 8 + 2 * 4 + 3 && hidden_shape(d, M, last) && M == 5 && last == 20);
		CHECK(hidden_of(d, 2, toks, &got) && toks == (std::vector<int32_t>{ 7, 8 }) && got == bytes);
		toks = { 1 };
		CHECK(!hidden_of(d, 5, toks, nullptr) && toks == (std::vector<int32_t>{ 1 }) && !hidden_of(d, -1, toks, nullptr));
		CHECK(!hidden_shape(std::vector<char>(7), M, last));
	}
	// the anti-entropy's (MsgKind::record): others' records (read as far as the data goes), in answer to an older record (its
	// counter, in attempt) or to a rec_ready (step 1); digests; versions by group
	{
		const std::vector<RecordOf> rs{ RecordOf{ 3, 1, true, 5ULL << 32 | 2 }, RecordOf{ 4, -1, false, 9 } };
		Msg m = make_msg(MsgKind::record, 0, 0, 0, 0);
		encode(m, RecordsOfMsg{ -1, false, rs });
		RecordsOfMsg back;
		CHECK(m.h.flags == rec_of && m.h.attempt == 0 && m.h.step == 0 && m.data.size() == 4 + 2 * 20 &&
		      records_of_room(4 + 2 * 20) == 2 && records_of_room(4 + 2 * 20 - 1) == 1 && records_of_room(3) == 0);
		CHECK(decode(m, back) && back.counter_here == -1 && !back.answers_ready && back.records.size() == 2 &&
		      back.records[0].node == 3 && back.records[0].shard == 1 && back.records[0].ready &&
		      back.records[0].version == (5ULL << 32 | 2) && back.records[1].node == 4 && back.records[1].shard == -1 &&
		      !back.records[1].ready && back.records[1].version == 9);
		m.data.resize(m.data.size() - 1);	// the last one cut short: the first alone
		CHECK(decode(m, back) && back.records.size() == 1);
		m.data.clear();
		CHECK(decode(m, back) && back.records.empty());
		encode(m, RecordsOfMsg{ 41, true, {} });
		CHECK(m.h.attempt == 42 && m.h.step == 1 && decode(m, back) && back.counter_here == 41 && back.answers_ready);
		m.h.attempt = UINT64_MAX;	// as many as it can say
		CHECK(decode(m, back) && back.counter_here == INT64_MAX);
		DigestMsg dg;
		encode(m, DigestMsg{ { 1, 2, 3 } });
		CHECK(why_of(m.h) == rec_digest && decode(m, 3, dg) && dg.digests == (std::vector<uint64_t>{ 1, 2, 3 }));
		encode(m, DigestMsg{ { 1, 2 } });
		CHECK(!decode(m, 3, dg));
		// 40 nodes: groups 0 (32 nodes) and 1 (8 nodes)
		const std::vector<GroupVersions> gs{ GroupVersions{ 1, std::vector<uint64_t>(8, 6) } };
		VersionsMsg vb;
		encode(m, VersionsMsg{ false, gs });
		CHECK(why_of(m.h) == rec_versions && m.data.size() == 4 + 4 + 8 * 8 && decode(m, 40, vb) && !vb.answer &&
		      vb.groups.size() == 1 && vb.groups[0].group == 1 && vb.groups[0].versions == gs[0].versions);
		CHECK(!decode(m, 32, vb));	// no group 1 of 32 nodes
		encode(m, VersionsMsg{ true, gs });
		CHECK(why_of(m.h) == rec_versions2 && decode(m, 40, vb) && vb.answer);
		m.data.resize(m.data.size() - 8);
		CHECK(!decode(m, 40, vb));	// a version short
	}

	// a message inside a relay
	Msg m = make_msg(MsgKind::pull, 3, 12, 5, 0);
	m.h.attempt = 9;
	m.h.src = 41;
	PullMsg p;
	for (const ValueName &n : names)
		p.items.push_back(question(n));
	encode(m, p);
	Msg in;
	CHECK(unpack_inner(pack_inner(m), in) && in.h.type == MsgKind::pull && in.h.request_id == 3 && in.h.attempt == 9 && in.h.src == 41 &&
	      in.data == m.data && in.h.bytes == m.data.size());
	CHECK(!unpack_inner(std::vector<char>(63), in));
}

// Every message is one datagram, its data datagram_max bytes at most (device/network.h), at the largest scale (1601
// nodes, 20 stages): a poll with as many tokens, nodes asked of and locations as it carries; the directory's digest;
// the records passed on and the versions, as many as fit; a record's names, and the reports of the nodes a poll asked
// of, in as many whole records as they need (the reports beyond those that fit asked at the next polls); a node's pull
// of many items, an item of the widest bitmap among them, in as many pulls, the items in order
TEST(one_datagram)
{
	const size_t max = (size_t)default_link.datagram_max;
	const int N = 1601, G = 20;
	PollMsg p{ 1, 10, 9, 8, false, false, false, PollData{} };
	p.data.place = 3;
	p.data.tokens.assign(poll_tokens_most, 7);
	p.data.about.assign(about_most, N - 1);
	p.data.locations.assign(locations_most, N - 1);
	Msg poll = make_msg(MsgKind::poll, 1, 0, 0, 0);
	encode(poll, p);
	Msg digest = make_msg(MsgKind::record, 0, 0, 0, 0);
	encode(digest, DigestMsg{ std::vector<uint64_t>((N + digest_group - 1) / digest_group, 1) });
	Msg of = make_msg(MsgKind::record, 0, 0, 0, 0);
	encode(of, RecordsOfMsg{ -1, false, std::vector<RecordOf>(records_of_room((int)max), RecordOf{ N - 1, 319, true, 1 }) });
	std::vector<int> groups((N + digest_group - 1) / digest_group);
	for (int g = 0; g < (int)groups.size(); g++)
		groups[g] = g;
	VersionsMsg vs;
	for (int g : Directory::fitting(groups, 0, (int)max))
		vs.groups.push_back(GroupVersions{ g, std::vector<uint64_t>(digest_group, 1) });
	Msg versions = make_msg(MsgKind::record, 0, 0, 0, 0);
	encode(versions, vs);
	CHECK(poll.data.size() <= max && digest.data.size() <= max && of.data.size() <= max && versions.data.size() <= max && vs.groups.size() > 1);

	NodeRecord r;
	r.shard = 3;
	r.stores = { 3, 4, 5, 6, 7 };
	for (int s = 0; s < 4; s++)
		r.checkpoints.push_back(CheckpointEntry{ 1, 3 + s, 8 * s, true });
	RequestStatus st{ 1, make_attempt(2, 8), 9, true };
	for (int g = 0; g < G; g++)
		st.retained_stages.push_back(g);
	r.requests = { st };
	r.heard.assign(about_most, NeighbourReport{ 1, 5, 7, true, 1, 2, true, st });
	for (int i = 0; i < (int)about_most; i++)
		r.heard[i].node = i;
	RecordMsg answer;
	answer.why = rec_poll;
	answer.record = r;
	const std::vector<Msg> answers = record_msgs(make_msg(MsgKind::record, 1, 0, 0, 0), answer, max);
	RecordMsg back;
	CHECK(answers.size() == 1 && answers[0].data.size() <= max && decode(answers[0], back) && !back.record.heard.empty() &&
	      back.record.heard.size() < about_most && back.record.heard.back().node == (int)back.record.heard.size() - 1);
	RecordMsg no;
	no.why = rec_no;
	no.record = r;
	no.record.heard.clear();
	for (int i = 0; i < 200; i++)
		no.names.push_back(ValueName{ v_partial, 0, i % 16, i });
	const std::vector<Msg> nos = record_msgs(make_msg(MsgKind::record, 1, 0, 0, 0), no, max);
	std::vector<ValueName> said;
	for (const Msg &m : nos) {
		CHECK(m.data.size() <= max && decode(m, back) && same(back.record, no.record) && back.why == rec_no);
		said.insert(said.end(), back.names.begin(), back.names.end());
	}
	CHECK(nos.size() > 1 && said == no.names);

	PullMsg pull{ 5, {} };
	for (int i = 0; i < 300; i++)
		pull.items.push_back(question(ValueName{ v_partial, 0, i % 16, i }));
	PullItem wide;
	wide.name = ValueName{ v_checkpoint, 0, 3, 8 };
	wide.how = PullMode::these;
	wide.count = 0xffff;
	wide.pieces.assign(these_span_most(max) / 8, 0xff);
	pull.items.insert(pull.items.begin() + 150, wide);
	const std::vector<Msg> pulls = pull_msgs(make_msg(MsgKind::pull, 1, 0, 0, 0), pull, max);
	std::vector<PullItem> asked;
	for (const Msg &m : pulls) {
		PullMsg q;
		CHECK(m.data.size() <= max && decode(m, q) && q.waited_ms == 5);
		asked.insert(asked.end(), q.items.begin(), q.items.end());
	}
	CHECK(pulls.size() > 2 && asked.size() == pull.items.size());
	for (size_t i = 0; i < asked.size(); i++)
		CHECK(asked[i].name == pull.items[i].name && asked[i].how == pull.items[i].how && asked[i].pieces == pull.items[i].pieces);
}

// A shard's range not given (MsgKind::shard without data, NotGiven): its name and why; a piece of a range is not one
// what a node's storage gives none of (a shard's range, a step's rows), and why; a piece is not that
TEST(not_given)
{
	Msg m = make_msg(MsgKind::shard, 0, 0, 0, 0);
	encode(m, NotGiven{ ValueName{ v_shard, 0, 7, 3 }, queued, 2500 });
	NotGiven s;
	CHECK(decode(m, s) && s.name == (ValueName{ v_shard, 0, 7, 3 }) && s.why == queued && s.wait_ms == 2500);
	m.data.assign(10, 'x');
	CHECK(!decode(m, s));
}

// a step's rows asked: what (all, or the pieces wanted), the step's T and the tokens with their history; not whole, not
// of rows, or with fewer tokens than T: not one
TEST(rows_ask)
{
	RowsAsk a;
	a.what.name = ValueName{ v_rows, 0, 1, 9 };
	a.what.how = PullMode::these;
	a.what.count = 20;
	a.what.first = 3;
	a.what.pieces = { 5 };
	a.T = 2;
	a.tokens = { 4, 5, 6, 7 };
	Msg m = make_msg(MsgKind::rows_ask, 3, 0, 0, 0);
	encode(m, a);
	RowsAsk b;
	CHECK(decode(m, b) && b.what.name == a.what.name && b.what.how == PullMode::these && b.what.count == 20 && b.what.first == 3 &&
	      b.what.pieces == a.what.pieces && b.T == 2 && b.tokens == a.tokens);
	Msg cut = m;
	cut.data.resize(cut.data.size() - 1);
	CHECK(!decode(cut, b));
	a.T = 5;
	encode(m, a);
	CHECK(!decode(m, b));
	a.T = 2;
	a.what.name.kind = v_shard;
	encode(m, a);
	CHECK(!decode(m, b));
}
