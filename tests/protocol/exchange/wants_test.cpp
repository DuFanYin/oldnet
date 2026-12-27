// Tests of by which names what a node lacks is asked (protocol/exchange/wants.h): the ranges its storage pulls, of as
// many as store them; what a header lacks, of who says it has it; a run's needs by their names, its log's cells last; and
// what is kept of what a run wants, value by value, the same as laid out anew.
#include <cstdint>
#include <format>
#include <set>
#include <vector>

#include "protocol/exchange/asking.h"
#include "protocol/exchange/wants.h"
#include "protocol/serving/jobs.h"
#include "tests/check.h"
#include "tests/protocol/exchange/peers_fixture.h"
#include "tests/protocol/serving/lane_fixture.h"

using namespace protocol;
using lane_fixture::OneLane;

namespace {

// a shard's weights eight ranges
Terms eight_ranges(const Layout &l)
{
	Terms t = OneLane::terms_on(l);
	for (int g = 0; g < l.G; g++)
		t.model.stages[(size_t)g].shard_bytes = 8 * t.range_bytes;
	return t;
}

std::vector<Name> names(const std::vector<Want> &ws)
{
	std::vector<Name> out;
	for (const Want &w : ws)
		out.push_back(w.name);
	return out;
}

}	// namespace

// The first copy of its shard's weights: two ranges of each node that stores them, of one at least and of no more than
// the link down takes at once, and so many places on the link down. One more copy: asked as what no one waits for,
// with no place there; and while something presses, only the ranges asked for already go on
TEST(wants_ranges_of_as_many_as_store_them)
{
	const Layout l = block_layout(2, 1, 5, 1);
	OneLane w(0, eight_ranges(l), l);	// node 0, on shard 0, its storage empty
	const Fetch none_asked;
	CHECK(weights_wants(w.res, none_asked, pulls_of(w.env, 3), true, false).wants.empty());	// (nothing pulled yet)
	CHECK(w.res.pull() && w.res.pulls_its_shard() && !one_more_copy(w.res, true) && one_more_copy(w.res, false));
	const int most = w.env.terms.link.givers_at_once();
	const Ranges none = weights_wants(w.res, none_asked, pulls_of(w.env, 0), true, false), two = weights_wants(w.res, none_asked, pulls_of(w.env, 2), true, false),
		     many = weights_wants(w.res, none_asked, pulls_of(w.env, 100), true, false);
	CHECK(none.wants.size() == (size_t)Residence::of_each && none.places == 1 && none.wants[0].name == weights_name(0, 0) && none.wants[0].of == Class::bulk);
	CHECK(most >= 2 && two.wants.size() == 2 * (size_t)Residence::of_each && two.places == 2);
	CHECK(many.wants.size() == std::min<size_t>(8, (size_t)(most * Residence::of_each)) && many.places == std::min(most, 8));
	// one more copy
	const Ranges copy = weights_wants(w.res, none_asked, pulls_of(w.env, 2), false, false);
	CHECK(copy.wants.size() == two.wants.size() && copy.places == 0 && copy.wants[0].of == Class::spare);
	Fetch asked;
	asked.say({ Want{ weights_name(0, 1) } });
	const Ranges pressed = weights_wants(w.res, asked, pulls_of(w.env, 2), false, true);
	CHECK(names(pressed.wants) == std::vector<Name>{ weights_name(0, 1) } && pressed.places == 0);
	CHECK(weights_wants(w.res, asked, pulls_of(w.env, 2), true, true).wants.size() == two.wants.size());	// (the first copy: whatever presses)
}

// What a header lacks is asked of the node that said it has it, while that one answers: the request itself; with it,
// its tokens from the first it lacks, as many as that node has more, no more names at once than a datagram asks for,
// and none that the lane's run asks for. What a header lacks no more is kept no longer
TEST(wants_what_a_header_lacks_of_who_says_it_has_it)
{
	using namespace peers_fixture;
	World p;	// (node 1's evidence: who answers)
	OneLane w(1);
	w.begins();	// (its headers heard of the request, of which the name alone is here)
	const uint64_t now = 300;
	HeadersWanted kept;
	kept.heard(w.headers, 3, RequestSaid{ w.r, 50 });
	CHECK(kept.more().size() == 1 && headers_wants(p.peers.ev, w.headers, kept.more(), nullptr, now).empty());	// (node 3 was never heard)
	p.says(3, 1, 2, 150, 200);
	const std::vector<Want> first = headers_wants(p.peers.ev, w.headers, kept.more(), nullptr, now);
	CHECK(first.size() == 1 && first[0].name == request_name(w.r) && first[0].hint == 3 && first[0].said && first[0].of == Class::bulk &&
	      first[0].holds_up == HoldsUp::not_yet);
	w.has_request();	// (a prompt of one step: its tokens are lacked from step 1 on)
	const int32_t from = w.headers.lacks_from(w.r);
	const std::vector<Want> tokens = headers_wants(p.peers.ev, w.headers, kept.more(), nullptr, now);
	CHECK(tokens.size() == (size_t)header_names_at_once && tokens[0].name == token_name(w.r, from) && tokens.back().name == token_name(w.r, from + header_names_at_once - 1));
	Fetch run;
	run.say({ Want{ token_name(w.r, from) } });
	CHECK(headers_wants(p.peers.ev, w.headers, kept.more(), &run, now)[0].name == token_name(w.r, from + 1));
	kept.kept_up(w.headers);
	CHECK(kept.more().size() == 1);
	kept.heard(w.headers, 3, RequestSaid{ w.r, w.headers.tokens(w.r) + 1 });	// it has one more than this node, which comes
	w.headers.put(token_name(w.r, from), encode_token(7));
	kept.kept_up(w.headers);
	CHECK(kept.more().empty());
}

// A run's needs by their names: the request itself, of the node heard to say it has it; a value, unless the lane holds
// it; what its log is filled with last, of its stage's nodes and holding nothing up, unless a log of its holds it
TEST(wants_a_need_by_its_names)
{
	OneLane w(1);
	w.begins();
	Jobs jobs(w.lane, w.cmp, w.store);
	std::vector<Need> lacks = needs_of(w.lane, {});
	CHECK(lacks.size() == 1 && lacks[0].of == Need::Of::request);
	const std::vector<Want> request = routes(RunNow{ w.lane, jobs, 3 }, lacks[0]);
	CHECK(request.size() == 1 && request[0].name == request_name(w.r) && request[0].hint == 3 && request[0].of == Class::step && !request[0].peer);
	CHECK(wants(RunNow{ w.lane, jobs, 3 }, lacks) == request);
	w.has_request();
	CHECK(routes(RunNow{ w.lane, jobs, 3 }, lacks[0]).empty());	// (its header has it)
	Need value;
	value.name = handed_name(w.r, 0, 1);
	value.holds_up = HoldsUp::stopped;
	const std::vector<Want> one = routes(RunNow{ w.lane, jobs, -1 }, value);
	CHECK(one.size() == 1 && one[0].name == value.name && one[0].holds_up == HoldsUp::stopped && one[0].hint == -1);
	w.lane.put(value.name, encode_handed({ 7 }, std::vector<char>{ 'h' }));
	CHECK(routes(RunNow{ w.lane, jobs, -1 }, value).empty());
	// its log's cells: after what the run lacks to go on
	const std::vector<Name> fill = log_fill(w.env, w.lane, 2, 0);
	lacks = needs_of(w.lane, fill);
	const std::vector<Need> own = needs(w.lane);
	CHECK(!fill.empty() && lacks.size() == own.size() + fill.size() && own.size() == 1);
	for (size_t k = 0; k < fill.size(); k++) {
		const Need &cell = lacks[own.size() + k];
		CHECK(cell.of == Need::Of::log && cell.name == fill[k] && cell.holds_up == HoldsUp::not_yet);
		const std::vector<Want> of_peers = routes(RunNow{ w.lane, jobs, -1 }, cell);
		CHECK(of_peers.size() == 1 && of_peers[0].peer && of_peers[0].of == Class::bulk && of_peers[0].holds_up == HoldsUp::not_yet);
	}
	// (of as many cells as the link down takes less the places the weights take there)
	CHECK(log_fill(w.env, w.lane, 2, w.env.terms.link.givers_at_once()).empty() && log_fill(w.env, w.lane, NONE, 0).empty());
}

// An all-reduce asked for is kept value by value: whatever comes to be held or is let go of, one after another in any order,
// what is wanted of it is what it would be laid out anew; the head's, which gathers parts of other stages, and one in
// slices as well. The sum as long as it is lacked, lazily, and each part it lacks
TEST(wants_keeps_an_all_reduce_as_it_would_be_laid_out)
{
	uint32_t draw = 12345;
	const auto one_of = [&](uint32_t n) { return (draw = draw * 1103515245u + 12345u) / 65536u % n; };
	int over = 0, sums = 0;	// how often an all-reduce was over; and its sum wanted
	for (const bool slices : { false, true }) {
		const Layout l = block_layout(2, 4, 16, 1);	// two stages of four shards, two nodes each; node 1 on shard 1
		OneLane w(1, OneLane::terms_on(l), l);
		w.begins();
		Jobs jobs(w.lane, w.cmp, w.store);
		const RequestId r = w.r;
		const auto round = [&](uint8_t j, bool head) {
			Need n;
			n.of = Need::Of::round;
			n.step = 3;
			n.round = Round{ 0, j, sum_name(r, 0, j, 3), {}, {} };
			n.round.sliced = slices && !head;
			for (int32_t p = 0; p < 4; p++)
				n.round.parts.push_back(part_name(r, p, j, 3));
			if (head)
				n.round.gathered = { part_name(r, 5, j, 3), part_name(r, 6, j, 3) };
			return n;
		};
		std::vector<Need> need = { round(0, false), round(1, false), round(head_round, true) };
		Fetch in;
		Wanted kept;
		for (int k = 0; k < 6000; k++) {
			const bool anew = k == 0 || one_of(40) == 0;
			const Round &a = need[one_of(3)].round;
			std::vector<Name> of{ a.sum, a.parts[one_of(4)], part_name(r, 1, a.round, 3) };
			if (!a.gathered.empty())
				of.push_back(a.gathered[one_of(2)]);
			const Name n = of[one_of((uint32_t)of.size())];
			// a value comes to be held, or goes
			const Name m = slices && a.round != head_round && one_of(3) ? slice_name(n, (int)one_of(4)) : n;
			if (w.lane.held(m))
				w.lane.drop_made({ m });
			else
				w.lane.put_made(m, { 'v' });
			for (Need &g : need)
				g.holds_up = anew && one_of(2) ? HoldsUp::stopped : g.holds_up;
			std::vector<Need> laid = need;
			const RunNow run{ w.lane, jobs, -1 };
			Changes since;
			since.held = { m };
			kept.kept_up(run, anew ? &laid : nullptr, since, in);
			if (in.wants() != wants(run, need)) {
				CHECK(false, std::format("after {} changes, in slices {}", k, slices));
				return;
			}
			for (const Wanted::Routed &g : kept.needs())
				over += g.reduce->over;
			// (its own part of the head's made, those it gathers are of no use to it; none of what it holds is)
			for (const Want &x : in.wants())
				sums += x.lazy;
			for (const Want &x : in.wants())
				CHECK(!w.lane.holds(x.name) && !(w.lane.holds(part_name(r, 1, head_round, 3)) && (x.name.at == 5 || x.name.at == 6) && x.name.kind == Kind::part));
		}
	}
	CHECK(over > 1000 && sums > 1000);
}
