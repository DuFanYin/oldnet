// Tests of the events between two of a node's states (protocol/node/state.h), on states made by hand: each kind where
// it is due and nowhere else, and a step counted once for each time it was begun.
#include <cstdint>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "protocol/node/state.h"
#include "tests/check.h"

using namespace protocol;

namespace {

// a node on shard 3, its weights loaded, its storage holding shards 3 and 7, that computes request 2 of requester 20:
// its KV cache through step 4, step 5 begun
NodeState computing()
{
	NodeState s;
	s.shard = 3;
	s.loaded = true;
	s.stored = { 3, 7 };
	s.request = RequestId{ 20, 2 };
	s.kv_cache = 6;
	s.rec.cache = 4;
	s.rec.step = 5;
	return s;
}

// the events between two states as a test reads them: "assigned shard=3 was=-1; stores shards=3,7" ("": none)
std::string said(const NodeState &before, const NodeState &after)
{
	std::string s;
	for (const NodeEvent &e : events(before, after)) {
		s += (s.empty() ? "" : "; ") + std::string(e.kind);
		for (const auto &[name, value] : e.with) {
			s += " " + std::string(name) + "=";
			if (const int64_t *n = std::get_if<int64_t>(&value))
				s += std::to_string(*n);
			else
				for (size_t i = 0; i < std::get<1>(value).size(); i++)
					s += (i ? "," : "") + std::to_string(std::get<1>(value)[i]);
		}
	}
	return s;
}

}	// namespace

TEST(state_events_none_of_what_no_event_is_of)
{
	NodeState a = computing(), b = a;
	CHECK(said(a, a) == "");
	// what a record says besides its KV cache and its step, no event is of
	b.rec.tokens = 3;
	b.rec.prompt = true;
	b.rec.log_to = LogTo{ 4, 4 };
	CHECK(!(a == b) && said(a, b) == "");
	// the empty KV cache made: no step gone through
	a.rec = b.rec = LaneRecord{};
	b.rec.cache = EMPTY;
	CHECK(said(a, b) == "");
}

TEST(state_events_of_a_process_that_starts)
{
	NodeState s;
	s.shard = 3;
	s.stored = { 3, 7 };
	CHECK(said(NodeState{}, s) == "assigned shard=3 was=-1; stores shards=3,7");
	// one whose storage holds nothing says of its storage only what it pulls
	s.stored.clear();
	s.pull = NodeState::Pull{ 3, 0, 40 };
	CHECK(said(NodeState{}, s) == "assigned shard=3 was=-1; pulled shard=3 done=0 of=40");
}

TEST(state_events_of_where_it_is)
{
	NodeState a = computing(), b = a;
	b.shard = 5;
	b.loaded = false;
	b.kv_cache = 7;
	b.rec = LaneRecord{};
	CHECK(said(a, b) == "assigned shard=5 was=3; dropped cache=4");
	NodeState c = b;
	c.loaded = true;
	CHECK(said(b, c) == "ready shard=5");
	// back on a shard whose weights are loaded still: ready there at once
	c.shard = 3;
	CHECK(said(b, c) == "assigned shard=3 was=5; ready shard=3");
}

TEST(state_events_of_a_pull)
{
	NodeState a = computing(), b;
	a.stored = { 7 };
	a.loaded = false;
	a.request = {};
	a.kv_cache = 0;
	a.rec = {};
	b = a;
	b.pull = NodeState::Pull{ 3, 0, 40 };
	CHECK(said(a, b) == "pulled shard=3 done=0 of=40");
	// each tenth of the ranges written, once
	size_t tenths = 0;
	for (int done = 1; done < 40; done++) {
		a = b;
		b.pull->done = done;
		CHECK(events(a, b).size() == (done % 4 == 0 ? 1u : 0u));
		tenths += events(a, b).size();
	}
	CHECK(tenths == 9);
	// the last range written: its storage holds the shard, and it pulls the next
	a = b;
	b.stored = { 3, 7 };
	b.pull = NodeState::Pull{ 9, 0, 40 };
	CHECK(said(a, b) == "pulled shard=3 done=40 of=40; stores shards=3,7; pulled shard=9 done=0 of=40");
	// a pull given up for another: nothing is said of it as done
	a = b;
	b.pull = NodeState::Pull{ 5, 0, 40 };
	CHECK(said(a, b) == "pulled shard=5 done=0 of=40");
	a = b;
	b.pull.reset();
	CHECK(said(a, b) == "");
	// its storage holds one fewer: a load found it not there
	a = b;
	b.stored = { 3 };
	CHECK(said(a, b) == "stores shards=3");
}

TEST(state_events_of_its_lane)
{
	NodeState a = computing(), b = a;
	// the step done, and the next begun at once
	b.rec.cache = 5;
	b.rec.step = 6;
	CHECK(said(a, b) == "through step=5; step step=6");
	// ... or not yet
	b.rec.step = NONE;
	CHECK(said(a, b) == "through step=5");
	// another request: of the one before, nothing more
	b = a;
	b.request = RequestId{ 21, 3 };
	b.kv_cache = 7;
	b.rec = LaneRecord{};
	CHECK(said(a, b) == "computes requester=21 request=3");
	b.request = {};
	b.kv_cache = 0;
	CHECK(said(a, b) == "computes requester=-1 request=0");
	// held against a state of no request: its KV cache and its step are said from nothing
	b = a;
	a.request = {};
	a.kv_cache = 0;
	a.rec = {};
	CHECK(said(a, b) == "computes requester=20 request=2; through step=4; step step=5");
}

// A step begun as many times as it was: one whose KV cache is dropped and that is begun again in the same input leaves
// a record that reads as before.
TEST(state_events_of_a_kv_cache_dropped)
{
	NodeState a = computing(), b = a;
	b.kv_cache = 7;
	b.rec.cache = EMPTY;
	b.rec.step = 0;
	CHECK(said(a, b) == "dropped cache=4; step step=0");
	a = b;
	b.kv_cache = 8;
	CHECK(a.rec == b.rec && said(a, b) == "dropped cache=-1; step step=0");
	// one that held no KV cache dropped none
	a.rec = b.rec = LaneRecord{};
	CHECK(said(a, b) == "");
}
