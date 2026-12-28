// Tests of the lines a program reads of a process's output (common/line.h): each type of value as it is written, a
// struct's counts, an event given as its kind and what it carries, and a line after its time and whose it is.
#include <cstdint>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "common/line.h"
#include "tests/check.h"

using namespace common;

namespace {

struct Counts {
	uint64_t in = 1, lost = 9;
	template <class F> void each(F &&f) const
	{
		f("in", in);
		f("lost", lost);
	}
};

// an event as the protocol gives one (protocol::NodeEvent)
struct Event {
	std::string_view kind;
	std::vector<std::pair<std::string_view, std::variant<int64_t, std::vector<int32_t>>>> values;
};

}  // namespace

TEST(line_writes_a_value_by_its_type)
{
	CHECK(Line("ready").put("shard", 5).str() == "ready shard=5");
	CHECK(Line("assigned").put("shard", (int32_t)3).put("was", -1).str() == "assigned shard=3 was=-1");
	CHECK(Line("on").put("node", 3u).put("wiped", true).str() == "on node=3 wiped=1");
	CHECK(Line("loaded").put("shard", 5).put("s", 2.1254).str() == "loaded shard=5 s=2.125");
	CHECK(Line("n").put("most", UINT64_MAX).put("least", INT64_MIN).str() ==
		"n most=18446744073709551615 least=-9223372036854775808");
	// a list: of a vector, of a set; of none
	CHECK(Line("storage").put("shards", std::vector<int32_t>{ 3, 7 }).str() == "storage shards=[3,7]");
	CHECK(Line("cut").put("a", std::set<int>{ 2, 0, 1 }).put("b", std::set<int>{}).str() == "cut a=[0,1,2] b=[]");
	// a text: whatever is in it, the two characters that would end it or escape escaped, a line's end too
	CHECK(Line("wrong").put("text", "step 3: 2 = [1,1] ok").str() == R"(wrong text="step 3: 2 = [1,1] ok")");
	CHECK(Line("run").put("command", std::string(R"(--set a="b c" \d)")).put("n", 1).str() ==
		R"(run command="--set a=\"b c\" \\d" n=1)");
	CHECK(Line("wrong").put("text", std::string_view("two\nlines")).str() == R"(wrong text="two\nlines")");
	CHECK(Line("wrong").put("text", "").str() == R"(wrong text="")");
}

// The counts have the names and the order of the struct, and a prefix before each if one is given.
TEST(line_of_counts_has_each_count_of_a_struct)
{
	CHECK(Line("counts net").add(Counts{}, "x_").put("y", (uint64_t)3).str() == "counts net x_in=1 x_lost=9 y=3");
	CHECK(Line("counts net").add(Counts{}).str() == "counts net in=1 lost=9");
}

TEST(line_of_an_event_has_its_kind_and_what_it_carries)
{
	const Event stores{ "storage", { { "shards", std::vector<int32_t>{ 3, 7 } } } },
		assigned{ "assigned", { { "shard", 3 }, { "was", -1 } } };
	CHECK(Line(stores).str() == "storage shards=[3,7]");
	CHECK(Line(assigned).str() == "assigned shard=3 was=-1");
}

TEST(line_comes_after_its_time_and_its_speaker)
{
	CHECK(line_at(12.3456, "node 3", Line("ready").put("shard", 5)) == "    12.346 node 3: ready shard=5");
	CHECK(line_at(0, "run", Line("off").put("node", 3)) == "     0.000 run: off node=3");
	CHECK(line_at(-1.5, "node 3: a sentence") == "    -1.500 node 3: a sentence");
}
