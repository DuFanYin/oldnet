// Tests of what --kind says of a run's devices (device/kinds.h): what is read of it, and what is refused, with why.
#include <stdexcept>

#include "device/kinds.h"
#include "tests/check.h"

using namespace device;

// a kind's nodes, each once, and what it has other than the nominal device, which is all of it that changes
TEST(kinds_said_of_devices)
{
	const std::vector<KindSaid> kinds = kinds_said(
		{ "old:5,1-2,2:mem-gbs=0.25,storage-mbs=10,storage-ms=0", "small-2:0:mem-mb=150.5" }, 6, false);
	CHECK(kinds.size() == 2 && kinds[0].name == "old" && kinds[0].nodes == (std::vector<int>{ 1, 2, 5 }) &&
		kinds[1].name == "small-2");
	DeviceSpec d = duo256m(), was = d;
	for (const auto &[option, x] : kinds[0].has)
		option->set(d, x);
	CHECK(d.memory_gbs == 0.25 && d.storage.mbs == 10 && d.storage.ms == 0 && d.storage.gb == was.storage.gb &&
		d.memory == was.memory);
	kinds[1].has[0].first->set(d, kinds[1].has[0].second);
	CHECK(d.memory == 301ull << 19);
	CHECK(kinds_said({ "old:0:slow=2" }, 6, true)[0].has[0] == (std::pair{ device_option("slow"), 2.0 }));
}

TEST(kinds_said_wrong_are_refused)
{
	const auto why = [](const std::vector<std::string> &said, bool slow = false) -> std::string {
		try {
			kinds_said(said, 8, slow);
		} catch (const std::invalid_argument &e) {
			return e.what();
		}
		return "";
	};
	for (const char *bad : { "", "old", "old:1", "old:x:mem-mb=1", "old:3-1:mem-mb=1", "old:-1:mem-mb=1",
		     "old:1:mem-mb", "old:1:mem-mb=1x", "old:1:mem-mb=", "old:1:", "old:1,:mem-mb=1", "old::mem-mb=1",
		     "old:1:mem-mb=1," })
		CHECK(why({ bad }).ends_with("NAME:NODES:WHAT=VALUE[,WHAT=VALUE..]"), bad);
	for (const char *bad : { ":1:mem-mb=1", "a b:1:mem-mb=1", "3:1:mem-mb=1", "nominal:1:mem-mb=1" })
		CHECK(why({ bad }).find("a name of its own") != std::string::npos, bad);
	for (const char *bad :
		{ "old:1:mem-gbs=0", "old:1:mem-gbs=-1", "old:1:mem-gbs=nan", "old:1:mem-mb=0", "old:1:mem-mb=inf" })
		CHECK(why({ bad }).ends_with("more than 0"), bad);
	CHECK(why({ "old:1:storage-mbs=-1" }).ends_with("storage-mbs: 0 or more") &&
		why({ "old:1:storage-mbs=0" }).empty());
	CHECK(why({ "old:8:mem-mb=1" }).ends_with("nodes 0 to 7") &&
		why({ "old:0-2000000000:mem-mb=1" }).ends_with("nodes 0 to 7"));
	CHECK(why({ "old:1:n-gen=4" }).find("n-gen: not one of mem-mb") != std::string::npos);
	CHECK(why({ "old:1:slow=2" }).find("slow: not one of") != std::string::npos &&
		why({ "old:1:slow=2" }, true).empty());
	CHECK(why({ "old:1:mem-mb=1,mem-mb=2" }).ends_with("said twice"));
	CHECK(why({ "old:1:mem-mb=1", "old:2:mem-mb=1" }).find("a name of its own") != std::string::npos);
	CHECK(why({ "old:0-1:mem-mb=1", "small:1:mem-mb=2" }).ends_with("node 1 is of old already"));
}
