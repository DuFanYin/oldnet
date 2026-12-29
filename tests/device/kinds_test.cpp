// Tests of what --kind says of a run's devices (device/kinds.h): what is read of it, and what is refused, with why.
#include "device/kinds.h"

#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "tests/check.h"

using namespace device;

namespace {

// Why these are refused for a run of 8 nodes ("": they are not).
std::string refusal(const std::vector<std::string> &given, SlowOption slow = SlowOption::refused)
{
	try {
		(void)parse_kinds(given, 8, slow);
	} catch (const std::invalid_argument &error) {
		return error.what();
	}
	return "";
}

bool has(const std::string &text, const std::string &part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST(kind_has_its_nodes_each_once_and_what_it_gives_other_than_the_nominal_device)
{
	const std::vector<KindOption> kinds =
		parse_kinds({ "old:5,1-2,2:mem-gbs=0.25,storage-mbs=10,storage-ms=0", "small-2:0:mem-mb=150.5" }, 6,
			SlowOption::refused);
	CHECK(kinds.size() == 2 && kinds[0].name == "old" && kinds[0].nodes == (std::vector<int>{ 1, 2, 5 }) &&
		kinds[1].name == "small-2" && kinds[1].nodes == std::vector<int>{ 0 });
	const DeviceSpec nominal = make_duo256m();
	DeviceSpec spec = nominal;
	for (const auto &[option, value] : kinds[0].options)
		option->set(spec, value);
	CHECK(spec.memory_gbs == 0.25 && spec.storage.rate_mbs == 10 && spec.storage.latency_ms == 0);
	CHECK(spec.storage.size_gb == nominal.storage.size_gb && spec.memory_bytes == nominal.memory_bytes);
	const auto &[option, value] = kinds[1].options.at(0);
	option->set(spec, value);
	CHECK(spec.memory_bytes == 301ull << 19);
}

TEST(kind_is_slow_only_where_the_run_can_make_it_so)
{
	const std::vector<KindOption> kinds = parse_kinds({ "old:0:slow=2" }, 6, SlowOption::allowed);
	CHECK(kinds.at(0).options.at(0) == (std::pair{ find_device_option("slow"), 2.0 }));
	CHECK(has(refusal({ "old:1:slow=2" }), "slow: not one of mem-mb") &&
		refusal({ "old:1:slow=2" }, SlowOption::allowed).empty());
}

TEST(kind_of_another_form_is_refused)
{
	for (const char *given : { "", "old", "old:1", "old:x:mem-mb=1", "old:3-1:mem-mb=1", "old:-1:mem-mb=1",
		     "old:1:mem-mb", "old:1:mem-mb=1x", "old:1:mem-mb=", "old:1:", "old:1,:mem-mb=1", "old::mem-mb=1",
		     "old:1:mem-mb=1,", "old:1:mem-gbs=nan", "old:1:mem-mb=inf" })
		CHECK(refusal({ given }) == std::string(given) + ": NAME:NODES:WHAT=VALUE[,WHAT=VALUE..]", given);
}

TEST(kind_needs_a_name_of_its_own)
{
	for (const char *given : { ":1:mem-mb=1", "a b:1:mem-mb=1", "3:1:mem-mb=1", "nominal:1:mem-mb=1" })
		CHECK(has(refusal({ given }), "a name of its own"), given);
	CHECK(has(refusal({ "old:1:mem-mb=1", "old:2:mem-mb=1" }), "old:2:mem-mb=1: a name of its own"));
}

TEST(kind_with_a_value_that_no_device_has_is_refused)
{
	for (const char *given : { "old:1:mem-gbs=0", "old:1:mem-gbs=-1", "old:1:mem-mb=0" })
		CHECK(refusal({ given }).ends_with("more than 0"), given);
	CHECK(refusal({ "old:1:storage-mbs=-1" }).ends_with("storage-mbs: 0 or more"));
	CHECK(refusal({ "old:1:storage-mbs=0" }).empty());
	CHECK(has(refusal({ "old:1:n-gen=4" }), "n-gen: not one of mem-mb"));
	CHECK(refusal({ "old:1:mem-mb=1,mem-mb=2" }).ends_with("mem-mb: said twice"));
}

TEST(kind_is_of_nodes_that_the_run_has_and_no_other_kind_does)
{
	CHECK(refusal({ "old:8:mem-mb=1" }).ends_with("nodes 0 to 7"));
	CHECK(refusal({ "old:0-2000000000:mem-mb=1" }).ends_with("nodes 0 to 7"));
	CHECK(refusal({ "old:0-1:mem-mb=1", "small:1:mem-mb=2" }).ends_with("node 1 is of old already"));
}
