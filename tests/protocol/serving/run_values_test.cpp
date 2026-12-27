// Tests of RunValues.
#include <algorithm>
#include <vector>

#include "protocol/serving/run_values.h"
#include "tests/check.h"

using namespace protocol;

namespace {

const RequestId r1{ 9, 1 };
std::vector<char> bytes(size_t count, char fill) { return std::vector<char>(count, fill); }

}  // namespace

// store holds a value for the reason the caller gives, and replaces a held value of the same name. Only a new name is
// listed as a change.
TEST(run_values_store_replaces_a_value_and_lists_only_new_names)
{
	std::vector<ValueName> changed;
	RunValues values(changed);
	const ValueName part = partial_sum_name(r1, 1, 3, 5), head = partial_sum_name(r1, 1, head_allreduce, 5);
	CHECK(!values.find_bytes(part));
	CHECK(!values.find(part));
	CHECK(values.total_bytes() == 0);
	values.store(part, bytes(8, 'a'), RunValues::RetainReason::step);
	CHECK(*values.find_bytes(part) == bytes(8, 'a'));
	CHECK(values.find(part)->reason == RunValues::RetainReason::step);
	CHECK(changed == std::vector<ValueName>{ part });
	const uint64_t before = values.version();
	values.store(part, bytes(6, 'b'), RunValues::RetainReason::step);
	CHECK(*values.find_bytes(part) == bytes(6, 'b'));
	CHECK(values.all().size() == 1);
	CHECK(changed == std::vector<ValueName>{ part });
	CHECK(values.version() == before + 1);
	values.store(head, bytes(4, 'c'), RunValues::RetainReason::on_demand);
	CHECK(values.find(head)->reason == RunValues::RetainReason::on_demand);
	CHECK(changed == (std::vector<ValueName>{ part, head }));
	CHECK(values.all().size() == 2);
	CHECK(values.total_bytes() == 10);
}

// drop_if asks for each value in name order, and lists the dropped ones as changes.
TEST(run_values_drop_if_lists_the_dropped_names_in_order)
{
	std::vector<ValueName> changed;
	RunValues values(changed);
	for (int32_t step = 3; step < 7; step++)
		values.store(stage_output_name(r1, 0, step), bytes(2, 'h'), RunValues::RetainReason::step);
	const ValueName head = partial_sum_name(r1, 0, head_allreduce, 4);
	values.store(head, bytes(5, 'c'), RunValues::RetainReason::on_demand);
	changed.clear();
	std::vector<ValueName> seen;
	values.drop_if([&](const ValueName &name, const RunValues::HeldValue &value) {
		seen.push_back(name);
		return value.reason == RunValues::RetainReason::step && name.step <= 4;
	});
	CHECK(seen.size() == 5);
	CHECK(std::is_sorted(seen.begin(), seen.end()));
	CHECK(changed == (std::vector<ValueName>{ stage_output_name(r1, 0, 3), stage_output_name(r1, 0, 4) }));
	CHECK(!values.find_bytes(stage_output_name(r1, 0, 3)));
	CHECK(!values.find_bytes(stage_output_name(r1, 0, 4)));
	CHECK(values.find_bytes(stage_output_name(r1, 0, 5)));
	CHECK(values.find_bytes(stage_output_name(r1, 0, 6)));
	CHECK(values.find_bytes(head));
	CHECK(values.total_bytes() == 2 * 2 + 5);
	values.drop_if([](const ValueName &, const RunValues::HeldValue &) { return true; });
	CHECK(values.all().empty());
	CHECK(values.total_bytes() == 0);
}
