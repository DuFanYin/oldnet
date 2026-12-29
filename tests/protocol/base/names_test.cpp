// Tests of the names (protocol/base/names.h).
#include "protocol/base/names.h"
#include "tests/aborts.h"
#include "tests/check.h"

using namespace protocol;

TEST(names_are_printed_in_their_notation)
{
	const RequestId r1{ 640, 7 };
	CHECK(r1.str() == "640/7" && RequestId{}.str() == "none");
	CHECK(request_name(r1).str() == "request");
	CHECK(token_name(r1, 5).str() == "Y(5)");
	CHECK(stage_output_name(r1, 2, 9).str() == "H(2,9)");
	CHECK(partial_sum_name(r1, 3, 41, 12).str() == "A(3,41,12)");
	CHECK(slice_name(partial_sum_name(r1, 3, 41, 12), 0).str() == "A(3,41,12)/0");
	CHECK(sum_name(r1, 1, 254, 4).str() == "S(1,254,4)");
	CHECK(slice_name(sum_name(r1, 1, 254, 4), 2).str() == "S(1,254,4)/2");
	CHECK(weights_name(3, 8).str() == "W(3,8)");
	CHECK(table_rows_name(r1, 0, 3).str() == "R(0,3)");
	CHECK(tables_name(1, 4).str() == "T(1,4)");
}

// The order is by stage or shard, slice, all-reduce and kind, then by step, and by request last.
TEST(names_are_ordered_by_place_slice_allreduce_kind_step_and_request)
{
	const RequestId earlier{ 640, 7 }, later{ 641, 7 };
	CHECK(stage_output_name(later, 0, 1) < stage_output_name(earlier, 0, 2));
	CHECK(stage_output_name(earlier, 0, 1) < stage_output_name(later, 0, 1));
	CHECK(stage_output_name(earlier, 0, 9) < stage_output_name(earlier, 1, 0));
	CHECK(token_name(earlier, 9) < stage_output_name(earlier, 0, 0));
	CHECK(sum_name(earlier, 0, 1, 4) == sum_name(earlier, 0, 1, 4));
	CHECK(sum_name(earlier, 0, 1, 4) != sum_name(earlier, 0, 2, 4));
}

TEST(name_gives_its_stage_shard_or_range_only_if_its_kind_has_one)
{
	using tests::aborts;
	const RequestId request{ 320, 1 };
	CHECK(sum_name(request, 3, 0, 5).stage() == 3 && stage_output_name(request, 2, 5).stage() == 2 &&
		table_rows_name(request, 0, 5).stage() == 0 && tables_name(1, 4).stage() == 1);
	CHECK(partial_sum_name(request, 7, 0, 5).shard() == 7 && weights_name(7, 2).shard() == 7);
	CHECK(weights_name(7, 2).range() == 2 && tables_name(1, 4).range() == 4);
	CHECK(aborts([&] { (void)partial_sum_name(request, 7, 0, 5).stage(); }));
	CHECK(aborts([&] { (void)sum_name(request, 3, 0, 5).shard(); }));
	CHECK(aborts([&] { (void)token_name(request, 5).range(); }) &&
		aborts([&] { (void)request_name(request).stage(); }));
}
