// Tests of the names (protocol/base/names.h): how request ids and value names are printed and ordered.
#include "protocol/base/names.h"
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

// Names are ordered by kind and by stage or shard, then by step, and by request last.
TEST(names_are_ordered_by_kind_place_step_and_request)
{
	const RequestId earlier{ 640, 7 }, later{ 641, 7 };
	CHECK(stage_output_name(later, 0, 1) < stage_output_name(earlier, 0, 2));
	CHECK(stage_output_name(earlier, 0, 1) < stage_output_name(later, 0, 1));
	CHECK(stage_output_name(earlier, 0, 9) < stage_output_name(earlier, 1, 0));
	CHECK(token_name(earlier, 9) < stage_output_name(earlier, 0, 0));
	CHECK(sum_name(earlier, 0, 1, 4) == sum_name(earlier, 0, 1, 4));
	CHECK(sum_name(earlier, 0, 1, 4) != sum_name(earlier, 0, 2, 4));
}
