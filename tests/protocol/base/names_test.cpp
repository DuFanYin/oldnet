// Tests of the names (protocol/base/names.h): how a request's name and a value's name are printed.
#include "protocol/base/names.h"
#include "tests/check.h"

using namespace protocol;

TEST(names_str)
{
	const RequestId r1{ 640, 7 };
	CHECK(r1.str() == "640/7" && RequestId{}.str() == "none");
	CHECK(part_name(r1, 3, 41, 12).str() == "A(3,41,12)" && slice_name(sum_name(r1, 1, 254, 4), 2).str() == "S(1,254,4)/2" &&
	      token_name(r1, 5).str() == "Y(5)" && weights_name(3, 8).str() == "W(3,8)");
	CHECK(request_name(r1).str() == "request" && handed_name(r1, 2, 9).str() == "H(2,9)" && rows_name(r1, 0, 3).str() == "R(0,3)" &&
	      tables_name(1, 4).str() == "T(1,4)");
}
