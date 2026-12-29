// Tests of the names of a storage's files (runtime/node/stored_files.h).
#include "runtime/node/stored_files.h"

#include <string>

#include "tests/check.h"

using namespace protocol;
using namespace runtime;

// A name is read back as what it was written of, and no other name is taken for one: one with a suffix is of a file
// that is not whole.
TEST(stored_files_have_names_that_say_what_they_hold)
{
	const RequestId request{ 224, 4'000'000'001 };  // a request's number may have its highest bit
	const LogId of_headers{ request, -1 }, of_stage{ request, 13 };
	CHECK(log_file_name(of_headers) == "224_4000000001_-1" && log_of_file("224_4000000001_-1") == of_headers);
	CHECK(log_of_file(log_file_name(of_stage)) == of_stage);
	const ValueName snapshot = snapshot_name(request, 31, 640, 0);
	const std::string name = snapshot_file_name(snapshot);
	CHECK(name == "224_4000000001_31_640" && snapshot_of_file(name) == snapshot);
	CHECK(snapshot_file_name(snapshot_name(request, 31, 640, 7)) == name);
	for (const char *suffix : { replacing_suffix, fetched_suffix, saving_suffix })
		CHECK(!snapshot_of_file(name + suffix));
	for (const char *other : { "", "224", "224_1", "224_1_", "224_1_x", "224_1_2_3", "224__2", "224_-1_2" })
		CHECK(!log_of_file(other), other);
}
