// Tests of the vector whose entries are found and counted by ints (common/indexed_vector.h).
#include "common/indexed_vector.h"

#include <numeric>
#include <string>
#include <type_traits>
#include <vector>

#include "tests/check.h"

using namespace common;

TEST(indexed_vector_finds_and_counts_its_entries_by_ints)
{
	IndexedVector<std::string> names(3);
	static_assert(std::is_same_v<decltype(names.size()), int>);
	CHECK_EQ(names.size(), 3);
	const int node = 2;
	names[node] = "c";
	names[0] = "a";
	CHECK(names.front() == "a" && names[1].empty() && names.back() == "c");
	const IndexedVector<std::string> &read = names;
	CHECK(read[node] == "c" && read.front() == "a" && read.back() == "c");
	CHECK(names.has(0) && names.has(2) && !names.has(3) && !names.has(-1));
}

TEST(indexed_vector_is_made_and_changed_as_a_vector)
{
	IndexedVector<int> counts(2, 7);
	CHECK(counts == (IndexedVector<int>{ 7, 7 }));
	counts.push_back(1);
	CHECK_EQ(counts.emplace_back(4), 4);
	CHECK_EQ(std::accumulate(counts.begin(), counts.end(), 0), 19);
	counts.resize(1);
	counts.resize(3, 5);
	CHECK(counts.entries() == (std::vector<int>{ 7, 5, 5 }));
	counts.assign(2, 0);
	CHECK(counts == IndexedVector<int>(std::vector<int>{ 0, 0 }) && !counts.empty());
	counts.clear();
	CHECK(counts.empty() && counts.size() == 0 && !counts.has(0) && counts == IndexedVector<int>());
}

TEST(indexed_vector_grows_by_a_range_and_loses_its_last)
{
	IndexedVector<int> numbers{ 1, 2 };
	numbers.append_range(IndexedVector<int>{ 3, 4 });
	numbers.append_range(std::vector<int>{ 5 });
	CHECK(numbers == (IndexedVector<int>{ 1, 2, 3, 4, 5 }) && numbers[4] == 5);
	numbers.pop_back();
	CHECK(numbers.size() == 4 && numbers.back() == 4 && !numbers.has(4));
}

TEST(indexed_vector_holds_flags)
{
	IndexedVector<bool> failed(3, false);
	failed[1] = true;
	const IndexedVector<bool> &read = failed;
	CHECK(!read[0] && read[1] && !read[2]);
	int set = 0;
	for (const bool is_set : failed)
		set += is_set;
	CHECK_EQ(set, 1);
}
