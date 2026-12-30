// Tests of the rows of equally many entries (common/grid.h).
#include "common/grid.h"

#include <memory>
#include <utility>
#include <vector>

#include "tests/aborts.h"
#include "tests/check.h"

using namespace common;

TEST(grid_keeps_its_rows_one_after_another)
{
	Grid<int> grid(2, 3);
	CHECK(grid.rows() == 2 && grid.columns() == 3 && grid == Grid<int>({ 0, 0, 0, 0, 0, 0 }, 3));
	for (int row = 0; row < grid.rows(); row++)
		for (int column = 0; column < grid.columns(); column++)
			grid[row, column] = 10 * row + column;
	CHECK(grid == Grid<int>({ 0, 1, 2, 10, 11, 12 }, 3));
	// (A macro's argument ends at a comma outside parentheses: hence the ones around the entry.)
	const Grid<int> &read = grid;
	CHECK((read[1, 2]) == 12 && read.row(1).size() == 3 && read.row(1)[0] == 10 && read.entries()[3] == 10);
	grid.row(0)[1] = 7;
	grid.entries()[5] = 9;
	CHECK((grid[0, 1]) == 7 && (grid[1, 2]) == 9 && grid.entries().size() == 6);
	CHECK(Grid<int>(2, 3, 4) != grid && Grid<int>(1, 2, 4) == Grid<int>({ 4, 4 }, 2));
}

TEST(grid_takes_entries_that_are_whole_rows)
{
	const Grid<int> grid(std::vector<int>{ 1, 2, 3, 4, 5, 6 }, 2);
	CHECK(grid.rows() == 3 && grid.columns() == 2 && (grid[2, 0]) == 5);
	CHECK(grid == Grid<int>({ 1, 2, 3, 4, 5, 6 }, 2) && grid != Grid<int>({ 1, 2, 3, 4, 5, 6 }, 3));
	// one entry in braces is an entry, not a number of rows; none is no row
	const Grid<int> one({ 5 }, 1), none({}, 0);
	CHECK(one.rows() == 1 && (one[0, 0]) == 5 && none.rows() == 0 && none == Grid<int>());
	CHECK(tests::aborts([] { Grid<int>(std::vector<int>{ 1, 2, 3 }, 2); }));
	CHECK(tests::aborts([] { Grid<int>(std::vector<int>{ 1 }, 0); }));
}

TEST(grid_assigned_anew_keeps_its_room)
{
	Grid<int> grid(4, 5, 7);
	const int *const room = grid.entries().data();
	grid.assign(2, 3);
	CHECK(grid == Grid<int>({ 0, 0, 0, 0, 0, 0 }, 3));
	grid.clear();
	CHECK(grid.rows() == 0 && grid.columns() == 0 && grid.entries().empty() && grid == Grid<int>());
	grid.assign(4, 5, 1);
	CHECK((grid[3, 4]) == 1 && grid.entries().data() == room);
}

TEST(grid_of_rows_without_entries_has_its_rows)
{
	CHECK(Grid<float>().rows() == 0 && Grid<float>().columns() == 0);
	CHECK(Grid<float>(0, 5).rows() == 0 && Grid<float>(0, 5).columns() == 5);
	CHECK(Grid<float>(4, 0).rows() == 4 && Grid<float>(4, 0).entries().empty() && Grid<float>(4, 0).row(3).empty());
	CHECK(Grid<float>(4, 0) != Grid<float>());
	const int below = -1;
	CHECK(tests::aborts([&] { Grid<int>(below, 2); }));
	CHECK(tests::aborts([&] { Grid<int>(2, below); }));
}

TEST(grid_that_is_moved_from_has_no_rows)
{
	Grid<int> from(4, 3, 1);
	Grid<int> to = std::move(from);
	// NOLINTNEXTLINE(bugprone-use-after-move): what a grid is after the move is what is tested
	CHECK(to.rows() == 4 && (to[3, 2]) == 1 && from == Grid<int>());
	from = std::move(to);
	// NOLINTNEXTLINE(bugprone-use-after-move): as above
	CHECK(from.rows() == 4 && from.columns() == 3 && to.rows() == 0 && to.columns() == 0 && to.entries().empty());
}

TEST(grid_holds_entries_that_only_move)
{
	Grid<std::unique_ptr<int>> owned(2, 2);
	owned[1, 0] = std::make_unique<int>(3);
	CHECK(owned.rows() == 2 && !(owned[0, 0]) && *(owned[1, 0]) == 3);
}
