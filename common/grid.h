// Rows of equally many entries, kept one row after another in one std::vector. An entry is found by the number of its
// row and its number in the row, both ints from 0: grid[row, column]. Where it is in the std::vector is reckoned here
// alone, in size_t, so that a large grid does not overflow an int. Rows of no entry are rows still: a grid of 4 rows
// and 0 columns has 4 rows. assign() and clear() copy an entry, so they are for entries that can be copied; row() and
// entries() are not for a Grid<bool>, whose std::vector keeps no bools to point at.
#pragma once
#include <cstddef>
#include <initializer_list>
#include <span>
#include <utility>
#include <vector>

#include "common/expect.h"
#include "common/numbers.h"

namespace common {

template <class T> class Grid {
public:
	using Entries = std::vector<T>;

	Grid() = default;
	Grid(int rows, int columns)
		: rows_(rows),
		  columns_(columns),
		  entries_(count(rows, columns))
	{
	}
	Grid(int rows, int columns, const T &entry)
		: rows_(rows),
		  columns_(columns),
		  entries_(count(rows, columns), entry)
	{
	}
	// Of entries that are there already, a row after another: whole rows of them.
	Grid(Entries entries, int columns)
		: rows_(whole_rows(entries.size(), columns)),
		  columns_(columns),
		  entries_(std::move(entries))
	{
	}
	Grid(std::initializer_list<T> entries, int columns)
		: Grid(Entries(entries), columns)
	{
	}
	Grid(const Grid &) = default;
	Grid &operator=(const Grid &) = default;
	// What is moved from is left without rows.
	Grid(Grid &&from) noexcept
		: rows_(std::exchange(from.rows_, 0)),
		  columns_(std::exchange(from.columns_, 0)),
		  entries_(std::move(from.entries_))
	{
		from.entries_.clear();
	}
	Grid &operator=(Grid &&from) noexcept
	{
		rows_ = std::exchange(from.rows_, 0);
		columns_ = std::exchange(from.columns_, 0);
		entries_ = std::move(from.entries_);
		from.entries_.clear();
		return *this;
	}

	// So many rows of so many entries, each `entry`. What it held is gone; the room it took is kept, so that a grid
	// that is filled again and again grows only once.
	void assign(int rows, int columns, const T &entry = T())
	{
		entries_.assign(count(rows, columns), entry);
		rows_ = rows;
		columns_ = columns;
	}
	void clear() { assign(0, 0); }

	int rows() const { return rows_; }
	int columns() const { return columns_; }
	Entries::reference operator[](int row, int column) { return entries_[place(row, column)]; }
	Entries::const_reference operator[](int row, int column) const { return entries_[place(row, column)]; }
	std::span<T> row(int row) { return { entries_.data() + place(row, 0), to_size(columns_) }; }
	std::span<const T> row(int row) const { return { entries_.data() + place(row, 0), to_size(columns_) }; }
	// All the entries, a row after another, for what reads or fills them so. How many there are stays as it is.
	std::span<T> entries() { return entries_; }
	std::span<const T> entries() const { return entries_; }

	bool operator==(const Grid &) const = default;

private:
	static constexpr size_t to_size(int number) { return static_cast<size_t>(number); }
	static size_t count(int rows, int columns)
	{
		expect(rows >= 0 && columns >= 0);
		return to_size(rows) * to_size(columns);
	}
	static int whole_rows(size_t entry_count, int columns)
	{
		expect(columns > 0 ? entry_count % to_size(columns) == 0 : columns == 0 && entry_count == 0);
		return columns > 0 ? narrow<int>(entry_count / to_size(columns)) : 0;
	}
	size_t place(int row, int column) const { return to_size(row) * to_size(columns_) + to_size(column); }

	int rows_ = 0, columns_ = 0;
	Entries entries_;
};

}  // namespace common
