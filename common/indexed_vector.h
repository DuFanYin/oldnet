// A std::vector whose entries are numbered as the code numbers what it has an entry for: a node, a shard, a stage, each
// an int from 0. An entry is found by an int and the entries are counted in an int, where a std::vector takes and gives
// size_t, so that the code which uses one converts nothing. More entries than an int counts are a defect of the
// program: size() ends the process.
#pragma once
#include <cstddef>
#include <initializer_list>
#include <ranges>
#include <utility>
#include <vector>

#include "common/numbers.h"

namespace common {

template <class T> class IndexedVector {
public:
	using Entries = std::vector<T>;
	using value_type = T;
	using reference = Entries::reference;
	using const_reference = Entries::const_reference;
	using iterator = Entries::iterator;
	using const_iterator = Entries::const_iterator;

	IndexedVector() = default;
	explicit IndexedVector(int count)
		: entries_(to_size(count))
	{
	}
	IndexedVector(int count, const T &entry)
		: entries_(to_size(count), entry)
	{
	}
	IndexedVector(std::initializer_list<T> entries)
		: entries_(entries)
	{
	}
	explicit IndexedVector(Entries entries)
		: entries_(std::move(entries))
	{
	}

	int size() const { return narrow<int>(entries_.size()); }
	bool empty() const { return entries_.empty(); }
	// Whether it has an entry of this number.
	bool has(int number) const { return number >= 0 && number < size(); }
	reference operator[](int number) { return entries_[to_size(number)]; }
	const_reference operator[](int number) const { return entries_[to_size(number)]; }
	reference front() { return entries_.front(); }
	const_reference front() const { return entries_.front(); }
	reference back() { return entries_.back(); }
	const_reference back() const { return entries_.back(); }
	iterator begin() { return entries_.begin(); }
	const_iterator begin() const { return entries_.begin(); }
	iterator end() { return entries_.end(); }
	const_iterator end() const { return entries_.end(); }
	// The entries as the std::vector they are, for what takes one.
	const Entries &entries() const { return entries_; }

	void assign(int count, const T &entry) { entries_.assign(to_size(count), entry); }
	void resize(int count) { entries_.resize(to_size(count)); }
	void resize(int count, const T &entry) { entries_.resize(to_size(count), entry); }
	void clear() { entries_.clear(); }
	void push_back(const T &entry) { entries_.push_back(entry); }
	void push_back(T &&entry) { entries_.push_back(std::move(entry)); }
	template <class... Arguments> reference emplace_back(Arguments &&...arguments)
	{
		return entries_.emplace_back(std::forward<Arguments>(arguments)...);
	}
	// The entries of `range` after the last, numbered on from it.
	template <std::ranges::input_range Range> void append_range(Range &&range)
	{
		entries_.append_range(std::forward<Range>(range));
	}
	void pop_back() { entries_.pop_back(); }

	bool operator==(const IndexedVector &) const = default;

private:
	static constexpr size_t to_size(int number) { return static_cast<size_t>(number); }

	Entries entries_;
};

}  // namespace common
