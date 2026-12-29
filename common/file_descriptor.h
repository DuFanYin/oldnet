// A file, a socket or whatever else the kernel gives a number for, closed as its owner goes.
#pragma once
#include <unistd.h>

#include <utility>

namespace common {

class FileDescriptor {
public:
	FileDescriptor() = default;
	// Takes over what a system call returned. Below 0: the call failed, and there is nothing.
	explicit FileDescriptor(int number)
		: number_(number)
	{
	}
	FileDescriptor(FileDescriptor &&other) noexcept
		: number_(std::exchange(other.number_, -1))
	{
	}
	// The two swap: what this one had is closed when `other` goes.
	FileDescriptor &operator=(FileDescriptor &&other) noexcept
	{
		std::swap(number_, other.number_);
		return *this;
	}
	~FileDescriptor()
	{
		if (number_ >= 0)
			close(number_);
	}
	bool is_open() const { return number_ >= 0; }
	int number() const { return number_; }

private:
	int number_ = -1;
};

}  // namespace common
