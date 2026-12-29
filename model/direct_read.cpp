#include "model/direct_read.h"

#include <fcntl.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <format>
#include <stdexcept>
#include <system_error>

#include "common/numbers.h"

namespace model {

DirectFiles::DirectFiles(const std::vector<std::string> &paths, size_t buffer_bytes)
	: paths_(paths),
	  buffer_bytes_(buffer_bytes),
	  fds_(paths_.size(), -1),
	  is_direct_(paths_.size(), false)
{
	void *buffer = nullptr;
	if (int e = buffer_bytes ? posix_memalign(&buffer, alignment, buffer_bytes) : 0)
		throw std::system_error(e, std::generic_category(),
			std::format("cannot allocate {} bytes to read weights into", buffer_bytes));
	buffer_ = static_cast<char *>(buffer);
}

DirectFiles::~DirectFiles()
{
	for (int fd : fds_)
		if (fd >= 0)
			close(fd);
	free(buffer_);
}

const char *DirectFiles::read(int file, size_t offset, size_t n)
{
	int &fd = fds_[file];
	if (fd < 0) {
		fd = open(paths_[file].c_str(), O_RDONLY | O_DIRECT);
		is_direct_[file] = fd >= 0;
		if (fd < 0 && (fd = open(paths_[file].c_str(), O_RDONLY)) < 0)
			throw std::system_error(
				errno, std::generic_category(), std::format("cannot open {}", paths_[file]));
	}
	const size_t A = alignment, lo = offset / A * A, hi = (offset + n + A - 1) / A * A;
	if (hi - lo > buffer_bytes_)
		throw std::logic_error(std::format("a read of {} bytes into a buffer of {}", hi - lo, buffer_bytes_));
	char *p = buffer_;
	for (size_t done = 0; lo + done < offset + n;) {
		const ssize_t r = pread(fd, p + done, hi - lo - done, common::narrow<off_t>(lo + done));
		if (r < 0 && errno == EINVAL && is_direct_[file]) {  // not on this file system after all
			close(fd);
			if ((fd = open(paths_[file].c_str(), O_RDONLY)) < 0)
				throw std::system_error(
					errno, std::generic_category(), std::format("cannot open {}", paths_[file]));
			is_direct_[file] = false;
			continue;
		}
		if (r < 0)
			throw std::system_error(
				errno, std::generic_category(), std::format("cannot read {}", paths_[file]));
		if (r == 0)  // the file ends before the tensor's bytes
			throw std::runtime_error(std::format("cannot read {}", paths_[file]));
		done += static_cast<size_t>(r);
	}
	if (!is_direct_[file])
		posix_fadvise(fd, common::narrow<off_t>(offset), common::narrow<off_t>(n), POSIX_FADV_DONTNEED);
	return p + (offset - lo);
}

}  // namespace model
