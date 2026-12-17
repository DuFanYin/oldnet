#include "runtime/node/disk_storage.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>

#include "base/clock.h"
#include "base/util.h"
#include "runtime/net.h"

using namespace base;
using namespace protocol;

namespace runtime {

// Whole or not at all: written to path.tmp, synced, renamed into place (the rename does not outlive
// the data); its pages then let go of (a page cache's pages are charged to the node's memory)
static bool write_whole(const std::string &path, const void *data, size_t n)
{
	const std::string tmp = path + ".tmp";
	const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (fd < 0)
		return false;
	const char *p = (const char *)data;
	bool ok = true;
	while (ok && n) {
		const ssize_t w = write(fd, p, n);
		if (w < 0 && errno == EINTR)
			continue;
		ok = w > 0;
		if (ok) {
			p += w;
			n -= (size_t)w;
		}
	}
	ok = ok && fdatasync(fd) == 0;
	if (ok)
		posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
	if (close(fd) != 0 || !ok || rename(tmp.c_str(), path.c_str()) != 0) {
		unlink(tmp.c_str());
		return false;
	}
	return true;
}

// a whole file in one read (its pages let go of after)
static bool read_whole(const std::string &path, std::vector<char> &data)
{
	const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return false;
	struct stat sb;
	bool ok = fstat(fd, &sb) == 0;
	if (ok)
		data.resize((size_t)sb.st_size);
	size_t at = 0;
	while (ok && at < data.size()) {
		const ssize_t r = read(fd, data.data() + at, data.size() - at);
		if (r < 0 && errno == EINTR)
			continue;
		ok = r > 0;
		if (ok)
			at += (size_t)r;
	}
	posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
	close(fd);
	return ok;
}

static bool is_tmp(const std::string &name)
{
	return name.size() > 4 && name.compare(name.size() - 4, 4, ".tmp") == 0;
}

DiskStorage::DiskStorage(const std::string &run_dir, int id, const std::set<int> &first_stores, StorageSpec storage_)
	: storage(storage_)
{
	dir = run_dir + "/n" + std::to_string(id);
	mkdir(run_dir.c_str(), 0755);
	mkdir(dir.c_str(), 0755);
	mkdir((dir + "/checkpoints").c_str(), 0755);
	{
		std::ifstream f(dir + "/incarnation");
		f >> incarnation;
	}
	incarnation++;
	const std::string s = std::to_string(incarnation) + "\n";
	if (!write_whole(dir + "/incarnation", s.data(), s.size()))
		die("cannot write %s/incarnation", dir.c_str());
	std::ifstream f(dir + "/stores");
	if (f) {
		int q;
		while (f >> q)
			stores.insert(q);
	} else
		set_stores(first_stores);
	// the checkpoints held, with when each was put there (on this host's clock: its age only matters); a
	// write that a kill cut short goes
	if (DIR *d = opendir((dir + "/checkpoints").c_str())) {
		const uint64_t now = now_ns();
		timespec wall;
		clock_gettime(CLOCK_REALTIME, &wall);
		const uint64_t wall_ns = (uint64_t)wall.tv_sec * 1000000000ULL + wall.tv_nsec;
		while (dirent *e = readdir(d)) {
			if (is_tmp(e->d_name)) {
				unlink((dir + "/checkpoints/" + e->d_name).c_str());
				continue;
			}
			unsigned c;
			int q, st;
			char tail;
			if (sscanf(e->d_name, "%u_%d_%d%c", &c, &q, &st, &tail) != 3)
				continue;
			struct stat sb;
			if (stat((dir + "/checkpoints/" + e->d_name).c_str(), &sb) != 0)
				continue;
			const uint64_t put = (uint64_t)sb.st_mtim.tv_sec * 1000000000ULL + sb.st_mtim.tv_nsec;
			const uint64_t age = device_span(wall_ns > put ? wall_ns - put : 0);	// the host's, as the device's
			held.push_back(StoredCheckpoint{ c, q, st, now > age ? now - age : 0 });
		}
		closedir(d);
	}
	writer = std::thread(&DiskStorage::write_loop, this);
}

void DiskStorage::set_stores(const std::set<int> &s)
{
	{
		std::lock_guard<std::mutex> g(mu);
		stores = s;
	}
	std::string text;
	for (int q : s)
		text += std::to_string(q) + "\n";
	if (!write_whole(dir + "/stores", text.data(), text.size()))
		die("cannot write %s/stores", dir.c_str());
}

std::set<int> DiskStorage::shards() const
{
	std::lock_guard<std::mutex> g(mu);
	return stores;
}

bool DiskStorage::holds(int shard) const
{
	std::lock_guard<std::mutex> g(mu);
	return stores.count(shard) > 0;
}

void DiskStorage::add_shard(int shard)
{
	std::set<int> s = shards();
	s.insert(shard);
	set_stores(s);
}

DiskStorage::~DiskStorage()
{
	{
		std::lock_guard<std::mutex> g(wmu);
		stop = true;
	}
	wcv.notify_all();
	if (writer.joinable())
		writer.join();
}

std::string DiskStorage::checkpoint_path(uint32_t req_id, int shard, int32_t step) const
{
	return dir + "/checkpoints/" + std::to_string(req_id) + "_" + std::to_string(shard) + "_" + std::to_string(step);
}

bool DiskStorage::checkpoint_put(uint32_t req_id, int shard, int32_t step, std::vector<char> &&data)
{
	auto d = std::make_shared<const std::vector<char>>(std::move(data));
	const std::string p = checkpoint_path(req_id, shard, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		const size_t others = unwritten_bytes - (it != unwritten.end() ? it->second.second->size() : 0);
		if (others > 0 && others + d->size() > max_unwritten)
			return false;
		const uint64_t id = ++next_id;
		unwritten[p] = { id, d };
		unwritten_bytes = others + d->size();
		ops.push_back(StorageOp{ id, p, d, req_id, shard, step });
	}
	wcv.notify_one();
	return true;
}

bool DiskStorage::checkpoint_room(size_t coming, size_t bytes) const
{
	std::lock_guard<std::mutex> g(wmu);
	const size_t before = unwritten_bytes + coming;
	return before == 0 || before + bytes <= max_unwritten;
}

void DiskStorage::checkpoint_read(uint32_t req_id, int shard, int32_t step)
{
	const std::string p = checkpoint_path(req_id, shard, step);
	std::shared_ptr<const std::vector<char>> mem;
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		if (it != unwritten.end())
			mem = it->second.second;
		else
			reads.push_back(StorageRead{ req_id, shard, step });
	}
	if (!mem) {
		wcv.notify_one();
		return;
	}
	if (read_done)		// not written yet: from memory
		read_done(req_id, shard, step, true, std::vector<char>(*mem));
}

void DiskStorage::at_rate(uint64_t t0, size_t bytes) const
{
	if (!storage.on())
		return;
	const uint64_t want = storage.ns(1, bytes), took = now_ns() - t0;
	if (want > took)
		sleep_ns(want - took);
}

// at_rate for a read, which the store's end cuts short (false then: the node that asked is ending)
bool DiskStorage::read_at_rate(uint64_t t0, size_t bytes)
{
	if (!storage.on())
		return true;
	const uint64_t want = storage.ns(1, bytes), took = now_ns() - t0;
	std::unique_lock<std::mutex> l(wmu);
	return !wcv.wait_for(l, std::chrono::nanoseconds(host_span(want > took ? want - took : 0)), [&] { return stop; });
}

// An incarnation learnt from the other nodes (this storage was wiped): the next start goes on from it
void DiskStorage::incarnation_kept(uint32_t v)
{
	incarnation = v;
	const std::string s = std::to_string(v) + "\n";
	if (!write_whole(dir + "/incarnation", s.data(), s.size()) && log)
		log("cannot write " + dir + "/incarnation");
}

void DiskStorage::checkpoint_drop(uint32_t req_id, int shard, int32_t step)
{
	const std::string p = checkpoint_path(req_id, shard, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		if (it != unwritten.end()) {
			unwritten_bytes -= it->second.second->size();
			unwritten.erase(it);
		}
		ops.push_back(StorageOp{ ++next_id, p, nullptr });
	}
	wcv.notify_one();
}

size_t DiskStorage::waiting() const
{
	std::lock_guard<std::mutex> g(wmu);
	return unwritten.size();
}

void DiskStorage::hold_writer(bool on)
{
	{
		std::lock_guard<std::mutex> g(wmu);
		held_ = on;
	}
	wcv.notify_all();
}

uint64_t DiskStorage::written() const
{
	std::lock_guard<std::mutex> g(wmu);
	return n_written;
}

void DiskStorage::flush()
{
	std::unique_lock<std::mutex> l(wmu);
	const uint64_t upto = next_id;
	done_cv.wait(l, [&] { return done_id >= upto; });
}

void DiskStorage::write_loop()
{
	for (;;) {
		StorageOp op;
		{
			std::unique_lock<std::mutex> l(wmu);
			wcv.wait(l, [&] { return stop || !reads.empty() || (!held_ && !ops.empty()); });
			if (!stop && !reads.empty()) {	// a read first: the node waits for it, not for the writes
				const StorageRead r = reads.front();
				reads.pop_front();
				l.unlock();
				std::vector<char> data;
				const uint64_t t = now_ns();
				const bool ok = read_whole(checkpoint_path(r.req_id, r.shard, r.step), data);
				if (ok && !read_at_rate(t, data.size()))
					continue;	// ended meanwhile: of no use now
				if (read_done)
					read_done(r.req_id, r.shard, r.step, ok, std::move(data));
				continue;
			}
			if (ops.empty())	// ended: the reads asked are of no use now
				return;
			op = std::move(ops.front());
			ops.pop_front();
			if (op.data) {
				auto it = unwritten.find(op.path);
				if (it == unwritten.end() || it->second.first != op.id) {	// dropped or put again
					done_id = op.id;
					done_cv.notify_all();
					continue;
				}
			}
		}
		if (!op.data) {
			unlink(op.path.c_str());
		} else {
			const uint64_t t = now_ns();
			const bool ok = write_whole(op.path, op.data->data(), op.data->size());
			const uint64_t ns = now_ns() - t;	// the write itself: the rate's wait is no slow storage
			if (ok)
				at_rate(t, op.data->size());
			size_t left;
			bool still = false;	// the one put: not dropped or put again meanwhile
			{
				std::lock_guard<std::mutex> g(wmu);
				auto it = unwritten.find(op.path);
				if (it != unwritten.end() && it->second.first == op.id) {
					unwritten_bytes -= it->second.second->size();
					unwritten.erase(it);
					still = true;
				}
				left = unwritten.size();
				n_written += ok;
			}
			if (ok && still && written_done)
				written_done(op.req_id, op.shard, op.step);
			const std::string name = op.path.substr(op.path.rfind('/') + 1);
			char buf[200];
			if (!ok)
				snprintf(buf, sizeof(buf), "checkpoint %s (%zu bytes) could not be written", name.c_str(), op.data->size());
			else if (ns >= SLOW_WRITE_NS)
				snprintf(buf, sizeof(buf), "checkpoint %s (%zu bytes) written in %.3f s, %zu waiting", name.c_str(),
					 op.data->size(), ns / 1e9, left);
			else
				buf[0] = 0;
			if (buf[0] && log)
				log(buf);
		}
		{
			std::lock_guard<std::mutex> g(wmu);
			done_id = op.id;
		}
		done_cv.notify_all();
	}
}

}	// namespace runtime
