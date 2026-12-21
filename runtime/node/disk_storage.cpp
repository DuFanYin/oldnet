#include "runtime/node/disk_storage.h"

#include "runtime/log.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <format>
#include <fstream>
#include <stdexcept>

#include "device/clock.h"
#include "runtime/net.h"

using namespace device;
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

DiskStorage::DiskStorage(const std::string &run_dir, int id, const std::set<int> &first_stores, SharedDevice &shared_,
			 size_t max_unwritten_)
	: max_unwritten(max_unwritten_), shared(shared_)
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
		throw std::runtime_error(std::format("cannot write {}/incarnation", dir));
	std::ifstream f(dir + "/stores");
	if (f) {
		int q;
		while (f >> q)
			stores.insert(q);
	} else if (!set_stores(first_stores))
		throw std::runtime_error(std::format("cannot write {}/stores", dir));
	// the checkpoints held, with when each was put there (on this host's clock: its age only matters); a
	// write that a kill cut short goes
	if (DIR *d = opendir((dir + "/checkpoints").c_str())) {
		const uint64_t now = device_ns();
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

bool DiskStorage::set_stores(const std::set<int> &s)
{
	{
		std::lock_guard<std::mutex> g(mu);
		stores = s;
	}
	std::string text;
	for (int q : s)
		text += std::to_string(q) + "\n";
	return write_whole(dir + "/stores", text.data(), text.size());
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

void DiskStorage::shard_read(int shard, int range, uint64_t, size_t bytes)
{
	{
		std::lock_guard<std::mutex> g(wmu);
		StorageRead r;
		r.what = StorageRead::What::range;
		r.shard = shard;
		r.range = range;
		r.bytes = bytes;
		reads.push_back(std::move(r));
	}
	wcv.notify_one();
}

void DiskStorage::rows_read(uint32_t request_id, int g, int32_t step, int T, std::vector<int32_t> &&tokens)
{
	{
		std::lock_guard<std::mutex> l(wmu);
		StorageRead r;
		r.what = StorageRead::What::rows;
		r.request_id = request_id;
		r.shard = g;
		r.step = step;
		r.T = T;
		r.tokens = std::move(tokens);
		reads.push_back(std::move(r));
	}
	wcv.notify_one();
}

void DiskStorage::shard_write(int shard, int range, uint64_t, std::vector<char> &&data)
{
	{
		std::lock_guard<std::mutex> g(wmu);
		ops.push_back(StorageOp{ StorageOp::What::range, ++next_id, "", std::make_shared<const std::vector<char>>(std::move(data)), 0, shard, range });
	}
	wcv.notify_one();
}

void DiskStorage::shard_stored(int shard)
{
	{
		std::lock_guard<std::mutex> g(wmu);
		ops.push_back(StorageOp{ StorageOp::What::stored, ++next_id, "", nullptr, 0, shard });
	}
	wcv.notify_one();
}

void DiskStorage::start(Done d)
{
	done = std::move(d);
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

std::string DiskStorage::checkpoint_path(uint32_t request_id, int shard, int32_t step) const
{
	return dir + "/checkpoints/" + std::to_string(request_id) + "_" + std::to_string(shard) + "_" + std::to_string(step);
}

bool DiskStorage::checkpoint_put(uint32_t request_id, int shard, int32_t step, std::vector<char> &&data)
{
	auto d = std::make_shared<const std::vector<char>>(std::move(data));
	const std::string p = checkpoint_path(request_id, shard, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		const size_t others = unwritten_bytes - (it != unwritten.end() ? it->second.second->size() : 0);
		if (others > 0 && others + d->size() > max_unwritten)
			return false;
		const uint64_t id = ++next_id;
		unwritten[p] = { id, d };
		unwritten_bytes = others + d->size();
		ops.push_back(StorageOp{ StorageOp::What::checkpoint, id, p, d, request_id, shard, step });
	}
	wcv.notify_one();
	return true;
}

bool DiskStorage::checkpoint_room(size_t incoming, size_t bytes) const
{
	std::lock_guard<std::mutex> g(wmu);
	const size_t before = unwritten_bytes + incoming;
	return before == 0 || before + bytes <= max_unwritten;
}

void DiskStorage::checkpoint_read(uint32_t request_id, int shard, int32_t step)
{
	const std::string p = checkpoint_path(request_id, shard, step);
	std::shared_ptr<const std::vector<char>> mem;
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		if (it != unwritten.end())
			mem = it->second.second;
		else {
			StorageRead r;
			r.request_id = request_id;
			r.shard = shard;
			r.step = step;
			reads.push_back(std::move(r));
		}
	}
	if (!mem) {
		wcv.notify_one();
		return;
	}
	if (done.read)		// not written yet: from memory
		done.read(request_id, shard, step, true, std::vector<char>(*mem));
}

bool DiskStorage::until_or_end(uint64_t until)
{
	const uint64_t now = device_ns();
	std::unique_lock<std::mutex> l(wmu);
	return !wcv.wait_for(l, std::chrono::nanoseconds(host_span(until > now ? until - now : 0)), [&] { return stop; });
}

// An incarnation learnt from the other nodes (this storage was wiped): the next start goes on from it
void DiskStorage::incarnation_put(uint32_t v)
{
	incarnation = v;
	const std::string s = std::to_string(v) + "\n";
	if (!write_whole(dir + "/incarnation", s.data(), s.size()))
		log_own("cannot write " + dir + "/incarnation");
}

void DiskStorage::checkpoint_drop(uint32_t request_id, int shard, int32_t step)
{
	const std::string p = checkpoint_path(request_id, shard, step);
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		if (it != unwritten.end()) {
			unwritten_bytes -= it->second.second->size();
			unwritten.erase(it);
		}
		ops.push_back(StorageOp{ StorageOp::What::unlink, ++next_id, p, nullptr });
	}
	wcv.notify_one();
}

void DiskStorage::write_loop()
{
	for (;;) {
		StorageOp op;
		{
			std::unique_lock<std::mutex> l(wmu);
			wcv.wait(l, [&] { return stop || !reads.empty() || !ops.empty(); });
			if (!stop && !reads.empty()) {	// a read first: the node waits for it, not for the writes
				const StorageRead r = std::move(reads.front());
				reads.pop_front();
				l.unlock();
				if (r.what == StorageRead::What::rows) {	// read of the model's files, which stand for the storage, a read a row
					std::vector<char> data;
					uint64_t rows = 0;
					const uint64_t t = device_ns();
					const bool ok = done.rows_of && done.rows_of(r.shard, r.T, r.tokens, data, rows);
					if (ok && !shared.storage_wait(rows, data.size(), device_ns() - t, [this](uint64_t u) { return until_or_end(u); }))
						continue;
					if (done.rows_read)
						done.rows_read(r.request_id, r.shard, r.step, ok, std::move(data));
					continue;
				}
				if (r.what == StorageRead::What::range) {	// a shard's range: its bytes stand for the shard's (the model file has them)
					if (!shared.storage_wait(1, r.bytes, 0, [this](uint64_t u) { return until_or_end(u); }))
						continue;
					std::vector<char> data(r.bytes, (char)(r.shard * 31 + r.range));
					if (done.range_read)
						done.range_read(r.shard, r.range, true, std::move(data));
					continue;
				}
				std::vector<char> data;
				const uint64_t t = device_ns();
				const bool ok = read_whole(checkpoint_path(r.request_id, r.shard, r.step), data);
				if (ok && !shared.storage_wait(1, data.size(), device_ns() - t, [this](uint64_t u) { return until_or_end(u); }))
					continue;	// ended meanwhile: of no use now
				if (done.read)
					done.read(r.request_id, r.shard, r.step, ok, std::move(data));
				continue;
			}
			if (ops.empty())	// ended: the reads asked are of no use now
				return;
			op = std::move(ops.front());
			ops.pop_front();
			if (op.what == StorageOp::What::checkpoint) {
				auto it = unwritten.find(op.path);
				if (it == unwritten.end() || it->second.first != op.id)	// dropped or put again
					continue;
			}
		}
		if (op.what == StorageOp::What::unlink) {
			unlink(op.path.c_str());
		} else if (op.what == StorageOp::What::range) {	// its time taken, its bytes not kept (the model file has them)
			shared.storage_wait(1, op.data->size(), 0);
			if (done.range_written)
				done.range_written(op.shard, op.step);
		} else if (op.what == StorageOp::What::stored) {
			std::set<int> s = shards();
			s.insert(op.shard);
			if (!set_stores(s))
				log_own(std::format("cannot write {}/stores (shard {} stored)", dir, op.shard));
		} else {
			const uint64_t t = device_ns();
			const bool ok = write_whole(op.path, op.data->data(), op.data->size());
			const uint64_t ns = device_ns() - t;	// the write itself: the rate's wait is no slow storage
			if (ok)
				shared.storage_wait(1, op.data->size(), ns);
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
			}
			if (ok && still && done.written)
				done.written(op.request_id, op.shard, op.step);
			const std::string name = op.path.substr(op.path.rfind('/') + 1);
			std::string buf;
			if (!ok)
				buf = std::format("checkpoint {} ({} bytes) could not be written", name, op.data->size());
			else if (ns >= slow_write_ns)
				buf = std::format("checkpoint {} ({} bytes) written in {:.3f} s, {} waiting", name,
					 op.data->size(), ns / 1e9, left);
			if (!buf.empty())
				log_own(buf);
		}
	}
}

}	// namespace runtime
