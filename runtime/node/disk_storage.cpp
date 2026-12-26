#include "runtime/node/disk_storage.h"

#include "runtime/log.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <format>
#include <fstream>
#include <stdexcept>

#include "device/clock.h"
#include "runtime/net.h"

using namespace device;
using namespace protocol;

namespace runtime {

// A checkpoint's bytes in 64 bits (FNV-1a), for its line in the log: the same name's are the same bytes on every node,
// and a run's report holds them against each other
static uint64_t digest(const std::vector<char> &d)
{
	uint64_t h = 14695981039346656037ull;
	for (const char c : d)
		h = (h ^ (unsigned char)c) * 1099511628211ull;
	return h;
}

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

DiskStorage::DiskStorage(const std::string &run_dir, int id, const std::set<int> &first_stores, const std::set<int> &first_tables, SharedDevice &shared_,
			 size_t max_unwritten_)
	: max_unwritten(max_unwritten_), shared(shared_)
{
	dir = run_dir + "/n" + std::to_string(id);
	mkdir(run_dir.c_str(), 0755);
	mkdir(dir.c_str(), 0755);
	mkdir((dir + "/checkpoints").c_str(), 0755);
	mkdir((dir + "/logs").c_str(), 0755);
	if (access((dir + "/emptied").c_str(), F_OK) == 0 && !empty())
		throw std::runtime_error(std::format("cannot empty {}", dir));
	{
		std::ifstream f(dir + "/incarnation");
		f >> incarnation;
	}
	incarnation++;
	const std::string s = std::to_string(incarnation) + "\n";
	if (!write_whole(dir + "/incarnation", s.data(), s.size()))
		throw std::runtime_error(std::format("cannot write {}/incarnation", dir));
	// what it holds of the shards' weights and of the stages' tables: at its first start the layout's (first_stores,
	// first_tables); from then on what its files say: one emptied since has a stores file with no shard in it and no
	// tables file
	std::ifstream f(dir + "/stores");
	if (f) {
		int q;
		while (f >> q)
			stores.insert(q);
		std::ifstream t(dir + "/tables");
		while (t >> q)
			tables_.insert(q);
	} else if (!set_stores(first_stores) || !set_tables(first_tables))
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
			CheckpointId c;
			char tail;
			if (sscanf(e->d_name, "%d_%u_%d_%u_%d_%d%c", &c.lane, &c.admission.epoch, &c.admission.request.requester,
				   &c.admission.request.number, &c.shard, &c.step, &tail) != 6)
				continue;
			struct stat sb;
			if (stat((dir + "/checkpoints/" + e->d_name).c_str(), &sb) != 0)
				continue;
			const uint64_t put = (uint64_t)sb.st_mtim.tv_sec * 1000000000ULL + sb.st_mtim.tv_nsec;
			const uint64_t age = device_span(wall_ns > put ? wall_ns - put : 0);	// the host's, as the device's
			held.push_back(StoredCheckpoint{ c, now > age ? now - age : 0 });
		}
		closedir(d);
	}
	logs_read();
}

// As a storage wiped: no checkpoint, no log, no incarnation, no tables, and a stores file with no shard in it (one
// missing would be written anew as the layout's). The mark goes last: a start cut short empties again
bool DiskStorage::empty()
{
	for (const char *sub : { "/checkpoints/", "/logs/" })
		if (DIR *d = opendir((dir + sub).c_str())) {
			while (dirent *e = readdir(d))
				if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0)
					unlink((dir + sub + e->d_name).c_str());
			closedir(d);
		}
	unlink((dir + "/incarnation").c_str());
	unlink((dir + "/tables").c_str());
	return set_stores({}) && unlink((dir + "/emptied").c_str()) == 0;
}

// The mark first, whole and synced: whatever becomes of the process from here, the next one empties the storage
void DiskStorage::restart_emptied()
{
	if (to_empty.exchange(true))
		return;
	log_own("its storage is to be emptied, and its process started again");
	if (!write_whole(dir + "/emptied", "", 0))
		throw std::runtime_error(std::format("cannot write {}/emptied", dir));
	if (done.restart)
		done.restart();
}

// What is said to be held and cannot be written is held nowhere: whatever else is in the storage, the node cannot say
// what of it is so
void DiskStorage::cannot_write(const std::string &what)
{
	log_own("cannot write " + what);
	restart_emptied();
}

// ---- the logs

// a log value's header in its file: its bytes' length, its name but the request (the file's), its bytes' digest
constexpr size_t log_header = 24;

static void put_le(std::vector<char> &out, uint64_t v, size_t n)
{
	for (size_t i = 0; i < n; i++)
		out.push_back((char)(v >> (8 * i)));
}

static uint64_t get_le(const char *p, size_t n)
{
	uint64_t v = 0;
	for (size_t i = 0; i < n; i++)
		v |= (uint64_t)(unsigned char)p[i] << (8 * i);
	return v;
}

std::string DiskStorage::log_path(const LogId &log) const
{
	return std::format("{}/logs/{}_{}_{}", dir, log.request.requester, log.request.number, log.stage);
}

// Each log file read through: its values whole, by name, where each is; from the first one not whole on (a write a
// kill cut short) the file is cut off
void DiskStorage::logs_read()
{
	DIR *d = opendir((dir + "/logs").c_str());
	if (!d)
		return;
	while (dirent *e = readdir(d)) {
		LogId log;
		char tail;
		if (sscanf(e->d_name, "%d_%u_%d%c", &log.request.requester, &log.request.number, &log.stage, &tail) != 3)
			continue;
		const std::string p = log_path(log);
		std::vector<char> data;
		if (!read_whole(p, data))
			continue;
		std::map<Name, Extent> &index = log_index[log];
		StoredLog found{ log, {} };
		size_t at = 0;
		while (at + log_header <= data.size()) {
			const char *h = data.data() + at;
			const uint32_t bytes = (uint32_t)get_le(h, 4);
			if (bytes > data.size() - at - log_header || get_le(h + 16, 8) != digest(std::vector<char>(h + log_header, h + log_header + bytes)))
				break;
			Name n = name_of(log.request, (Kind)h[4], (uint8_t)h[5], (int32_t)get_le(h + 8, 4), (int32_t)get_le(h + 12, 4));
			n.slice = (int16_t)get_le(h + 6, 2);
			index[n] = Extent{ at + log_header, bytes };
			found.names.push_back(n);
			at += log_header + bytes;
		}
		if (at < data.size() && truncate(p.c_str(), (off_t)at) != 0)
			log_own(std::format("cannot cut {} short", p));
		logs_found.push_back(std::move(found));
	}
	closedir(d);
}

// Appended in its turn and synced, then in the index; a name written or being written is not written again
void DiskStorage::log_put(const LogId &log, const Name &n, std::shared_ptr<const std::vector<char>> bytes)
{
	std::lock_guard<std::mutex> g(wmu);
	if (const auto i = log_index.find(log); i != log_index.end() && i->second.count(n))
		return;
	if (const auto u = log_unwritten.find(log); u != log_unwritten.end() && u->second.count(n))
		return;
	const uint64_t id = ask(StorageTier::write, [this, log, n, bytes, ok] {
	const uint64_t id = ask(StorageTier::log, [this, log, n, bytes] {
		std::vector<char> h;
		put_le(h, bytes->size(), 4);
		h.push_back((char)n.kind);
		h.push_back((char)n.round);
		put_le(h, (uint16_t)n.slice, 2);
		put_le(h, (uint32_t)n.at, 4);
		put_le(h, (uint32_t)n.step, 4);
		put_le(h, digest(*bytes), 8);
		const std::string p = log_path(log);
		const int fd = open(p.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
		struct stat sb;
		*ok = fd >= 0 && fstat(fd, &sb) == 0;
		const uint64_t at = *ok ? (uint64_t)sb.st_size : 0;
		const std::vector<char> *parts[] = { &h, bytes.get() };
		for (const std::vector<char> *part : parts) {
			const char *q = part->data();
			size_t left = part->size();
			while (*ok && left) {
				const ssize_t w = write(fd, q, left);
				if (w < 0 && errno == EINTR)
					continue;
				*ok = w > 0;
				if (*ok) {
					q += w;
					left -= (size_t)w;
				}
			}
		}
		*ok = *ok && fdatasync(fd) == 0;
		if (fd >= 0) {
			posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
			close(fd);
		}
		if (!at)
			cannot_write(std::format("{} of log {} ({} bytes)", n.str(), log_path(log), bytes->size()));
		else {
			std::lock_guard<std::mutex> l(wmu);
			log_index[log][n] = Extent{ at + log_header, (uint32_t)bytes->size() };
		} else if (fd >= 0 && truncate(p.c_str(), (off_t)at) != 0)	// none of it, or the next would follow a value not whole
			log_own(std::format("cannot cut {} short", p));
		return std::pair<uint64_t, uint64_t>{ 1, log_header + bytes->size() };
	}, [this, log, n, bytes] {
		bool still = false;	// its log not dropped meanwhile
		{
			std::lock_guard<std::mutex> l(wmu);
			if (const auto u = log_unwritten.find(log); u != log_unwritten.end() && u->second.count(n) && u->second[n].first == bytes) {
				u->second.erase(n);
				if (u->second.empty())
					log_unwritten.erase(u);
				still = true;
			}
		}
		if (still && done.log_written)
			done.log_written(log, n);
	});
	log_unwritten[log][n] = { std::move(bytes), id };
}

// One not written yet is read from memory, at once; else in the storage's turn
void DiskStorage::log_read(const LogId &log, const Name &n, bool step)
{
	std::shared_ptr<const std::vector<char>> mem;
	{
		std::lock_guard<std::mutex> g(wmu);
		if (const auto u = log_unwritten.find(log); u != log_unwritten.end())
			if (const auto v = u->second.find(n); v != u->second.end())
				mem = v->second.first;
	}
	if (mem) {
		if (done.log_read)
			done.log_read(log, n, true, std::vector<char>(*mem));
		return;
	}
	auto data = std::make_shared<std::vector<char>>();
	auto ok = std::make_shared<bool>(false);
	ask(step ? StorageTier::step : StorageTier::others, [this, log, n, data, ok] {
		Extent x;
		{
			std::lock_guard<std::mutex> l(wmu);
			const auto i = log_index.find(log);
			const auto e = i != log_index.end() ? i->second.find(n) : std::map<Name, Extent>::iterator{};
			*ok = i != log_index.end() && e != i->second.end();
			if (*ok)
				x = e->second;
		}
		const int fd = *ok ? open(log_path(log).c_str(), O_RDONLY | O_CLOEXEC) : -1;
		data->resize(fd >= 0 ? x.bytes : 0);
		size_t got = 0;
		while (fd >= 0 && got < data->size()) {
			const ssize_t r = pread(fd, data->data() + got, data->size() - got, (off_t)(x.at + got));
			if (r < 0 && errno == EINTR)
				continue;
			if (r <= 0)
				break;
			got += (size_t)r;
		}
		if (fd >= 0)
			close(fd);
		*ok = fd >= 0 && got == data->size();
		return std::pair<uint64_t, uint64_t>{ *ok ? 1 : 0, *ok ? data->size() : 0 };
	}, [this, log, n, data, ok] {
		if (done.log_read)
			done.log_read(log, n, *ok, std::move(*data));
	});
}

// gone from the process at once (what waits to be written is not written); its file deleted in the storage's turn,
// after every value of it written before
void DiskStorage::log_drop(const LogId &log)
{
	{
		std::lock_guard<std::mutex> g(wmu);
		if (const auto u = log_unwritten.find(log); u != log_unwritten.end()) {
			for (const auto &[n, w] : u->second)
				shared.storage_cancel(w.second);
			log_unwritten.erase(u);
		}
	}
	ask(StorageTier::write, [this, log] {
		unlink(log_path(log).c_str());
		std::lock_guard<std::mutex> l(wmu);
		log_index.erase(log);
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

// Appended in its turn and synced; or the file written again, whole or not at all, each requester's last alone
	ask(StorageTier::log, [this, mark] {
		bool ok = false;
			ok = write_whole(p, lines.data(), lines.size());
			ok = append_whole(p, { &lines }).has_value();
		if (!ok)
			cannot_write(p);
		return std::pair<uint64_t, uint64_t>{ 1, lines.size() };
	}, [this, mark] {
		if (done.mark_written)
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

bool DiskStorage::set_tables(const std::set<int> &s)
{
	{
		std::lock_guard<std::mutex> g(mu);
		tables_ = s;
	}
	std::string text;
	for (int g : s)
		text += std::to_string(g) + "\n";
	return write_whole(dir + "/tables", text.data(), text.size());
}

std::set<int> DiskStorage::shards() const
{
	std::lock_guard<std::mutex> g(mu);
	return stores;
}

std::set<int> DiskStorage::tables() const
{
	std::lock_guard<std::mutex> g(mu);
	return tables_;
}

bool DiskStorage::holds(int shard) const
{
	std::lock_guard<std::mutex> g(mu);
	return stores.count(shard) > 0;
}

bool DiskStorage::holds_tables(int stage) const
{
	std::lock_guard<std::mutex> g(mu);
	return tables_.count(stage) > 0;
}

// A request of its own in the device's storage's queue: start runs on the storage's thread when the request has the
// storage, and says how many reads or writes of how many bytes the device does for it (the host's own time in it is
// within the device's: its pieces start before it). done runs on that thread once the device has done it. Neither once
// the storage is to be emptied
uint64_t DiskStorage::ask(StorageTier tier, std::function<std::pair<uint64_t, uint64_t>()> start, std::function<void()> done)
{
	return shared.storage_ask(tier, device_ns(), [this, start = std::move(start)] {
		const auto [ops, bytes] = to_empty ? std::pair<uint64_t, uint64_t>{} : start();
		return shared.storage.ns(ops, bytes);
	}, [this, done = std::move(done)](uint64_t) {
		if (!to_empty)
			done();
	}, this);
}

// a range of a shard's weights or of a stage's tables: its bytes stand for theirs (the model file has them)
void DiskStorage::range_read(const Name &range, uint64_t, size_t bytes)
{
	ask(StorageTier::others, [bytes] { return std::pair<uint64_t, uint64_t>{ 1, bytes }; }, [this, range, bytes] {
		const bool ok = range.kind == Kind::weights ? holds(range.at) : holds_tables(range.at);
		std::vector<char> data(ok ? bytes : 0, (char)(range.at * 31 + range.step + (int)range.kind));
		if (done.range_read)
			done.range_read(range, ok, std::move(data));
	});
}

// read of the model's files, which stand for the storage, a read a row
void DiskStorage::rows_read(uint32_t run_no, int g, int32_t step, int T, std::vector<int32_t> &&tokens)
{
	struct Read {
		std::vector<int32_t> tokens;
		std::vector<char> data;
		bool ok = false;
	};
	auto r = std::make_shared<Read>();
	r->tokens = std::move(tokens);
	ask(StorageTier::step, [this, r, g, T] {
		uint64_t rows = 0;
		r->ok = done.rows_of && done.rows_of(g, T, r->tokens, r->data, rows);
		return std::pair<uint64_t, uint64_t>{ r->ok ? rows : 0, r->ok ? r->data.size() : 0 };
	}, [this, r, run_no, g, step] {
		if (done.rows_read)
			done.rows_read(run_no, g, step, r->ok, std::move(r->data));
	});
}

// its time taken, its bytes not kept (the model file has them)
void DiskStorage::range_write(const Name &range, uint64_t, std::vector<char> &&data)
{
	const uint64_t bytes = data.size();
	ask(StorageTier::write, [bytes] { return std::pair<uint64_t, uint64_t>{ 1, bytes }; }, [this, range] {
		if (done.range_written)
			done.range_written(range);
	});
}

// held from now on; the file that says so written in its turn
void DiskStorage::stored(const Name &whole)
{
	const bool weights = whole.kind == Kind::weights;
	{
		std::lock_guard<std::mutex> g(mu);
		(weights ? stores : tables_).insert(whole.at);
	}
	ask(StorageTier::write, [this, weights, whole] {
		if (!(weights ? set_stores(shards()) : set_tables(tables())))
			cannot_write(std::format("{}/{} ({} stored)", dir, weights ? "stores" : "tables", whole.str()));
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

void DiskStorage::start(Done d)
{
	done = std::move(d);
}

DiskStorage::~DiskStorage()
{
	shared.storage_forget(this);
}

std::string DiskStorage::checkpoint_path(const CheckpointId &c) const
{
	return std::format("{}/checkpoints/{}_{}_{}_{}_{}_{}", dir, c.lane, c.admission.epoch, c.admission.request.requester, c.admission.request.number, c.shard,
			   c.step);
}

bool DiskStorage::checkpoint_put(const CheckpointId &c, std::vector<char> &&data)
{
	auto d = std::make_shared<const std::vector<char>>(std::move(data));
	const std::string p = checkpoint_path(c);
	std::lock_guard<std::mutex> g(wmu);
	auto it = unwritten.find(p);
	const size_t others = unwritten_bytes - (it != unwritten.end() ? it->second.first->size() : 0);
	if (others > 0 && others + d->size() > max_unwritten)
		return false;
	if (it != unwritten.end())	// put again: the one before is not written
		shared.storage_cancel(it->second.second);
	struct Write {
		bool ok = false;
		uint64_t ns = 0, digest = 0;
	};
	auto w = std::make_shared<Write>();
	const uint64_t id = ask(StorageTier::write, [this, p, d, w] {
		const uint64_t t = device_ns();
		w->ok = write_whole(p, d->data(), d->size());
		w->ns = device_ns() - t;	// the write itself: the rate's wait is no slow storage
		w->digest = digest(*d);
		return std::pair<uint64_t, uint64_t>{ w->ok ? 1 : 0, w->ok ? d->size() : 0 };
	}, [this, p, d, w, c] {
		size_t left;
		bool still = false;	// the one put: not dropped or put again meanwhile
		{
			std::lock_guard<std::mutex> l(wmu);
			auto u = unwritten.find(p);
			if (u != unwritten.end() && u->second.first == d) {
				unwritten_bytes -= d->size();
				unwritten.erase(u);
				still = true;
			}
			left = unwritten.size();
		}
		if (w->ok && still && done.written)
			done.written(c);
		const std::string name = p.substr(p.rfind('/') + 1);
		if (!w->ok)
			log_own(std::format("checkpoint {} ({} bytes) could not be written", name, d->size()));
		else
			log_own(std::format("checkpoint {} ({} bytes, {:016x}) written in {:.3f} s, {} waiting", name, d->size(), w->digest, w->ns / 1e9,
					    left));
	});
	unwritten[p] = { d, id };
	unwritten_bytes = others + d->size();
	return true;
}

bool DiskStorage::checkpoint_room(size_t incoming, size_t bytes) const
{
	std::lock_guard<std::mutex> g(wmu);
	const size_t before = unwritten_bytes + incoming;
	return before == 0 || before + bytes <= max_unwritten;
}

// One not written yet is read from memory, at once; else in the storage's turn, a step's when this node starts from it,
// else another node's (one asked again to start from goes in that turn)
void DiskStorage::checkpoint_read(const CheckpointId &c, bool start)
{
	const std::string p = checkpoint_path(c);
	const StorageTier tier = start ? StorageTier::step : StorageTier::others;
	std::shared_ptr<const std::vector<char>> mem;
	{
		std::lock_guard<std::mutex> g(wmu);
		if (auto it = unwritten.find(p); it != unwritten.end())
			mem = it->second.first;
		else if (auto r = reading.find(p); r != reading.end()) {
			shared.storage_raise(r->second, tier);
			return;
		} else {
			auto data = std::make_shared<std::vector<char>>();
			auto ok = std::make_shared<bool>(false);
			reading[p] = ask(tier, [p, data, ok] {
				*ok = read_whole(p, *data);
				return std::pair<uint64_t, uint64_t>{ *ok ? 1 : 0, *ok ? data->size() : 0 };
			}, [this, p, data, ok, c] {
				{
					std::lock_guard<std::mutex> l(wmu);
					reading.erase(p);
				}
				if (done.read)
					done.read(c, *ok, std::move(*data));
			});
			return;
		}
	}
	if (done.read)		// not written yet: from memory
		done.read(c, true, std::vector<char>(*mem));
}

// An incarnation learnt from the other nodes (this storage was wiped): the next start goes on from it
void DiskStorage::incarnation_put(uint32_t v)
{
	incarnation = v;
	ask(StorageTier::write, [this, v] {
		const std::string s = std::to_string(v) + "\n";
		if (!write_whole(dir + "/incarnation", s.data(), s.size()))
			cannot_write(dir + "/incarnation");
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

void DiskStorage::checkpoint_drop(const CheckpointId &c)
{
	const std::string p = checkpoint_path(c);
	{
		std::lock_guard<std::mutex> g(wmu);
		auto it = unwritten.find(p);
		if (it != unwritten.end()) {
			unwritten_bytes -= it->second.first->size();
			shared.storage_cancel(it->second.second);
			unwritten.erase(it);
		}
	}
	ask(StorageTier::write, [p] {
		unlink(p.c_str());
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

}	// namespace runtime
