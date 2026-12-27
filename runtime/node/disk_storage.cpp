#include "runtime/node/disk_storage.h"

#include "device/line.h"
#include "runtime/log.h"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <stdexcept>

#include "device/clock.h"
#include "runtime/net.h"

using namespace device;
using namespace protocol;

namespace runtime {

// bytes in 64 bits (FNV-1a): a log value's in its header, a mark's in its line
static uint64_t digest(const std::vector<char> &bytes)
{
	uint64_t hash = 14695981039346656037ull;
	for (const char c : bytes)
		hash = (hash ^ (unsigned char)c) * 1099511628211ull;
	return hash;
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

// Appended and synced, all of it or none (one cut short would hide what follows it): from where on it is (none: it
// could not be)
static std::optional<uint64_t> append_whole(
	const std::string &path, std::initializer_list<const std::vector<char> *> parts)
{
	const int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
	if (fd < 0)
		return std::nullopt;
	struct stat sb;
	if (fstat(fd, &sb) != 0) {
		close(fd);
		return std::nullopt;
	}
	const uint64_t at = (uint64_t)sb.st_size;
	bool ok = true;
	for (const std::vector<char> *part : parts) {
		const char *q = part->data();
		size_t left = part->size();
		while (ok && left) {
			const ssize_t w = write(fd, q, left);
			if (w < 0 && errno == EINTR)
				continue;
			ok = w > 0;
			if (ok) {
				q += w;
				left -= (size_t)w;
			}
		}
	}
	ok = ok && fdatasync(fd) == 0;
	posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
	close(fd);
	if (ok)
		return at;
	if (truncate(path.c_str(), (off_t)at) != 0)
		log_own(std::format("cannot cut {} short", path));
	return std::nullopt;
}

DiskStorage::DiskStorage(const std::string &run_dir, int id, const std::set<int> &first_stores,
	const std::set<int> &first_tables, SharedDevice &shared_)
	: shared(shared_)
{
	dir = run_dir + "/n" + std::to_string(id);
	mkdir(run_dir.c_str(), 0755);
	mkdir(dir.c_str(), 0755);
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
	// what it holds of the shards' weights and of the stages' tables: at its first start the layout's
	// (first_stores, first_tables); from then on what its files say: one emptied since has a stores file with no
	// shard in it and no tables file
	std::ifstream f(dir + "/stores");
	if (f) {
		int shard;
		while (f >> shard)
			stores.insert(shard);
		std::ifstream t(dir + "/tables");
		while (t >> shard)
			tables_.insert(shard);
	} else if (!set_stores(first_stores) || !set_tables(first_tables))
		throw std::runtime_error(std::format("cannot write {}/stores", dir));
	logs_read();
	marks_read();
}

// As a storage wiped: no log, no mark, no incarnation, no tables, and a stores file with no shard in it (one
// missing would be written anew as the layout's). The mark goes last: a start cut short empties again
bool DiskStorage::empty()
{
	if (DIR *d = opendir((dir + "/logs").c_str())) {
		while (dirent *e = readdir(d))
			if (strcmp(e->d_name, ".") != 0 && strcmp(e->d_name, "..") != 0)
				unlink((dir + "/logs/" + e->d_name).c_str());
		closedir(d);
	}
	for (const char *file : { "/requests", "/incarnation", "/tables" })
		unlink((dir + file).c_str());
	return set_stores({}) && unlink((dir + "/emptied").c_str()) == 0;
}

// The mark first, whole and synced: whatever becomes of the process from here, the next one empties the storage
void DiskStorage::wipe_and_restart()
{
	if (to_empty.exchange(true))
		return;
	// an event: its storage is to be emptied, and its process started again
	log_own(device::Line("restarts").put("emptied", 1).str());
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
	wipe_and_restart();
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
		if (sscanf(e->d_name, "%d_%u_%d%c", &log.request.requester, &log.request.number, &log.stage, &tail) !=
			3)
			continue;
		const std::string p = log_path(log);
		std::vector<char> data;
		if (!read_whole(p, data))
			continue;
		std::map<ValueName, Extent> &index = log_index[log];
		StoredLog found{ log, {} };
		size_t at = 0;
		while (at + log_header <= data.size()) {
			const char *h = data.data() + at;
			const uint32_t bytes = (uint32_t)get_le(h, 4);
			if (bytes > data.size() - at - log_header ||
				get_le(h + 16, 8) != digest(std::vector<char>(h + log_header, h + log_header + bytes)))
				break;
			ValueName name = make_name(log.request, (ValueKind)h[4], (uint8_t)h[5],
				(int32_t)get_le(h + 8, 4), (int32_t)get_le(h + 12, 4));
			name.slice = (int16_t)get_le(h + 6, 2);
			index[name] = Extent{ at + log_header, bytes };
			found.names.push_back(name);
			at += log_header + bytes;
		}
		if (at < data.size() && truncate(p.c_str(), (off_t)at) != 0)
			log_own(std::format("cannot cut {} short", p));
		logs_found.push_back(std::move(found));
	}
	closedir(d);
}

// Appended in its turn and synced, then in the index; a name written or being written is not written again
void DiskStorage::append_log(const LogId &log, const ValueName &name, std::shared_ptr<const std::vector<char>> bytes)
{
	std::lock_guard<std::mutex> g(wmu);
	if (const auto i = log_index.find(log);
		i != log_index.end() && i->second.count(name) && !log_dropping.count(log))
		return;
	if (const auto u = log_unwritten.find(log); u != log_unwritten.end() && u->second.count(name))
		return;
	const uint64_t id = ask(StorageTier::log, [this, log, name, bytes] {
		std::vector<char> h;
		put_le(h, bytes->size(), 4);
		h.push_back((char)name.kind);
		h.push_back((char)name.allreduce_number);
		put_le(h, (uint16_t)name.slice, 2);
		put_le(h, (uint32_t)name.stage_or_shard, 4);
		put_le(h, (uint32_t)name.step, 4);
		put_le(h, digest(*bytes), 8);
		const std::optional<uint64_t> at = append_whole(log_path(log), { &h, bytes.get() });
		if (!at)
			cannot_write(std::format("{} of log {} ({} bytes)", name.str(), log_path(log), bytes->size()));
		else {
			std::lock_guard<std::mutex> l(wmu);
			log_index[log][name] = Extent{ *at + log_header, (uint32_t)bytes->size() };
		}
		return std::pair<uint64_t, uint64_t>{ 1, log_header + bytes->size() };
	}, [this, log, name, bytes] {
		bool still = false;  // its log not dropped meanwhile
		{
			std::lock_guard<std::mutex> l(wmu);
			if (const auto u = log_unwritten.find(log);
				u != log_unwritten.end() && u->second.count(name) && u->second[name].first == bytes) {
				u->second.erase(name);
				if (u->second.empty())
					log_unwritten.erase(u);
				still = true;
			}
		}
		if (still && done.log_written)
			done.log_written(log, name);
	});
	log_unwritten[log][name] = { std::move(bytes), id };
}

// One not written yet is read from memory, at once; else in the storage's turn
void DiskStorage::read_log(const LogId &log, const ValueName &name, bool step)
{
	std::shared_ptr<const std::vector<char>> mem;
	{
		std::lock_guard<std::mutex> g(wmu);
		if (const auto u = log_unwritten.find(log); u != log_unwritten.end())
			if (const auto v = u->second.find(name); v != u->second.end())
				mem = v->second.first;
	}
	if (mem) {
		if (done.log_read)
			done.log_read(log, name, true, std::vector<char>(*mem));
		return;
	}
	auto data = std::make_shared<std::vector<char>>();
	auto ok = std::make_shared<bool>(false);
	ask(step ? StorageTier::step : StorageTier::others, [this, log, name, data, ok] {
		Extent x;
		{
			std::lock_guard<std::mutex> l(wmu);
			const auto i = log_dropping.count(log) ? log_index.end() : log_index.find(log);
			const auto e =
				i != log_index.end() ? i->second.find(name) : std::map<ValueName, Extent>::iterator{};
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
	}, [this, log, name, data, ok] {
		if (done.log_read)
			done.log_read(log, name, *ok, std::move(*data));
	});
}

// gone from the process at once (what waits to be written is not written); its file deleted in the storage's turn,
// after every value of it written before; one put meanwhile is written after that, into the file begun anew
void DiskStorage::drop_log(const LogId &log)
{
	{
		std::lock_guard<std::mutex> g(wmu);
		if (const auto u = log_unwritten.find(log); u != log_unwritten.end()) {
			for (const auto &[n, w] : u->second)
				shared.storage_cancel(w.second);
			log_unwritten.erase(u);
		}
		log_dropping[log]++;
	}
	ask(StorageTier::log, [this, log] {
		unlink(log_path(log).c_str());
		std::lock_guard<std::mutex> l(wmu);
		log_index.erase(log);
		if (--log_dropping[log] == 0)
			log_dropping.erase(log);
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

// ---- the requests' marks

static std::vector<char> mark_line(const RequestMark &mark)
{
	std::vector<char> bytes;
	for (const uint32_t v : { (uint32_t)mark.request.requester, mark.request.number,
		     (uint32_t)mark.first_token_step, (uint32_t)mark.n_gen })
		put_le(bytes, v, 4);
	put_le(bytes, digest(bytes), 4);
	return bytes;
}

// The file read through: from the first line not whole on (a write a kill cut short) it is cut off
void DiskStorage::marks_read()
{
	const std::string p = dir + "/requests";
	std::vector<char> data;
	if (access(p.c_str(), F_OK) != 0)
		return;
	if (!read_whole(p, data))
		throw std::runtime_error(std::format("cannot read {}", p));
	size_t at = 0;
	for (; at + request_mark_bytes <= data.size(); at += request_mark_bytes) {
		const char *l = data.data() + at;
		const RequestMark mark{ RequestId{ (int32_t)get_le(l, 4), (uint32_t)get_le(l + 4, 4) },
			(int32_t)get_le(l + 8, 4), (int32_t)get_le(l + 12, 4) };
		if (mark_line(mark) != std::vector<char>(l, l + request_mark_bytes))
			break;
		marks.restore(mark);
	}
	if (at < data.size() && truncate(p.c_str(), (off_t)at) != 0)
		log_own(std::format("cannot cut {} short", p));
	marks_found = marks.latest_marks();
}

// Appended in its turn and synced; or the file written again, whole or not at all, each requester's last alone
void DiskStorage::write_mark(const RequestMark &mark)
{
	ask(StorageTier::log, [this, mark] {
		const bool again = marks.should_compact();
		marks.put(mark);
		const std::string p = dir + "/requests";
		std::vector<char> lines;
		bool ok = false;
		if (again) {
			for (const RequestMark &mark : marks.latest_marks()) {
				const std::vector<char> l = mark_line(mark);
				lines.insert(lines.end(), l.begin(), l.end());
			}
			ok = write_whole(p, lines.data(), lines.size());
		} else {
			lines = mark_line(mark);
			ok = append_whole(p, { &lines }).has_value();
		}
		if (!ok)
			cannot_write(p);
		return std::pair<uint64_t, uint64_t>{ 1, lines.size() };
	}, [this, mark] {
		if (done.mark_written)
			done.mark_written(mark);
	});
}

bool DiskStorage::set_stores(const std::set<int> &s)
{
	{
		std::lock_guard<std::mutex> g(mu);
		stores = s;
	}
	std::string text;
	for (int shard : s)
		text += std::to_string(shard) + "\n";
	return write_whole(dir + "/stores", text.data(), text.size());
}

bool DiskStorage::set_tables(const std::set<int> &s)
{
	{
		std::lock_guard<std::mutex> g(mu);
		tables_ = s;
	}
	std::string text;
	for (int stage : s)
		text += std::to_string(stage) + "\n";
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
uint64_t DiskStorage::ask(
	StorageTier tier, std::function<std::pair<uint64_t, uint64_t>()> start, std::function<void()> done)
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
void DiskStorage::read_range(const ValueName &range, uint64_t, size_t bytes)
{
	ask(StorageTier::others, [bytes] { return std::pair<uint64_t, uint64_t>{ 1, bytes }; }, [this, range, bytes] {
		const bool ok = range.kind == ValueKind::weights ? holds(range.stage_or_shard)
								 : holds_tables(range.stage_or_shard);
		std::vector<char> data(
			ok ? bytes : 0, (char)(range.stage_or_shard * 31 + range.step + (int)range.kind));
		if (done.range_read)
			done.range_read(range, ok, std::move(data));
	});
}

// read of the model's files, which stand for the storage, a read a row
void DiskStorage::read_table_rows(
	uint32_t run_number, int stage, int32_t step, int token_count, std::vector<int32_t> &&tokens)
{
	struct Read {
		std::vector<int32_t> tokens;
		std::vector<char> data;
		bool ok = false;
	};
	auto r = std::make_shared<Read>();
	r->tokens = std::move(tokens);
	ask(StorageTier::step, [this, r, stage, token_count] {
		uint64_t rows = 0;
		r->ok = done.rows_of && done.rows_of(stage, token_count, r->tokens, r->data, rows);
		return std::pair<uint64_t, uint64_t>{ r->ok ? rows : 0, r->ok ? r->data.size() : 0 };
	}, [this, r, run_number, stage, step] {
		if (done.rows_read)
			done.rows_read(run_number, stage, step, r->ok, std::move(r->data));
	});
}

// its time taken, its bytes not kept (the model file has them)
void DiskStorage::write_range(const ValueName &range, uint64_t, std::vector<char> &&data)
{
	const uint64_t bytes = data.size();
	ask(StorageTier::write, [bytes] { return std::pair<uint64_t, uint64_t>{ 1, bytes }; }, [this, range] {
		if (done.range_written)
			done.range_written(range);
	});
}

// held from now on; the file that says so written in its turn
void DiskStorage::mark_object_stored(const ValueName &whole)
{
	const bool weights = whole.kind == ValueKind::weights;
	{
		std::lock_guard<std::mutex> g(mu);
		(weights ? stores : tables_).insert(whole.stage_or_shard);
	}
	ask(StorageTier::write, [this, weights, whole] {
		if (!(weights ? set_stores(shards()) : set_tables(tables())))
			cannot_write(std::format("{}/{} ({} stored)", dir, weights ? "stores" : "tables", whole.str()));
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

void DiskStorage::start(Done d) { done = std::move(d); }

DiskStorage::~DiskStorage() { shared.storage_forget(this); }

// An incarnation learnt from the other nodes (this storage was wiped): the next start goes on from it
void DiskStorage::raise_incarnation(uint32_t v)
{
	incarnation = v;
	ask(StorageTier::write, [this, v] {
		const std::string s = std::to_string(v) + "\n";
		if (!write_whole(dir + "/incarnation", s.data(), s.size()))
			cannot_write(dir + "/incarnation");
		return std::pair<uint64_t, uint64_t>{ 1, 0 };
	}, [] {});
}

}  // namespace runtime
