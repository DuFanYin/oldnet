#include "runtime/node/disk_storage.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <filesystem>
#include <format>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>

#include "common/file_descriptor.h"
#include "common/hash.h"
#include "common/line.h"
#include "device/clock.h"
#include "runtime/log.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

// ---- files. The pages of what was read or written are let go of: the kernel counts them in the node's memory.

bool write_all(int file, std::span<const char> bytes)
{
	while (!bytes.empty()) {
		const ssize_t written = write(file, bytes.data(), bytes.size());
		if (written < 0 && errno == EINTR)
			continue;
		if (written <= 0)
			return false;
		bytes = bytes.subspan((size_t)written);
	}
	return true;
}

bool read_all(int file, uint64_t begin, std::span<char> bytes)
{
	while (!bytes.empty()) {
		const ssize_t got = pread(file, bytes.data(), bytes.size(), (off_t)begin);
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return false;
		begin += (uint64_t)got;
		bytes = bytes.subspan((size_t)got);
	}
	return true;
}

// Writes a file anew, whole or not at all: beside it, synced, and then renamed into its place. The file is closed by
// hand: if that fails, the file is not written.
bool replace_file(const std::string &path, std::span<const char> bytes)
{
	const std::string beside = path + ".tmp";
	const int file = open(beside.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
	if (file < 0)
		return false;
	const bool ok = write_all(file, bytes) && fdatasync(file) == 0;
	if (ok)
		posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED);
	if (close(file) != 0 || !ok || rename(beside.c_str(), path.c_str()) != 0) {
		unlink(beside.c_str());
		return false;
	}
	return true;
}

// Nothing if the file could not be read.
std::optional<std::vector<char>> read_file(const std::string &path)
{
	const common::FileDescriptor file(open(path.c_str(), O_RDONLY | O_CLOEXEC));
	if (!file.is_open())
		return std::nullopt;
	struct stat about;
	bool ok = fstat(file.number(), &about) == 0;
	std::vector<char> bytes(ok ? (size_t)about.st_size : 0);
	ok = ok && read_all(file.number(), 0, bytes);
	posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
	return ok ? std::optional(std::move(bytes)) : std::nullopt;
}

void truncate_file(const std::string &path, uint64_t bytes)
{
	if (truncate(path.c_str(), (off_t)bytes) != 0)
		log_own(std::format("cannot cut {} short", path));
}

// Appends the parts and syncs them: all of them or none, as one cut short would hide what is appended after it. Returns
// where they begin, or nothing if they could not be written.
std::optional<uint64_t> append_to_file(const std::string &path, std::initializer_list<std::span<const char>> parts)
{
	const common::FileDescriptor file(open(path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644));
	struct stat about;
	if (!file.is_open() || fstat(file.number(), &about) != 0)
		return std::nullopt;
	bool ok = true;
	for (const std::span<const char> part : parts)
		ok = ok && write_all(file.number(), part);
	ok = ok && fdatasync(file.number()) == 0;
	posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
	const uint64_t begin = (uint64_t)about.st_size;
	if (ok)
		return begin;
	truncate_file(path, begin);
	return std::nullopt;
}

// A file of whole numbers, a line each.
bool write_numbers(const std::string &path, const std::set<int> &numbers)
{
	std::string text;
	for (const int number : numbers)
		text += std::format("{}\n", number);
	return replace_file(path, text);
}

std::set<int> read_numbers(std::ifstream &file) { return { std::istream_iterator<int>(file), {} }; }

// ---- what the files hold

uint64_t digest(std::span<const char> bytes) { return common::fnv1a(bytes); }

// Little-endian numbers of so many bytes.
void put_number(std::vector<char> &out, uint64_t number, size_t bytes)
{
	for (size_t i = 0; i < bytes; i++)
		out.push_back((char)(number >> (8 * i)));
}

uint64_t number_at(const char *place, size_t bytes)
{
	uint64_t number = 0;
	for (size_t i = 0; i < bytes; i++)
		number |= (uint64_t)(unsigned char)place[i] << (8 * i);
	return number;
}

// What stands before a value's bytes in its log's file.
struct ValueHeader {
	static constexpr size_t size = 24;
	ValueName name;  // (its request is the log's, and is not in the file)
	uint32_t bytes = 0;
	uint64_t digest = 0;
};

std::vector<char> encode_value_header(const ValueHeader &header)
{
	std::vector<char> out;
	put_number(out, header.bytes, 4);
	out.push_back((char)header.name.kind);
	out.push_back((char)header.name.allreduce_number);
	put_number(out, (uint16_t)header.name.slice, 2);
	put_number(out, (uint32_t)header.name.stage_or_shard, 4);
	put_number(out, (uint32_t)header.name.step, 4);
	put_number(out, header.digest, 8);
	return out;
}

ValueHeader decode_value_header(const RequestId &request, const char *in)
{
	ValueHeader header;
	header.bytes = (uint32_t)number_at(in, 4);
	header.name = make_name(request, (ValueKind)in[4], (uint8_t)in[5], (int32_t)number_at(in + 8, 4),
		(int32_t)number_at(in + 12, 4));
	header.name.slice = (int16_t)number_at(in + 6, 2);
	header.digest = number_at(in + 16, 8);
	return header;
}

// A request's mark as its file has it.
std::vector<char> encode_mark(const RequestMark &mark)
{
	std::vector<char> out;
	for (const uint32_t number : { (uint32_t)mark.request.requester, mark.request.number,
		     (uint32_t)mark.first_token_step, (uint32_t)mark.n_gen })
		put_number(out, number, 4);
	put_number(out, digest(out), 4);
	return out;
}

// Nothing if it is not whole.
std::optional<RequestMark> decode_mark(std::span<const char> in)
{
	const RequestMark mark{ RequestId{ (int32_t)number_at(&in[0], 4), (uint32_t)number_at(&in[4], 4) },
		(int32_t)number_at(&in[8], 4), (int32_t)number_at(&in[12], 4) };
	return std::ranges::equal(encode_mark(mark), in) ? std::optional(mark) : std::nullopt;
}

}  // namespace

// ---------------------------------------------------------------- the process's start

DiskStorage::DiskStorage(const std::string &run_dir, int id, const std::set<int> &assigned_shards,
	const std::set<int> &assigned_tables, StorageThread &storage_thread)
	: dir_(std::format("{}/n{}", run_dir, id)),
	  storage_thread_(storage_thread)
{
	for (const std::string &dir : { run_dir, dir_, dir_ + "/logs", dir_ + "/snapshots" })
		mkdir(dir.c_str(), 0755);
	if (access((dir_ + "/emptied").c_str(), F_OK) == 0 && !wipe_files())
		throw std::runtime_error(std::format("cannot empty {}", dir_));
	incarnation_ = begin_incarnation();
	if (std::ifstream shards(dir_ + "/stores"); shards) {
		std::ifstream tables(dir_ + "/tables");  // (a wiped storage has none)
		stored_shards_ = read_numbers(shards);
		stored_tables_ = read_numbers(tables);
	} else {
		stored_shards_ = assigned_shards;
		stored_tables_ = assigned_tables;
		if (!write_numbers(dir_ + "/stores", assigned_shards) ||
			!write_numbers(dir_ + "/tables", assigned_tables))
			throw std::runtime_error(std::format("cannot write {}/stores", dir_));
	}
	load_log_index();
	load_marks();
	load_snapshots();
}

DiskStorage::~DiskStorage() { storage_thread_.finish_writes(); }

void DiskStorage::start(Hooks hooks) { hooks_ = std::move(hooks); }

// Leaves what a wiped storage leaves: no log, no mark, no incarnation and no tables. The file of the shards is there
// and names none, as a missing one would be written anew from the layout. The mark `emptied` goes last: if this is cut
// short, the next start does it again. False: it could not be done.
bool DiskStorage::wipe_files()
{
	std::error_code error;
	for (const auto &log : std::filesystem::directory_iterator(dir_ + "/logs", error))
		unlink(log.path().c_str());
	for (const auto &snapshot : std::filesystem::directory_iterator(dir_ + "/snapshots", error))
		unlink(snapshot.path().c_str());
	for (const char *name : { "/requests", "/incarnation", "/tables" })
		unlink((dir_ + name).c_str());
	return write_numbers(dir_ + "/stores", {}) && unlink((dir_ + "/emptied").c_str()) == 0;
}

uint32_t DiskStorage::begin_incarnation()
{
	const std::string path = dir_ + "/incarnation";
	uint32_t incarnation = 0;
	std::ifstream(path) >> incarnation;
	incarnation++;
	if (!replace_file(path, std::format("{}\n", incarnation)))
		throw std::runtime_error(std::format("cannot write {}", path));
	return incarnation;
}

std::string DiskStorage::log_path(const LogId &log) const
{
	return std::format("{}/logs/{}_{}_{}", dir_, log.request.requester, log.request.number, log.stage);
}

// Reads each log's file through, and finds where its values are. From the first one that is not whole on, the file is
// cut off.
void DiskStorage::load_log_index()
{
	std::error_code error;
	for (const auto &entry : std::filesystem::directory_iterator(dir_ + "/logs", error)) {
		LogId log;
		char rest;
		if (sscanf(entry.path().filename().c_str(), "%d_%u_%d%c", &log.request.requester, &log.request.number,
			    &log.stage, &rest) != 3)
			continue;
		const std::optional<std::vector<char>> file = read_file(log_path(log));
		if (!file)
			continue;
		std::map<ValueName, Extent> &index = log_index_[log];
		StoredLog found{ log, {} };
		size_t end = 0;  // of the last whole value
		while (end + ValueHeader::size <= file->size()) {
			const ValueHeader header = decode_value_header(log.request, file->data() + end);
			const std::span<const char> left = std::span(*file).subspan(end + ValueHeader::size);
			if (header.bytes > left.size() || header.digest != digest(left.first(header.bytes)))
				break;
			index[header.name] = Extent{ end + ValueHeader::size, header.bytes };
			found.names.push_back(header.name);
			end += ValueHeader::size + header.bytes;
		}
		if (end < file->size())
			truncate_file(log_path(log), end);
		found_logs_.push_back(std::move(found));
	}
}

// Reads the marks. From the first one that is not whole on, the file is cut off.
void DiskStorage::load_marks()
{
	const std::string path = dir_ + "/requests";
	if (access(path.c_str(), F_OK) != 0)
		return;
	const std::optional<std::vector<char>> file = read_file(path);
	if (!file)
		throw std::runtime_error(std::format("cannot read {}", path));
	size_t end = 0;  // of the last whole mark
	for (; end + request_mark_bytes <= file->size(); end += request_mark_bytes) {
		const std::optional<RequestMark> mark = decode_mark(std::span(*file).subspan(end, request_mark_bytes));
		if (!mark)
			break;
		marks_.restore(*mark);
	}
	if (end < file->size())
		truncate_file(path, end);
	found_marks_ = marks_.latest_marks();
}

// ---------------------------------------------------------------- jobs to the storage's thread

// Asks the storage's thread. start does the work on the host's files. The time this takes is part of the storage's.
// Once the storage is to be wiped, neither start nor done runs.
uint64_t DiskStorage::add_job(StorageTier tier, std::function<StorageWork()> start, std::function<void()> done)
{
	return storage_thread_.add_job(tier, device_ns(), [this, start = std::move(start)] {
		return is_to_be_wiped_ ? StorageWork{} : start();
	}, [this, done = std::move(done)](uint64_t) {
		if (!is_to_be_wiped_)
			done();
	});
}

// The mark comes first, whole and synced: whatever becomes of this process then, the next one wipes the storage.
void DiskStorage::wipe_and_restart()
{
	if (is_to_be_wiped_.exchange(true))
		return;
	log_own(common::Line("restarts").put("emptied", 1).str());  // an event
	if (!replace_file(dir_ + "/emptied", {}))
		throw std::runtime_error(std::format("cannot write {}/emptied", dir_));
	hooks_.restart();
}

// The node says that it holds this, and nothing holds it: so it cannot say what else of its storage is true.
void DiskStorage::on_write_failed(const std::string &what)
{
	log_own("cannot write " + what);
	wipe_and_restart();
}

void DiskStorage::raise_incarnation(uint32_t incarnation)
{
	incarnation_ = incarnation;
	add_job(StorageTier::write, [this, incarnation] {
		if (!replace_file(dir_ + "/incarnation", std::format("{}\n", incarnation)))
			on_write_failed(dir_ + "/incarnation");
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

// ---- weights and tables

std::set<int> DiskStorage::shards() const
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	return stored_shards_;
}

std::set<int> DiskStorage::tables() const
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	return stored_tables_;
}

bool DiskStorage::holds(int shard) const
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	return stored_shards_.count(shard) > 0;
}

bool DiskStorage::holds_tables(int tables_stage) const
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	return stored_tables_.count(tables_stage) > 0;
}

// ---- snapshots of KV caches

std::string DiskStorage::snapshot_path(const ValueName &snapshot) const
{
	return std::format("{}/snapshots/{}_{}_{}_{}", dir_, snapshot.request.requester, snapshot.request.number,
		snapshot.stage_or_shard, snapshot.step);
}

// What was being fetched or saved when the process went is not whole, and is removed.
void DiskStorage::load_snapshots()
{
	std::error_code error;
	for (const auto &entry : std::filesystem::directory_iterator(dir_ + "/snapshots", error)) {
		const std::string name = entry.path().filename().string();
		int32_t requester = 0, shard = 0, step = 0;
		uint32_t number = 0;
		char rest = 0;
		if (sscanf(name.c_str(), "%d_%u_%d_%d%c", &requester, &number, &shard, &step, &rest) != 4) {
			unlink(entry.path().c_str());
			continue;
		}
		found_snapshots_.push_back({ .snapshot = snapshot_name(RequestId{ requester, number }, shard, step, 0),
			.bytes = (uint64_t)entry.file_size(error) });
	}
}

void DiskStorage::drop_object(const ValueName &object)
{
	add_job(StorageTier::write, [this, object] {
		unlink(snapshot_path(object).c_str());
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

// Of weights and tables no range is in a file (write_range).
void DiskStorage::drop_written_ranges(const ValueName &object)
{
	if (!is_snapshot(object))
		return;
	add_job(StorageTier::write, [this, object] {
		unlink((snapshot_path(object) + ".part").c_str());
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

void DiskStorage::write_snapshot(
	const ValueName &snapshot, std::vector<char> &&state, uint64_t bytes, std::function<void()> done)
{
	const auto kept = std::make_shared<const std::vector<char>>(std::move(state));
	const auto is_written = std::make_shared<bool>(false);
	add_job(StorageTier::write, [this, snapshot, kept, bytes, is_written] {
		const std::string path = snapshot_path(snapshot), saving = path + ".saving";
		const planning::SavedStateLength state_bytes = kept->size();
		const common::FileDescriptor file(open(saving.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
		*is_written = file.is_open() &&
			write_all(file.number(), { (const char *)&state_bytes, sizeof state_bytes }) &&
			write_all(file.number(), *kept) && ftruncate(file.number(), (off_t)bytes) == 0 &&
			fdatasync(file.number()) == 0 && rename(saving.c_str(), path.c_str()) == 0;
		if (*is_written)
			posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
		else
			on_write_failed(std::format("{} ({} bytes)", path, bytes));
		return StorageWork{ .accesses = 1, .bytes = bytes };
	}, [is_written, done = std::move(done)] {
		if (*is_written)
			done();
	});
}

// The name and the file change together for whoever reads: a thread that is told where the file is finds it there.
common::FileDescriptor DiskStorage::open_snapshot(const ValueName &snapshot) const
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	const bool is_unnamed = unnamed_snapshots_.contains(stored_object_name(snapshot));
	const std::string path = snapshot_path(snapshot) + (is_unnamed ? ".part" : "");
	return common::FileDescriptor(open(path.c_str(), O_RDONLY | O_CLOEXEC));
}

std::optional<std::vector<char>> DiskStorage::read_snapshot(
	const ValueName &snapshot, const std::function<bool()> &still_wanted) const
{
	const uint64_t began_at = device_ns();
	const common::FileDescriptor file = open_snapshot(snapshot);
	struct stat about;
	planning::SavedStateLength state_bytes = 0;
	if (!file.is_open() || fstat(file.number(), &about) != 0 ||
		!read_all(file.number(), 0, { (char *)&state_bytes, sizeof state_bytes }) ||
		!fits_snapshot(state_bytes, (uint64_t)about.st_size))
		return std::nullopt;
	std::vector<char> state(state_bytes);
	const bool is_read = read_all(file.number(), sizeof state_bytes, state);
	posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
	const uint64_t now = device_ns();
	const std::optional<uint64_t> ended_at = storage_thread_.wait(StorageTier::others, now,
		StorageWork{ .accesses = 1, .bytes = (uint64_t)about.st_size, .spent_ns = now - began_at },
		still_wanted);
	return is_read && ended_at ? std::optional(std::move(state)) : std::nullopt;
}

void DiskStorage::read_snapshot_range(const ValueName &range, uint64_t offset, size_t bytes)
{
	const auto data = std::make_shared<std::vector<char>>(bytes);
	const auto is_read = std::make_shared<bool>(false);
	add_job(StorageTier::others, [this, range, offset, data, is_read] {
		const common::FileDescriptor file = open_snapshot(range);
		*is_read = file.is_open() && read_all(file.number(), offset, *data);
		if (*is_read)
			posix_fadvise(file.number(), (off_t)offset, (off_t)data->size(), POSIX_FADV_DONTNEED);
		return StorageWork{ .accesses = 1, .bytes = data->size() };
	}, [this, range, data, is_read] {
		hooks_.answer(RangeRead(range, *is_read, *is_read ? std::move(*data) : std::vector<char>{}));
	});
}

void DiskStorage::write_snapshot_range(const ValueName &range, uint64_t offset, std::vector<char> &&data, uint64_t pull)
{
	const auto kept = std::make_shared<const std::vector<char>>(std::move(data));
	add_job(StorageTier::write, [this, range, offset, kept] {
		const std::string part = snapshot_path(range) + ".part";
		const common::FileDescriptor file(open(part.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644));
		const bool is_written = file.is_open() &&
			pwrite(file.number(), kept->data(), kept->size(), (off_t)offset) == (ssize_t)kept->size();
		if (!is_written)
			on_write_failed(std::format("{} ({} bytes)", part, kept->size()));
		return StorageWork{ .accesses = 1, .bytes = kept->size() };
	}, [this, range, pull] { hooks_.answer(RangeWritten(range, pull)); });
}

// Synced before it gets its name: a file of that name is whole whenever the machine stops.
void DiskStorage::name_fetched_snapshot(const ValueName &snapshot)
{
	{
		const std::lock_guard<std::mutex> lock(stored_mutex_);
		unnamed_snapshots_.insert(snapshot);
	}
	add_job(StorageTier::write, [this, snapshot] {
		const std::string path = snapshot_path(snapshot), part = path + ".part";
		const common::FileDescriptor file(open(part.c_str(), O_WRONLY | O_CLOEXEC));
		bool is_named = file.is_open() && fdatasync(file.number()) == 0;
		if (is_named) {
			posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
			const std::lock_guard<std::mutex> lock(stored_mutex_);
			is_named = rename(part.c_str(), path.c_str()) == 0;
			unnamed_snapshots_.erase(snapshot);
		}
		if (!is_named)
			on_write_failed(std::format("{} (renamed)", path));
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

// The bytes given for weights and tables stand for the range's: they are the same for each read of it.
void DiskStorage::read_range(const ValueName &range, uint64_t offset, size_t bytes)
{
	if (is_snapshot(range))
		return read_snapshot_range(range, offset, bytes);
	add_job(StorageTier::others, [bytes] { return StorageWork{ .accesses = 1, .bytes = bytes }; },
		[this, range, bytes] {
		const bool ok = range.kind == ValueKind::weights ? holds(range.stage_or_shard)
								 : holds_tables(range.stage_or_shard);
		const char filler = (char)(range.stage_or_shard * 31 + range.step + (int)range.kind);
		hooks_.answer(RangeRead(range, ok, std::vector<char>(ok ? bytes : 0, filler)));
	});
}

void DiskStorage::write_range(const ValueName &range, uint64_t offset, std::vector<char> &&data, uint64_t pull)
{
	if (is_snapshot(range))
		return write_snapshot_range(range, offset, std::move(data), pull);
	const uint64_t bytes = data.size();
	add_job(StorageTier::write, [bytes] { return StorageWork{ .accesses = 1, .bytes = bytes }; },
		[this, range, pull] { hooks_.answer(RangeWritten(range, pull)); });
}

// The object is held from now on. The file that says so is written in its turn, with all that is held then.
void DiskStorage::record_object_stored(const ValueName &object)
{
	if (is_snapshot(object))
		return name_fetched_snapshot(object);
	const bool is_weights = object.kind == ValueKind::weights;
	{
		const std::lock_guard<std::mutex> lock(stored_mutex_);
		(is_weights ? stored_shards_ : stored_tables_).insert(object.stage_or_shard);
	}
	add_job(StorageTier::write, [this, is_weights, object] {
		const std::string path = dir_ + (is_weights ? "/stores" : "/tables");
		if (!write_numbers(path, is_weights ? shards() : tables()))
			on_write_failed(std::format("{} ({} stored)", path, object.str()));
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

void DiskStorage::read_table_rows(const ValueName &rows, int token_count, std::vector<int32_t> &&tokens)
{
	struct Read {
		std::vector<int32_t> tokens;
		std::optional<model::StoredRows> stored;
	};
	const auto read = std::make_shared<Read>();
	read->tokens = std::move(tokens);
	add_job(StorageTier::step, [this, read, stage = rows.stage(), token_count] {
		read->stored = hooks_.read_rows(stage, token_count, read->tokens);
		return read->stored
			? StorageWork{ .accesses = read->stored->row_count, .bytes = read->stored->bytes.size() }
			: StorageWork{};
	}, [this, read, rows] {
		const bool is_read = read->stored.has_value();
		hooks_.answer(RowsRead(rows, is_read, is_read ? std::move(read->stored->bytes) : std::vector<char>{}));
	});
}

// ---- the requests' logs

uint64_t DiskStorage::log_bytes() const
{
	const std::lock_guard<std::mutex> lock(logs_mutex_);
	uint64_t bytes = 0;
	for (const auto &[id, values] : log_index_)
		for (const auto &[name, extent] : values)
			bytes += extent.bytes;
	return bytes;
}

// Where a value that was written is. Nothing if it was not, or if its log was dropped. Under logs_mutex_.
std::optional<DiskStorage::Extent> DiskStorage::find_extent(const LogId &log, const ValueName &name) const
{
	const auto values = log_index_.find(log);
	if (values == log_index_.end() || dropping_.count(log))
		return std::nullopt;
	const auto value = values->second.find(name);
	return value != values->second.end() ? std::optional(value->second) : std::nullopt;
}

void DiskStorage::append_log(
	const LogId &log, const ValueName &name, std::shared_ptr<const std::vector<char>> bytes, StorageTier tier)
{
	const std::lock_guard<std::mutex> lock(logs_mutex_);
	const auto unwritten = unwritten_.find(log);
	if (find_extent(log, name) || (unwritten != unwritten_.end() && unwritten->second.count(name)))
		return;
	const uint64_t job = add_job(tier, [this, log, name, bytes] { return write_log_value(log, name, *bytes); },
		[this, log, name, bytes] {
		if (take_unwritten(log, name, bytes))
			hooks_.answer(LogWritten(log, name));
	});
	unwritten_[log][name] = { std::move(bytes), job };
}

StorageWork DiskStorage::write_log_value(const LogId &log, const ValueName &name, const std::vector<char> &bytes)
{
	const std::vector<char> header =
		encode_value_header({ .name = name, .bytes = (uint32_t)bytes.size(), .digest = digest(bytes) });
	if (const std::optional<uint64_t> begin = append_to_file(log_path(log), { header, bytes })) {
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		log_index_[log][name] = Extent{ *begin + header.size(), (uint32_t)bytes.size() };
	} else
		on_write_failed(std::format("{} of log {} ({} bytes)", name.str(), log_path(log), bytes.size()));
	return { .accesses = 1, .bytes = header.size() + bytes.size() };
}

// These bytes of the value are written. False: its log was dropped meanwhile (and may have been begun again, with other
// bytes of the same name), so nobody is told of them.
bool DiskStorage::take_unwritten(
	const LogId &log, const ValueName &name, const std::shared_ptr<const std::vector<char>> &bytes)
{
	const std::lock_guard<std::mutex> lock(logs_mutex_);
	const auto values = unwritten_.find(log);
	if (values == unwritten_.end())
		return false;
	const auto value = values->second.find(name);
	if (value == values->second.end() || value->second.bytes != bytes)
		return false;
	values->second.erase(value);
	if (values->second.empty())
		unwritten_.erase(values);
	return true;
}

// A value that is not written yet is given from memory, at once.
void DiskStorage::read_log(const LogId &log, const ValueName &name, bool step)
{
	std::shared_ptr<const std::vector<char>> in_memory;
	{
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		if (const auto values = unwritten_.find(log); values != unwritten_.end())
			if (const auto value = values->second.find(name); value != values->second.end())
				in_memory = value->second.bytes;
	}
	if (in_memory) {
		hooks_.answer(LogRead(log, name, true, std::vector<char>(*in_memory)));
		return;
	}
	const auto read = std::make_shared<std::optional<std::vector<char>>>();
	add_job(step ? StorageTier::step : StorageTier::others, [this, log, name, read] {
		*read = read_log_value(log, name);
		return *read ? StorageWork{ .accesses = 1, .bytes = (*read)->size() } : StorageWork{};
	}, [this, log, name, read] {
		const bool ok = read->has_value();
		hooks_.answer(LogRead(log, name, ok, ok ? std::move(**read) : std::vector<char>()));
	});
}

// Nothing if the storage does not hold the value, or if it could not be read.
std::optional<std::vector<char>> DiskStorage::read_log_value(const LogId &log, const ValueName &name) const
{
	std::optional<Extent> extent;
	{
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		extent = find_extent(log, name);
	}
	const common::FileDescriptor file(extent ? open(log_path(log).c_str(), O_RDONLY | O_CLOEXEC) : -1);
	if (!file.is_open())
		return std::nullopt;
	std::vector<char> bytes(extent->bytes);
	return read_all(file.number(), extent->begin, bytes) ? std::optional(std::move(bytes)) : std::nullopt;
}

// The log is gone from the process at once, and what waits to be written of it is not written. Its file is deleted in
// its turn, after every value of it that was written before. What is appended meanwhile is written after that, into a
// new file.
void DiskStorage::drop_log(const LogId &log)
{
	{
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		if (const auto values = unwritten_.find(log); values != unwritten_.end()) {
			for (const auto &[name, value] : values->second)
				storage_thread_.cancel(value.job);
			unwritten_.erase(values);
		}
		dropping_[log]++;
	}
	add_job(StorageTier::log, [this, log] {
		unlink(log_path(log).c_str());
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		log_index_.erase(log);
		if (--dropping_[log] == 0)
			dropping_.erase(log);
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

// ---- the requests' marks

// The mark is appended, or the file is written again with each requester's last mark alone.
void DiskStorage::write_mark(const RequestMark &mark)
{
	add_job(StorageTier::log, [this, mark] {
		const bool is_compacting = marks_.should_compact();
		marks_.put(mark);
		const std::string path = dir_ + "/requests";
		std::vector<char> lines;
		for (const RequestMark &written : is_compacting ? marks_.latest_marks() : std::vector{ mark }) {
			const std::vector<char> line = encode_mark(written);
			lines.insert(lines.end(), line.begin(), line.end());
		}
		if (!(is_compacting ? replace_file(path, lines) : append_to_file(path, { lines }).has_value()))
			on_write_failed(path);
		return StorageWork{ .accesses = 1, .bytes = lines.size() };
	}, [this, mark] { hooks_.answer(MarkWritten(mark)); });
}

}  // namespace runtime
