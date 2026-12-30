#include "runtime/node/disk_storage.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <concepts>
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
#include "common/find_in.h"
#include "common/hash.h"
#include "common/line.h"
#include "common/numbers.h"
#include "device/clock.h"
#include "runtime/log.h"
#include "runtime/node/stored_files.h"

using namespace device;
using namespace protocol;

namespace runtime {

namespace {

// ---- files. The pages of what was read or written are let go of: the kernel counts them in the node's memory.

off_t to_offset(uint64_t bytes) { return common::narrow<off_t>(bytes); }

bool write_all(int file, std::span<const char> bytes)
{
	while (!bytes.empty()) {
		const ssize_t written = write(file, bytes.data(), bytes.size());
		if (written < 0 && errno == EINTR)
			continue;
		if (written <= 0)
			return false;
		bytes = bytes.subspan(static_cast<size_t>(written));
	}
	return true;
}

bool read_all(int file, uint64_t begin, std::span<char> bytes)
{
	while (!bytes.empty()) {
		const ssize_t got = pread(file, bytes.data(), bytes.size(), to_offset(begin));
		if (got < 0 && errno == EINTR)
			continue;
		if (got <= 0)
			return false;
		begin += static_cast<uint64_t>(got);
		bytes = bytes.subspan(static_cast<size_t>(got));
	}
	return true;
}

// Gives a file that is written its name. It is synced before: a file of that name is whole whenever the machine stops.
bool sync_and_name(const common::FileDescriptor &file, const std::string &from, const std::string &name)
{
	if (fdatasync(file.number()) != 0)
		return false;
	posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
	return rename(from.c_str(), name.c_str()) == 0;
}

// Writes a file anew, whole or not at all: beside it, and then in its place.
bool replace_file(const std::string &path, std::span<const char> bytes)
{
	const std::string beside = path + replacing_suffix;
	const common::FileDescriptor file(open(beside.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
	if (file.is_open() && write_all(file.number(), bytes) && sync_and_name(file, beside, path))
		return true;
	unlink(beside.c_str());
	return false;
}

// Nothing if the file could not be read.
std::optional<std::vector<char>> read_file(const std::string &path)
{
	const common::FileDescriptor file(open(path.c_str(), O_RDONLY | O_CLOEXEC));
	if (!file.is_open())
		return std::nullopt;
	struct stat about;
	bool ok = fstat(file.number(), &about) == 0;
	std::vector<char> bytes(ok ? common::narrow<size_t>(about.st_size) : 0);
	ok = ok && read_all(file.number(), 0, bytes);
	posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
	return ok ? std::optional(std::move(bytes)) : std::nullopt;
}

void truncate_file(const std::string &path, uint64_t bytes)
{
	if (truncate(path.c_str(), to_offset(bytes)) != 0)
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
	const uint64_t begin = common::narrow<uint64_t>(about.st_size);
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

// A number's bytes, little-endian as the host is (protocol/base/names.h asserts it).
template <std::integral Number> void put_number(std::vector<char> &out, Number number)
{
	out.append_range(std::bit_cast<std::array<char, sizeof(Number)>>(number));
}

// The numbers at the front of `in`, which then begins after them.
template <std::integral Number> Number take_number(std::span<const char> &in)
{
	std::array<char, sizeof(Number)> bytes;
	std::ranges::copy(in.first(bytes.size()), bytes.begin());
	in = in.subspan(bytes.size());
	return std::bit_cast<Number>(bytes);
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
	put_number(out, header.bytes);
	put_number(out, std::to_underlying(header.name.kind));
	put_number(out, header.name.allreduce_number);
	put_number(out, header.name.slice);
	put_number(out, header.name.stage_or_shard);
	put_number(out, header.name.step);
	put_number(out, header.digest);
	return out;
}

ValueHeader decode_value_header(const RequestId &request, std::span<const char> in)
{
	ValueHeader header;
	header.name.request = request;
	header.bytes = take_number<uint32_t>(in);
	header.name.kind = static_cast<ValueKind>(take_number<uint8_t>(in));
	header.name.allreduce_number = take_number<uint8_t>(in);
	header.name.slice = take_number<int16_t>(in);
	header.name.stage_or_shard = take_number<int32_t>(in);
	header.name.step = take_number<int32_t>(in);
	header.digest = take_number<uint64_t>(in);
	return header;
}

// A request's mark as its file has it.
std::vector<char> encode_mark(const RequestMark &mark)
{
	std::vector<char> out;
	put_number(out, mark.request.requester);
	put_number(out, mark.request.number);
	put_number(out, mark.first_token_step);
	put_number(out, mark.n_gen);
	put_number(out, static_cast<uint32_t>(digest(out)));  // its lower half
	return out;
}

// Nothing if it is not whole.
std::optional<RequestMark> decode_mark(std::span<const char> bytes)
{
	std::span<const char> in = bytes;
	RequestMark mark;
	mark.request.requester = take_number<int32_t>(in);
	mark.request.number = take_number<uint32_t>(in);
	mark.first_token_step = take_number<int32_t>(in);
	mark.n_gen = take_number<int32_t>(in);
	return std::ranges::equal(encode_mark(mark), bytes) ? std::optional(mark) : std::nullopt;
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
	return std::format("{}/logs/{}", dir_, log_file_name(log));
}

// Reads each log's file through, and finds where its values are. From the first one that is not whole on, the file is
// cut off.
void DiskStorage::load_log_index()
{
	std::error_code error;
	for (const auto &entry : std::filesystem::directory_iterator(dir_ + "/logs", error)) {
		const std::optional<LogId> log = log_of_file(entry.path().filename().string());
		const std::optional<std::vector<char>> file = log ? read_file(log_path(*log)) : std::nullopt;
		if (!file)
			continue;
		std::map<ValueName, Extent> &index = log_index_[*log];
		StoredLog found{ *log, {} };
		size_t end = 0;  // of the last whole value
		while (end + ValueHeader::size <= file->size()) {
			const std::span<const char> left = std::span(*file).subspan(end);
			const ValueHeader header = decode_value_header(log->request, left);
			const std::span<const char> after = left.subspan(ValueHeader::size);
			if (header.bytes > after.size() || header.digest != digest(after.first(header.bytes)))
				break;
			index[header.name] = Extent{ end + ValueHeader::size, header.bytes };
			found.names.push_back(header.name);
			end += ValueHeader::size + header.bytes;
		}
		if (end < file->size())
			truncate_file(log_path(*log), end);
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
uint64_t DiskStorage::add_job(StorageAccess access, Priority priority, std::function<StorageWork()> start,
	std::function<void()> done, int32_t step)
{
	return storage_thread_.add_job(access, priority, device_ns(), [this, start = std::move(start)] {
		return is_to_be_wiped_ ? StorageWork{} : start();
	}, [this, done = std::move(done)](uint64_t) {
		if (!is_to_be_wiped_)
			done();
	}, step);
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
	add_job(StorageAccess::write, Priority::extra_copy, [this, incarnation] {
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
	return stored_shards_.contains(shard);
}

bool DiskStorage::holds_tables(int tables_stage) const
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	return stored_tables_.contains(tables_stage);
}

// ---- snapshots of KV caches

std::string DiskStorage::snapshot_path(const ValueName &snapshot) const
{
	return std::format("{}/snapshots/{}", dir_, snapshot_file_name(snapshot));
}

// What was being fetched or saved when the process went is not whole, and is removed.
void DiskStorage::load_snapshots()
{
	std::error_code error;
	for (const auto &entry : std::filesystem::directory_iterator(dir_ + "/snapshots", error)) {
		if (const std::optional<ValueName> snapshot = snapshot_of_file(entry.path().filename().string()))
			found_snapshots_.push_back({ .snapshot = *snapshot, .bytes = entry.file_size(error) });
		else
			unlink(entry.path().c_str());
	}
}

void DiskStorage::drop_object(const ValueName &object)
{
	add_job(StorageAccess::write, Priority::extra_copy, [this, object] {
		unlink(snapshot_path(object).c_str());
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

// Of weights and tables no range is in a file (write_range). The file goes before the ranges of a later pull of the
// object are written, whatever the priority of that pull.
void DiskStorage::drop_written_ranges(const ValueName &object)
{
	{
		const std::lock_guard<std::mutex> lock(stored_mutex_);
		std::erase_if(unwritten_ranges_, [&](const auto &entry) {
			const auto &[range, pull] = entry.first;
			if (stored_object_name(range) != object)
				return false;
			storage_thread_.cancel(entry.second);
			hooks_.answer(RangeWritten(range, pull));
			return true;
		});
	}
	if (!is_snapshot(object))
		return;
	add_job(StorageAccess::write, Priority::background, [this, object] {
		unlink((snapshot_path(object) + fetched_suffix).c_str());
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

void DiskStorage::write_snapshot(
	const ValueName &snapshot, std::vector<char> &&state, uint64_t bytes, std::function<void()> done)
{
	const SharedBytes kept = share(std::move(state));
	const auto is_written = std::make_shared<bool>(false);
	add_job(StorageAccess::write, Priority::extra_copy, [this, snapshot, kept, bytes, is_written] {
		const std::string path = snapshot_path(snapshot), saving = path + saving_suffix;
		const planning::SavedStateLength state_bytes = kept->size();
		const common::FileDescriptor file(open(saving.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
		*is_written = file.is_open() &&
			write_all(file.number(), std::bit_cast<std::array<char, sizeof(state_bytes)>>(state_bytes)) &&
			write_all(file.number(), *kept) && ftruncate(file.number(), to_offset(bytes)) == 0 &&
			sync_and_name(file, saving, path);
		if (!*is_written)
			on_write_failed(std::format("{} ({} bytes)", path, bytes));
		return StorageWork{ .accesses = 1, .bytes = bytes };
	}, [is_written, done = std::move(done)] {
		if (*is_written)
			done();
	});
}

// A fetched snapshot whose file waits for its name may get it at any moment: a file that has gone from the one name has
// the other.
common::FileDescriptor DiskStorage::open_snapshot(const ValueName &snapshot) const
{
	const std::string path = snapshot_path(snapshot);
	common::FileDescriptor file;
	if (const std::lock_guard<std::mutex> lock(stored_mutex_);
		unnamed_snapshots_.contains(stored_object_name(snapshot)))
		file = common::FileDescriptor(open((path + fetched_suffix).c_str(), O_RDONLY | O_CLOEXEC));
	if (!file.is_open())
		file = common::FileDescriptor(open(path.c_str(), O_RDONLY | O_CLOEXEC));
	return file;
}

std::optional<std::vector<char>> DiskStorage::read_snapshot(
	const ValueName &snapshot, const std::function<bool()> &still_wanted) const
{
	const uint64_t began_at = device_ns();
	const common::FileDescriptor file = open_snapshot(snapshot);
	struct stat about;
	std::array<char, sizeof(planning::SavedStateLength)> length;
	if (!file.is_open() || fstat(file.number(), &about) != 0 || !read_all(file.number(), 0, length))
		return std::nullopt;
	const planning::SavedStateLength state_bytes = std::bit_cast<planning::SavedStateLength>(length);
	const uint64_t bytes = common::narrow<uint64_t>(about.st_size);
	if (!fits_snapshot(state_bytes, bytes))
		return std::nullopt;
	std::vector<char> state(state_bytes);
	const bool is_read = read_all(file.number(), length.size(), state);
	posix_fadvise(file.number(), 0, 0, POSIX_FADV_DONTNEED);
	const uint64_t now = device_ns();
	const std::optional<uint64_t> ended_at = storage_thread_.wait(Priority::background, now,
		StorageWork{ .accesses = 1, .bytes = bytes, .spent_ns = now - began_at }, still_wanted);
	return is_read && ended_at ? std::optional(std::move(state)) : std::nullopt;
}

void DiskStorage::read_snapshot_range(const ValueName &range, uint64_t offset, size_t bytes, Priority priority)
{
	const auto data = std::make_shared<std::vector<char>>(bytes);
	const auto is_read = std::make_shared<bool>(false);
	add_job(StorageAccess::read, priority, [this, range, offset, data, is_read] {
		const common::FileDescriptor file = open_snapshot(range);
		*is_read = file.is_open() && read_all(file.number(), offset, *data);
		if (*is_read)
			posix_fadvise(file.number(), to_offset(offset), to_offset(data->size()), POSIX_FADV_DONTNEED);
		return StorageWork{ .accesses = 1, .bytes = data->size() };
	}, [this, range, data, is_read] {
		hooks_.answer(RangeRead(range, *is_read, *is_read ? std::move(*data) : std::vector<char>{}));
	});
}

std::function<StorageWork()> DiskStorage::snapshot_range_write(
	const ValueName &range, uint64_t offset, std::vector<char> &&data)
{
	const SharedBytes kept = share(std::move(data));
	return [this, range, offset, kept] {
		const std::string part = snapshot_path(range) + fetched_suffix;
		const common::FileDescriptor file(open(part.c_str(), O_WRONLY | O_CREAT | O_CLOEXEC, 0644));
		const bool is_written = file.is_open() &&
			std::cmp_equal(
				pwrite(file.number(), kept->data(), kept->size(), to_offset(offset)), kept->size());
		if (!is_written)
			on_write_failed(std::format("{} ({} bytes)", part, kept->size()));
		return StorageWork{ .accesses = 1, .bytes = kept->size() };
	};
}

void DiskStorage::name_fetched_snapshot(const ValueName &snapshot)
{
	{
		const std::lock_guard<std::mutex> lock(stored_mutex_);
		unnamed_snapshots_.insert(snapshot);
	}
	add_job(StorageAccess::write, Priority::background, [this, snapshot] {
		const std::string path = snapshot_path(snapshot), part = path + fetched_suffix;
		const common::FileDescriptor file(open(part.c_str(), O_WRONLY | O_CLOEXEC));
		if (!file.is_open() || !sync_and_name(file, part, path))
			on_write_failed(std::format("{} (renamed)", path));
		const std::lock_guard<std::mutex> lock(stored_mutex_);
		unnamed_snapshots_.erase(snapshot);
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

// The bytes given for weights and tables stand for the range's: they are the same for each read of it.
void DiskStorage::read_range(const ValueName &range, uint64_t offset, size_t bytes, Priority priority)
{
	if (is_snapshot(range))
		return read_snapshot_range(range, offset, bytes, priority);
	add_job(StorageAccess::read, priority, [bytes] { return StorageWork{ .accesses = 1, .bytes = bytes }; },
		[this, range, bytes] {
		const bool ok = range.kind == ValueKind::weights ? holds(range.stage_or_shard)
								 : holds_tables(range.stage_or_shard);
		const char filler =
			static_cast<char>(range.stage_or_shard * 31 + range.step + std::to_underlying(range.kind));
		hooks_.answer(RangeRead(range, ok, std::vector<char>(ok ? bytes : 0, filler)));
	});
}

void DiskStorage::write_range(
	const ValueName &range, uint64_t offset, std::vector<char> &&data, uint64_t pull, Priority priority)
{
	std::function<StorageWork()> write = [bytes = data.size()] {
		return StorageWork{ .accesses = 1, .bytes = bytes };
	};
	if (is_snapshot(range))
		write = snapshot_range_write(range, offset, std::move(data));
	const RangeWritten written(range, pull);
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	unwritten_ranges_[{ range, pull }] = add_job(StorageAccess::write, priority, std::move(write), [this, written] {
		if (take_unwritten_range(written))
			hooks_.answer(written);
	});
}

// False: its pull was given up meanwhile, and the range was answered then.
bool DiskStorage::take_unwritten_range(const RangeWritten &written)
{
	const std::lock_guard<std::mutex> lock(stored_mutex_);
	return unwritten_ranges_.erase({ written.range, written.pull }) > 0;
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
	add_job(StorageAccess::write, Priority::background, [this, is_weights, object] {
		const std::string path = dir_ + (is_weights ? "/stores" : "/tables");
		if (!write_numbers(path, is_weights ? shards() : tables()))
			on_write_failed(std::format("{} ({} stored)", path, object.str()));
		return StorageWork{ .accesses = 1 };
	}, [] {});
}

void DiskStorage::read_table_rows(
	const ValueName &rows, int token_count, std::vector<int32_t> &&tokens, Priority priority)
{
	struct Read {
		std::vector<int32_t> tokens;
		std::optional<model::StoredRows> stored;
	};
	const auto read = std::make_shared<Read>();
	read->tokens = std::move(tokens);
	add_job(StorageAccess::read, priority, [this, read, stage = rows.stage(), token_count] {
		read->stored = hooks_.read_rows(stage, token_count, read->tokens);
		return read->stored
			? StorageWork{ .accesses = read->stored->row_count, .bytes = read->stored->bytes.size() }
			: StorageWork{};
	}, [this, read, rows] {
		const bool is_read = read->stored.has_value();
		hooks_.answer(RowsRead(rows, is_read, is_read ? std::move(read->stored->bytes) : std::vector<char>{}));
	}, storage_step(priority, rows));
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
	const auto *values = common::find_in(log_index_, log);
	const Extent *extent = values && !dropping_.contains(log) ? common::find_in(*values, name) : nullptr;
	return extent ? std::optional(*extent) : std::nullopt;
}

void DiskStorage::append_log(const LogId &log, const ValueName &name, SharedBytes bytes, Priority priority)
{
	const std::lock_guard<std::mutex> lock(logs_mutex_);
	const auto *unwritten = common::find_in(unwritten_, log);
	if (find_extent(log, name) || (unwritten && unwritten->contains(name)))
		return;
	const uint64_t job = add_job(StorageAccess::write, priority,
		[this, log, name, bytes] { return write_log_value(log, name, *bytes); }, [this, log, name, bytes] {
		if (take_unwritten(log, name, bytes))
			hooks_.answer(LogWritten(log, name));
	});
	unwritten_[log][name] = { std::move(bytes), job };
}

StorageWork DiskStorage::write_log_value(const LogId &log, const ValueName &name, const std::vector<char> &bytes)
{
	const uint32_t value_bytes = common::narrow<uint32_t>(bytes.size());
	const std::vector<char> header =
		encode_value_header({ .name = name, .bytes = value_bytes, .digest = digest(bytes) });
	if (const std::optional<uint64_t> begin = append_to_file(log_path(log), { header, bytes })) {
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		log_index_[log][name] = Extent{ *begin + header.size(), value_bytes };
	} else
		on_write_failed(std::format("{} of log {} ({} bytes)", name.str(), log_path(log), bytes.size()));
	return { .accesses = 1, .bytes = header.size() + bytes.size() };
}

// These bytes of the value are written. False: its log was dropped meanwhile (and may have been begun again, with other
// bytes of the same name), so nobody is told of them.
bool DiskStorage::take_unwritten(const LogId &log, const ValueName &name, const SharedBytes &bytes)
{
	const std::lock_guard<std::mutex> lock(logs_mutex_);
	auto *values = common::find_in(unwritten_, log);
	const UnwrittenValue *value = values ? common::find_in(*values, name) : nullptr;
	if (!value || value->bytes != bytes)
		return false;
	values->erase(name);
	if (values->empty())
		unwritten_.erase(log);
	return true;
}

// A value that is not written yet is given from memory, at once.
void DiskStorage::read_log(const LogId &log, const ValueName &name, Priority priority)
{
	SharedBytes in_memory;
	{
		const std::lock_guard<std::mutex> lock(logs_mutex_);
		if (const auto *values = common::find_in(unwritten_, log))
			if (const UnwrittenValue *value = common::find_in(*values, name))
				in_memory = value->bytes;
	}
	if (in_memory) {
		hooks_.answer(LogRead(log, name, true, std::vector<char>(*in_memory)));
		return;
	}
	const auto read = std::make_shared<std::optional<std::vector<char>>>();
	add_job(StorageAccess::read, priority, [this, log, name, read] {
		*read = read_log_value(log, name);
		return *read ? StorageWork{ .accesses = 1, .bytes = (*read)->size() } : StorageWork{};
	}, [this, log, name, read] {
		const bool ok = read->has_value();
		hooks_.answer(LogRead(log, name, ok, ok ? std::move(**read) : std::vector<char>()));
	}, storage_step(priority, name));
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
	add_job(StorageAccess::write, log_write_priority, [this, log] {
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
	add_job(StorageAccess::write, log_write_priority, [this, mark] {
		const bool is_compacting = marks_.should_compact();
		marks_.put(mark);
		const std::string path = dir_ + "/requests";
		std::vector<char> lines;
		for (const RequestMark &written : is_compacting ? marks_.latest_marks() : std::vector{ mark })
			lines.append_range(encode_mark(written));
		if (!(is_compacting ? replace_file(path, lines) : append_to_file(path, { lines }).has_value()))
			on_write_failed(path);
		return StorageWork{ .accesses = 1, .bytes = lines.size() };
	}, [this, mark] { hooks_.answer(MarkWritten(mark)); });
}

}  // namespace runtime
