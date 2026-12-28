#include "protocol/serving/request_headers.h"

#include <algorithm>
#include <iterator>
#include <utility>

#include "protocol/base/formats.h"

namespace protocol {

// ---- a requester's entry

void RequestHeaders::TokenSet::add(int32_t position)
{
	later_steps.insert(std::upper_bound(later_steps.begin(), later_steps.end(), position), position);
	auto next = later_steps.begin();
	for (; next != later_steps.end() && *next == consecutive_count; ++next)
		consecutive_count++;
	later_steps.erase(later_steps.begin(), next);
}

void RequestHeaders::RequesterEntry::start_request(const RequestId &next)
{
	request = next;
	first_token_step = 0;
	n_gen = 0;
	held_tokens = {};
	written_tokens = {};
	most_tokens_at_node = no_node;
	max_reported_tokens = 0;
	last_complete_elsewhere_at = 0;
}

bool RequestHeaders::RequesterEntry::has(int32_t step) const
{
	return has_request() && step >= first_token_step && held_tokens.has(step - first_token_step);
}

bool RequestHeaders::RequesterEntry::add_token(int32_t step)
{
	if (step < first_token_step || step >= first_token_step + n_gen || has(step))
		return false;
	held_tokens.add(step - first_token_step);
	return true;
}

bool RequestHeaders::RequesterEntry::mark_token_written(int32_t step)
{
	if (!has(step) || written_tokens.has(step - first_token_step))
		return false;
	written_tokens.add(step - first_token_step);
	return true;
}

const RequestHeaders::RequesterEntry *RequestHeaders::find_latest(const RequestId &request) const
{
	const auto found = entries_.find(request.requester);
	return found != entries_.end() && found->second.request == request ? &found->second : nullptr;
}

// ---- what the node hears and receives

void RequestHeaders::merge_reports(
	int32_t sender, std::span<const RequestReport> reports, uint32_t next_number, const IsAlive &is_alive)
{
	lowest_free_request_number_ = std::max(lowest_free_request_number_, next_number);
	for (const RequestReport &report : reports) {
		switch_to_latest_number(report.request);
		const auto found = entries_.find(report.request.requester);
		if (found == entries_.end())
			continue;
		RequesterEntry &entry = found->second;
		const int32_t tokens = report.request == entry.request ? std::max(report.held_token_count, 0) : 0;
		// Of two endpoints that report as many tokens, the later one counts, but none replaces a live node
		// unless it is one itself.
		const bool is_as_good = tokens == entry.max_reported_tokens &&
			(is_alive(sender) || !is_alive(entry.most_tokens_at_node));
		if (tokens > entry.max_reported_tokens || sender == entry.most_tokens_at_node || is_as_good) {
			entry.most_tokens_at_node = sender;
			entry.max_reported_tokens = tokens;
		}
	}
}

// The node has heard of this request. This is the only merge rule: of a requester's numbers the highest counts. The
// earlier requests have ended. They are dropped from memory now, and from the storage after the new mark is put. Their
// logs are dropped even if the request itself never came here: a node can hold values of a request that it knows only
// by name.
void RequestHeaders::switch_to_latest_number(const RequestId &request)
{
	if (!request)
		return;
	lowest_free_request_number_ = std::max(lowest_free_request_number_, request.number + 1);
	RequesterEntry &entry = entries_.try_emplace(request.requester, request.requester).first->second;
	if (request.number <= entry.request.number)
		return;
	const RequestId previous = entry.request;
	const bool was_here = entry.has_request();
	entry.start_request(request);
	for (const bool is_complete : { false, true })
		requesters_with_request_.erase({ .is_complete = is_complete, .requester = request.requester });
	queue_.erase(previous);
	if (loaded_ && loaded_->id == previous)
		loaded_.reset();
	write_mark(entry);
	if (was_here) {
		drop_header(header_log_id(previous));
		drop_version_++;
	}
	logs_.drop_logs_through(RequestId{ request.requester, request.number - 1 }, storage_);
}

// The order of writes is an invariant. The request itself is put before the mark that says it is here (store_value).
// The mark of a higher number is put before the header and the logs of the earlier request are dropped
// (switch_to_latest_number). So whenever the process stops, a request that is here by its mark is here, or was being
// dropped.
void RequestHeaders::write_mark(RequesterEntry &entry)
{
	const RequestMark mark{ entry.request, entry.first_token_step, entry.n_gen };
	if (mark == entry.handed_mark)
		return;
	entry.handed_mark = mark;
	storage_.write_mark(mark);
}

bool RequestHeaders::store_value(const ValueName &name, std::vector<char> &&bytes)
{
	RequesterEntry *entry = find_latest(name.request);
	if (!entry)
		return false;
	const Bytes value = std::make_shared<const std::vector<char>>(std::move(bytes));
	const bool is_taken =
		name.kind == ValueKind::request ? fill_entry_from(*entry, *value) : store_token(*entry, name, *value);
	if (!is_taken)
		return false;
	storage_.append_log(header_log_id(name.request), name, value);
	keep_in_memory(name, value);
	if (name.kind == ValueKind::request) {
		add_to_queue(*entry);
		write_mark(*entry);
	} else if (entry->held_tokens.consecutive_count == entry->n_gen) {
		queue_.erase(entry->request);
	}
	return true;
}

bool RequestHeaders::fill_entry_from(RequesterEntry &entry, const std::vector<char> &bytes)
{
	if (entry.has_request())
		return false;
	const std::optional<Request> request = decode_request(bytes);
	if (!request || request->id != entry.request)
		return false;
	const int prompt_length = (int)request->prompt.size();
	if (!request_fits(prompt_length, request->chunk_len, request->n_gen, n_ctx_))
		return false;
	entry.first_token_step =
		RequestSteps(prompt_length, request->chunk_len, request->n_gen).prompt_step_count() - 1;
	entry.n_gen = request->n_gen;
	return true;
}

bool RequestHeaders::store_token(RequesterEntry &entry, const ValueName &name, const std::vector<char> &bytes)
{
	return name.kind == ValueKind::token && decode_token(bytes) && entry.add_token(name.step);
}

void RequestHeaders::add_to_queue(const RequesterEntry &entry)
{
	requesters_with_request_.insert({ .is_complete = false, .requester = entry.request.requester });
	if (entry.held_tokens.consecutive_count < entry.n_gen)
		queue_.insert(entry.request);
}

bool RequestHeaders::record_token_written(const LogId &id, const ValueName &name)
{
	if (!is_header_log(id) || name.kind != ValueKind::token)
		return false;
	RequesterEntry *entry = find_latest(id.request);
	if (!entry || !entry->mark_token_written(name.step))
		return false;
	return complete_if_all_written(*entry);
}

bool RequestHeaders::complete_if_all_written(const RequesterEntry &entry)
{
	if (!entry.has_request() || entry.written_tokens.consecutive_count < entry.n_gen)
		return false;
	requesters_with_request_.erase({ .is_complete = false, .requester = entry.request.requester });
	requesters_with_request_.insert({ .is_complete = true, .requester = entry.request.requester });
	logs_.drop_logs_through(entry.request, storage_);
	return true;
}

bool RequestHeaders::record_mark_written(const RequestMark &mark)
{
	const auto found = entries_.find(mark.request.requester);
	// false: a mark that this process did not put
	if (found == entries_.end())
		return false;
	found->second.written_mark = mark;
	return true;
}

// A mark says a requester's latest number and whether that request itself is here. The names in its header's log say
// which tokens are here. Any other header or log in the storage was being dropped, or its mark was never written.
void RequestHeaders::restore(const std::vector<RequestMark> &marks, const std::vector<StoredLog> &stored)
{
	for (const RequestMark &mark : marks) {
		lowest_free_request_number_ = std::max(lowest_free_request_number_, mark.request.number + 1);
		RequesterEntry &entry =
			entries_.try_emplace(mark.request.requester, mark.request.requester).first->second;
		entry.request = mark.request;
		entry.handed_mark = mark;
		entry.written_mark = mark;
	}
	for (const StoredLog &log : stored) {
		if (!is_header_log(log.id))
			continue;
		RequesterEntry *entry = find_latest(log.id.request);
		if (!entry || !entry->handed_mark.has_request()) {
			drop_header(log.id);
			continue;
		}
		entry->first_token_step = entry->handed_mark.first_token_step;
		entry->n_gen = entry->handed_mark.n_gen;
		for (const ValueName &name : log.names)
			if (name.kind == ValueKind::token && entry->add_token(name.step))
				entry->mark_token_written(name.step);
		add_to_queue(*entry);
		complete_if_all_written(*entry);
	}
	// A mark may have been written while its request was not: the request was dropped before the storage got to it.
	// Then the request itself is not here.
	for (auto &[requester, entry] : entries_)
		if (!entry.has_request()) {
			entry.handed_mark = RequestMark{ entry.request, 0, 0 };
			entry.written_mark = entry.handed_mark;
		}
	std::set<RequestId> ended;
	for (const auto &[id, log] : logs_.all())
		if (!is_unfinished(id.request))
			ended.insert(id.request);
	for (const RequestId &request : ended)
		logs_.drop_logs_through(request, storage_);
}

// ---- what the node decides by

std::optional<RequestId> RequestHeaders::choose_request(
	const IsAlive &is_alive, const std::optional<RequestId> &current, uint64_t now, uint64_t wait)
{
	const auto is_complete_elsewhere = [&](const RequesterEntry &entry) {
		return entry.max_reported_tokens >= entry.n_gen && is_alive(entry.most_tokens_at_node);
	};
	const bool keeps_current =
		current && queue_.count(*current) > 0 && !is_complete_elsewhere(entries_.at(current->requester));
	for (const RequestId &request : queue_) {
		RequesterEntry &entry = entries_.at(request.requester);
		if (is_complete_elsewhere(entry)) {
			entry.last_complete_elsewhere_at = now;
			continue;
		}
		if (entry.last_complete_elsewhere_at == 0)
			entry.last_complete_elsewhere_at = now;
		if (!keeps_current || request == *current || now - entry.last_complete_elsewhere_at >= wait)
			return request;
	}
	return std::nullopt;
}

bool RequestHeaders::has_ended(const RequestId &request) const
{
	const auto found = entries_.find(request.requester);
	return found != entries_.end() && request.number < found->second.request.number;
}

bool RequestHeaders::is_unfinished(const RequestId &request) const
{
	return find_latest(request) &&
		requesters_with_request_.contains({ .is_complete = false, .requester = request.requester });
}

int32_t RequestHeaders::consecutive_token_count(const RequestId &request) const
{
	const RequesterEntry *entry = find_latest(request);
	return entry ? entry->held_tokens.consecutive_count : 0;
}

int32_t RequestHeaders::first_missing_token_step(const RequestId &request) const
{
	const RequesterEntry *entry = find_latest(request);
	return entry && entry->has_request() ? entry->first_token_step + entry->held_tokens.consecutive_count : 0;
}

bool RequestHeaders::is_behind(const RequestReport &report) const
{
	const RequesterEntry *entry = find_latest(report.request);
	if (!entry)
		return false;
	const int32_t tokens_here = entry->has_request() ? entry->held_tokens.consecutive_count : request_not_held;
	return report.held_token_count > tokens_here;
}

// ---- the request being computed, in memory

void RequestHeaders::load_request(const std::optional<RequestId> &request)
{
	const bool is_the_same = loaded_ ? request == loaded_->id : !request;
	if (is_the_same)
		return;
	loaded_.reset();
	arrived_values_.clear();
	if (!request)
		return;
	loaded_.emplace().id = *request;
	const RequesterEntry *entry = find_latest(*request);
	// The request itself is not here yet: it comes through store_value.
	if (!entry || !entry->has_request())
		return;
	start_read(request_name(*request), /*is_for_step=*/true);
	for (int32_t position = 0; position < entry->held_tokens.consecutive_count; position++)
		start_read(token_name(*request, entry->first_token_step + position), /*is_for_step=*/true);
	for (int32_t position : entry->held_tokens.later_steps)
		start_read(token_name(*request, entry->first_token_step + position), /*is_for_step=*/true);
}

void RequestHeaders::keep_in_memory(const ValueName &name, Bytes bytes)
{
	if (!loaded_ || loaded_->id != name.request || is_in_memory(name))
		return;
	if (name.kind == ValueKind::request) {
		std::optional<Request> request = decode_request(*bytes);
		if (!request)
			return;
		loaded_->steps = RequestSteps((int)request->prompt.size(), request->chunk_len, request->n_gen);
		loaded_->request = std::move(*request);
		loaded_->bytes = std::move(bytes);
	} else {
		const std::optional<int32_t> token = decode_token(*bytes);
		if (!token)
			return;
		loaded_->tokens.emplace(name.step, *token);
	}
	arrived_values_.push_back(name);
}

const RequestHeaders::LoadedRequest *RequestHeaders::loaded_request(const RequestId &request) const
{
	return loaded_ && loaded_->id == request && loaded_->bytes ? &*loaded_ : nullptr;
}

bool RequestHeaders::is_in_memory(const ValueName &name) const
{
	if (!loaded_ || loaded_->id != name.request)
		return false;
	if (name.kind == ValueKind::request)
		return loaded_->bytes != nullptr;
	return name.kind == ValueKind::token && loaded_->tokens.count(name.step) > 0;
}

RequestHeaders::Bytes RequestHeaders::find_value(const ValueName &name) const
{
	if (!is_in_memory(name))
		return nullptr;
	if (name.kind == ValueKind::request)
		return loaded_->bytes;
	return std::make_shared<const std::vector<char>>(encode_token(loaded_->tokens.at(name.step)));
}

// ---- what the node tells others

RequestReport RequestHeaders::report_for(int32_t requester) const
{
	const auto found = entries_.find(requester);
	if (found == entries_.end())
		return RequestReport{ RequestId{ requester, 0 } };
	const RequesterEntry &entry = found->second;
	const RequestMark &mark = entry.written_mark;
	const bool is_here = mark.has_request() && mark.request == entry.request;
	return RequestReport{ mark.request, is_here ? entry.written_tokens.consecutive_count : request_not_held };
}

int32_t RequestHeaders::next_requester(int32_t last) const
{
	if (requesters_with_request_.empty())
		return no_node;
	const bool was_unfinished = requesters_with_request_.contains({ .is_complete = false, .requester = last });
	auto next = requesters_with_request_.upper_bound({ .is_complete = !was_unfinished, .requester = last });
	if (next == requesters_with_request_.end())
		next = requesters_with_request_.begin();
	return next->requester;
}

// ---- the headers in the storage

bool RequestHeaders::is_in_storage(const ValueName &name) const
{
	if (!is_request_or_token(name))
		return false;
	const RequesterEntry *entry = find_latest(name.request);
	if (!entry)
		return false;
	return name.kind == ValueKind::request ? entry->has_request() : entry->has(name.step);
}

bool RequestHeaders::start_read(const ValueName &name, bool is_for_step)
{
	if (!is_in_storage(name))
		return false;
	if (reading_.insert(name).second)
		storage_.read_log(header_log_id(name.request), name, is_for_step);
	return true;
}

bool RequestHeaders::finish_read(const ValueName &name, bool ok, const std::vector<char> &bytes)
{
	reading_.erase(name);
	if (!is_in_storage(name))
		return true;
	if (ok)
		keep_in_memory(name, std::make_shared<const std::vector<char>>(bytes));
	return ok;
}

uint64_t RequestHeaders::memory_bytes() const
{
	if (!loaded_)
		return 0;
	const uint64_t encoded_bytes = loaded_->bytes ? loaded_->bytes->size() : 0;
	return encoded_bytes + loaded_->request.prompt.size() * sizeof(int32_t) +
		loaded_->tokens.size() * bytes_per_token;
}

}  // namespace protocol
