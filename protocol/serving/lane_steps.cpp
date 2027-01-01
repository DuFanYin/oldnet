// The steps of a lane's run. A step starts once its inputs are here, and waits at each all-reduce until the partial
// sums or the sum are here. Also the compute side's answers.
#include "protocol/serving/lane.h"

#include <algorithm>

#include "common/expect.h"
#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"

namespace protocol {

// ---- starting a step

std::vector<int32_t> RequestRun::step_tokens(int32_t step) const
{
	if (stage() > 0) {
		const std::vector<char> *output = find_value(stage_output_name(id_.request, stage() - 1, step));
		if (!output)
			return {};
		// put_value keeps only well-formed outputs
		StageOutput input = *decode_stage_output(*output);
		return std::move(input.tokens);
	}
	const RequestHeaders::LoadedRequest *request = loaded_request();
	if (!request)
		return {};
	const RequestSteps &steps = request->steps;
	if (step < steps.prompt_step_count()) {
		const auto prompt = request->request.prompt.begin();
		return std::vector<int32_t>(prompt + steps.chunk_starts[step], prompt + steps.chunk_starts[step + 1]);
	}
	const auto token = request->tokens.find(step - 1);
	if (token == request->tokens.end())
		return {};
	return { token->second };
}

std::optional<StepJob> RequestRun::make_step_job(int32_t step, const StepInputsOutputs &inputs_outputs) const
{
	const RequestSteps &steps = loaded_request()->steps;
	StepJob job;
	job.run = id_;
	job.kv_cache_version = kv_cache_.version;
	job.step = step;
	job.first_position = steps.first_position(step);
	job.token_count = steps.token_count(step);
	job.yields_token = steps.yields_token(step);
	if (stage() == 0) {
		job.tokens = step_tokens(step);
	} else if (const std::vector<char> *output = find_value(*inputs_outputs.input)) {
		// put_value keeps only well-formed outputs
		StageOutput input = *decode_stage_output(*output);
		job.tokens = std::move(input.tokens);
		job.hidden_state.assign(input.hidden_state.begin(), input.hidden_state.end());
	}
	if (static_cast<int>(job.tokens.size()) != job.token_count)
		return std::nullopt;
	if (inputs_outputs.table_rows) {
		const std::vector<char> *rows = find_value(*inputs_outputs.table_rows);
		if (!rows)
			return std::nullopt;
		job.table_rows = *rows;
	}
	const int32_t next_step = step + 1;
	job.next_has_same_size = next_step < steps.step_count() && steps.token_count(next_step) == job.token_count;
	// Only a compute side that reads the table rows itself can read the next chunk's ahead.
	if (next_step < steps.prompt_step_count() && env_.layout.reads_tables(stage()) && !inputs_outputs.table_rows) {
		std::vector<int32_t> next_tokens = step_tokens(next_step);
		if (static_cast<int>(next_tokens.size()) == steps.token_count(next_step))
			job.next_tokens = std::move(next_tokens);
	}
	return job;
}

std::optional<int32_t> RequestRun::next_step_to_start() const
{
	if (!kv_cache_.is_between_steps() || kv_cache_.last_step == no_step || !hosted_shard_.is_loaded())
		return std::nullopt;
	const int32_t step = kv_cache_.last_step + 1;
	return step < loaded_request()->steps.step_count() ? std::optional(step) : std::nullopt;
}

std::optional<ValueName> RequestRun::find_missing_rows() const
{
	const std::optional<int32_t> step = next_step_to_start();
	if (!step)
		return std::nullopt;
	const std::optional<ValueName> &rows = step_inputs_outputs(*step).table_rows;
	return rows && !find_value(*rows) ? rows : std::nullopt;
}

bool RequestRun::start_step()
{
	const std::optional<int32_t> next_step = next_step_to_start();
	if (!next_step)
		return false;
	const int32_t step = *next_step;
	std::optional<StepJob> job = make_step_job(step, step_inputs_outputs(step));
	if (!job)
		return false;
	if (waits_for_storage(is_storage_behind(step)))
		return false;
	CurrentStep &current_step = kv_cache_.activity.emplace<CurrentStep>();
	current_step.step = step;
	// the entry is there: step_inputs_outputs(step) above made it
	current_step.inputs_outputs = std::move(step_cache_.extract(step).mapped());
	compute_.compute_step(std::move(*job));
	return true;
}

// ---- going on from an all-reduce

bool RequestRun::resume_step()
{
	if (!kv_cache_.step() || kv_cache_.step()->is_computing())
		return false;
	CurrentStep &step = *kv_cache_.step();
	const std::vector<Allreduce> &allreduces = step.inputs_outputs.allreduces;
	const auto found = std::find_if(allreduces.begin(), allreduces.end(),
		[&](const Allreduce &allreduce) { return allreduce.number == step.wait->allreduce; });
	if (found == allreduces.end())
		return false;
	const Allreduce &allreduce = *found;
	if (const std::vector<char> *sum = find_value(allreduce.sum)) {
		resume_with(WholeSum(std::vector<char>(*sum)));
		return true;
	}
	if (allreduce.is_sliced)
		return resume_sliced_step(allreduce);
	if (allreduce.number == head_allreduce && !produce_own_head_partial_sum(allreduce))
		return false;
	size_t &arrived_count = step.wait->arrived_partial_sum_count;
	for (; arrived_count < allreduce.partial_sums.size(); arrived_count++)
		if (!find_value(allreduce.partial_sums[arrived_count]))
			return false;
	std::vector<std::vector<char>> partial_sums;
	for (const ValueName &partial_sum : allreduce.partial_sums)
		partial_sums.push_back(*find_value(partial_sum));
	resume_with(PartialSums(std::move(partial_sums)));
	return true;
}

bool RequestRun::produce_own_head_partial_sum(const Allreduce &head)
{
	CurrentStep &step = *kv_cache_.step();
	const ValueName own_partial_sum =
		partial_sum_name(id_.request, hosted_shard_.current_shard(), head.number, step.step);
	if (find_value(own_partial_sum))
		return true;
	size_t &arrived_count = step.wait->arrived_gathered_count;
	for (; arrived_count < head.gathered_partial_sums.size(); arrived_count++)
		if (!find_value(head.gathered_partial_sums[arrived_count]))
			return false;
	std::vector<char> argmaxes = step.own_argmax;
	for (const ValueName &gathered : head.gathered_partial_sums)
		argmaxes.insert(argmaxes.end(), find_value(gathered)->begin(), find_value(gathered)->end());
	values_.put(own_partial_sum, std::move(argmaxes), RunValues::RetainReason::step);
	return true;
}

void RequestRun::resume_with(AllreduceInput &&input)
{
	CurrentStep &step = *kv_cache_.step();
	const uint8_t allreduce = step.wait->allreduce;
	step.wait.reset();
	compute_.give_allreduce_input(id_.number, kv_cache_.version, step.step, allreduce, std::move(input));
}

// In slices (Allreduce::is_sliced), the node of rank r gives the compute side slice r of every partial sum, once they
// are here, and on_slice_sum takes slice r of the sum. Once every slice of the sum is here, they are joined into the
// sum, and the next call of resume_step goes on with that.
bool RequestRun::resume_sliced_step(const Allreduce &allreduce)
{
	CurrentStep &current_step = *kv_cache_.step();
	CurrentStep::Wait &wait = *current_step.wait;
	while (wait.arrived_slice_count < env_.layout.P &&
		find_value(slice_name(allreduce.sum, wait.arrived_slice_count)))
		wait.arrived_slice_count++;
	if (wait.arrived_slice_count == env_.layout.P) {
		std::vector<const std::vector<char> *> slices;
		for (int slice = 0; slice < env_.layout.P; slice++)
			slices.push_back(find_value(slice_name(allreduce.sum, slice)));
		const AllreduceBytes per_token =
			env_.graph.partial_sum_bytes_per_token(allreduce.partial_sum_stage, allreduce.number);
		const int tokens = loaded_request()->steps.token_count(current_step.step);
		put_value(allreduce.sum, join_slices(slices, per_token.of_tokens(tokens).own));
		return true;
	}
	const int rank = env_.layout.rank(hosted_shard_.current_shard());
	if (current_step.slicing_allreduce || find_value(slice_name(allreduce.sum, rank)))
		return false;
	for (; wait.arrived_partial_sum_count < allreduce.partial_sums.size(); wait.arrived_partial_sum_count++)
		if (!find_slice(slice_name(allreduce.partial_sums[wait.arrived_partial_sum_count], rank)))
			return false;
	std::vector<std::vector<char>> partial_sums;
	for (const ValueName &partial_sum : allreduce.partial_sums)
		partial_sums.push_back(*find_slice(slice_name(partial_sum, rank)));
	current_step.slicing_allreduce = allreduce.number;
	compute_.add_slices(
		id_.number, kv_cache_.version, current_step.step, allreduce.number, rank, std::move(partial_sums));
	return true;
}

std::optional<std::vector<char>> RequestRun::find_slice(const ValueName &name) const
{
	if (const std::vector<char> *slice = find_value(name))
		return *slice;
	const std::vector<char> *whole = find_value(whole_name(name));
	return whole ? env_.graph.cut_slice(name, *whole) : std::nullopt;
}

// ---- the compute side's answers

void RequestRun::on_partial_sum(int32_t step, uint8_t allreduce, std::vector<char> &&partial_sum)
{
	common::expect(kv_cache_.step() != nullptr);
	CurrentStep &current_step = *kv_cache_.step();
	// No bytes: the step waits for the sum of the previous stage's handoff, to which this shard adds nothing.
	const bool is_previous_handoff = allreduce == handoff_allreduce && stage() > 0 && partial_sum.empty();
	const bool is_own_handoff = allreduce == handoff_allreduce && !is_previous_handoff;
	if (allreduce == head_allreduce)
		current_step.own_argmax = std::move(partial_sum);
	else if (!is_previous_handoff)
		put_value(partial_sum_name(id_.request, hosted_shard_.current_shard(), allreduce, step),
			std::move(partial_sum));
	// The next stage sums the handoff of this one, so the step does not wait for it.
	if (!is_own_handoff)
		current_step.wait_at(allreduce);
}

void RequestRun::on_sum(int32_t step, uint8_t allreduce, std::vector<char> &&sum)
{
	put_value(sum_name(id_.request, env_.graph.partial_sum_stage(stage(), allreduce), allreduce, step),
		std::move(sum));
}

void RequestRun::on_slice_sum(int32_t step, uint8_t allreduce, int slice, std::vector<char> &&sum)
{
	const ValueName name = sum_name(id_.request, env_.graph.partial_sum_stage(stage(), allreduce), allreduce, step);
	put_value(slice_name(name, slice), std::move(sum));
	CurrentStep *current_step = kv_cache_.step();
	if (current_step && current_step->step == step && current_step->slicing_allreduce == allreduce)
		current_step->slicing_allreduce.reset();
}

void RequestRun::on_stage_output(int32_t step, std::vector<char> &&hidden_state)
{
	put_value(stage_output_name(id_.request, stage(), step), encode_stage_output(step_tokens(step), hidden_state));
}

void RequestRun::on_step_done(int32_t step, const StepResult &result)
{
	kv_cache_.last_step = step;
	kv_cache_.activity = KvCacheState::BetweenSteps{};
	if (result.has_token && result.token != no_token)
		put_value(token_name(id_.request, step), encode_token(result.token));
}

// ---- snapshots of the KV cache

int32_t RequestRun::install_target() const
{
	const int32_t shard = hosted_shard_.current_shard();
	const std::span<const StoredObjects::HeldSnapshot> held = stored_objects_.held_snapshots_of(id_.request, shard);
	const int32_t step = std::max(held.empty() ? no_step : held.back().object.step,
		stored_objects_.pulled_snapshot_step(id_.request, shard));
	return step > kv_cache_.last_step ? step : no_step;
}

bool RequestRun::install_snapshot()
{
	if (!kv_cache_.is_between_steps())
		return false;
	const int32_t shard = hosted_shard_.current_shard();
	const std::span<const StoredObjects::HeldSnapshot> held = stored_objects_.held_snapshots_of(id_.request, shard);
	// The last stage alone yields tokens. A node of it that goes on from a snapshot yields none of the steps up to
	// there, so its header must have them.
	const bool yields_tokens = stage() == env_.graph.last_stage();
	const int32_t first_missing_token_step = request_headers_.first_missing_token_step(id_.request).value_or(0);
	const auto is_ahead = [&](const StoredObjects::HeldSnapshot &snapshot) {
		const int32_t step = snapshot.object.step;
		return step > kv_cache_.last_step && !(yields_tokens && step >= first_missing_token_step);
	};
	if (std::ranges::none_of(held, is_ahead))
		return false;
	const LogProgress progress = log_progress();
	const bool has_handoff = env_.graph.has_handoff(stage());
	const auto can_install = [&](const StoredObjects::HeldSnapshot &snapshot) {
		const int32_t step = snapshot.object.step;
		const bool is_log_whole_through =
			progress.shared_through >= step && (!has_handoff || progress.partial_sums_through >= step);
		return is_ahead(snapshot) && is_log_whole_through;
	};
	const auto latest = std::find_if(held.rbegin(), held.rend(), can_install);
	if (latest == held.rend())
		return false;
	kv_cache_.activity = KvCacheState::Installing{ latest->object.step };
	compute_.load_kv_cache(id_, kv_cache_.version, latest->object);
	return true;
}

void RequestRun::on_kv_cache_loaded(int32_t step, bool ok)
{
	kv_cache_.activity = KvCacheState::BetweenSteps{};
	if (!ok)
		return;
	kv_cache_.last_step = step;
	kv_cache_.installed_step = step;
}

}  // namespace protocol
