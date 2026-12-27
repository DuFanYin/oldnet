// The steps of a lane's run. A step starts once its inputs are here, and waits at each all-reduce until the partial
// sums or the sum are here. Also the compute side's answers.
#include "protocol/serving/lane.h"

#include <algorithm>

#include "protocol/base/formats.h"
#include "protocol/base/reduce.h"

namespace protocol {

// ---- starting a step

std::vector<int32_t> Lane::step_tokens(int32_t step) const
{
	if (stage() > 0) {
		const std::vector<char> *output = find_value(stage_output_name(request_id_, stage() - 1, step));
		if (!output)
			return {};
		// store_value keeps only well-formed outputs
		StageOutput input = *decode_stage_output(*output);
		return std::move(input.tokens);
	}
	const RequestHeaders::LoadedRequest *request = loaded_request();
	if (!request)
		return {};
	const RequestSteps &steps = request->steps;
	if (step < steps.prompt_step_count()) {
		const auto prompt = request->request.prompt.begin();
		return std::vector<int32_t>(
			prompt + steps.chunk_starts[(size_t)step], prompt + steps.chunk_starts[(size_t)step + 1]);
	}
	const auto token = request->tokens.find(step - 1);
	if (token == request->tokens.end())
		return {};
	return { token->second };
}

std::optional<StepJob> Lane::make_step_job(int32_t step, const StepInputsOutputs &inputs_outputs) const
{
	const RequestSteps &steps = loaded_request()->steps;
	StepJob job;
	job.run = run_->id;
	job.kv_cache_version = run_->kv_cache.version;
	job.step = step;
	job.first_position = steps.first_position(step);
	job.token_count = steps.token_count(step);
	job.yields_token = steps.yields_token(step);
	if (stage() == 0) {
		job.tokens = step_tokens(step);
	} else if (const std::vector<char> *output = find_value(*inputs_outputs.input)) {
		// store_value keeps only well-formed outputs
		StageOutput input = *decode_stage_output(*output);
		job.tokens = std::move(input.tokens);
		job.hidden_state.assign(input.hidden_state.begin(), input.hidden_state.end());
	}
	if ((int)job.tokens.size() != job.token_count)
		return std::nullopt;
	if (inputs_outputs.table_rows) {
		const std::vector<char> *rows = find_value(*inputs_outputs.table_rows);
		if (!rows)
			return std::nullopt;
		job.table_rows = *rows;
	}
	// Hints for the compute side about the next step. next_has_same_size: what it builds for this step serves the
	// next one too. next_tokens: the tokens of the prompt's next chunk, if they are here, so that it can read their
	// table rows ahead.
	const int32_t next_step = step + 1;
	job.next_has_same_size = next_step < steps.step_count() && steps.token_count(next_step) == job.token_count;
	if (next_step < steps.prompt_step_count() && env_.layout.reads_tables(stage()) && !inputs_outputs.table_rows) {
		std::vector<int32_t> next_tokens = step_tokens(next_step);
		if ((int)next_tokens.size() == steps.token_count(next_step))
			job.next_tokens = std::move(next_tokens);
	}
	return job;
}

std::optional<int32_t> Lane::next_step_to_start() const
{
	const KvCacheState &kv_cache = run_->kv_cache;
	if (kv_cache.step || kv_cache.last_step == no_step || !hosted_shard_.is_loaded())
		return std::nullopt;
	const int32_t step = kv_cache.last_step + 1;
	return step < loaded_request()->steps.step_count() ? std::optional(step) : std::nullopt;
}

std::optional<ValueName> Lane::find_missing_rows() const
{
	const std::optional<int32_t> step = next_step_to_start();
	if (!step)
		return std::nullopt;
	const std::optional<ValueName> &rows = step_inputs_outputs(*step).table_rows;
	return rows && !find_value(*rows) ? rows : std::nullopt;
}

// Starts the next step once its inputs are here (spec: LogReplay, TakeInput).
bool Lane::start_step()
{
	KvCacheState &kv_cache = run_->kv_cache;
	const std::optional<int32_t> next_step = next_step_to_start();
	if (!next_step)
		return false;
	const int32_t step = *next_step;
	std::optional<StepJob> job = make_step_job(step, step_inputs_outputs(step));
	if (!job)
		return false;
	// The storage is behind: the step waits until fewer than max_unwritten_steps of the steps before it are
	// unwritten.
	if (count_unwritten_steps(step) >= max_unwritten_steps) {
		if (!kv_cache.is_blocked_by_storage)
			storage_blocked_count_++;
		kv_cache.is_blocked_by_storage = true;
		return false;
	}
	kv_cache.is_blocked_by_storage = false;
	kv_cache.step.emplace();
	kv_cache.step->step = step;
	kv_cache.step->inputs_outputs = std::move(run_->step_cache_.extract(step).mapped());
	compute_.compute_step(std::move(*job));
	return true;
}

// ---- going on from an all-reduce

// Goes on with the sum if it is here, else with every shard's partial sum.
//
// The search for a missing value starts where the last one stopped (CurrentStep::arrived_partial_sum_count), so a call
// costs only what has arrived since. This is sound because nothing the step takes is dropped while the step needs it
// (Graph::belongs_in_memory).
bool Lane::resume_step()
{
	if (!run_->kv_cache.step || run_->kv_cache.step->is_computing())
		return false;
	CurrentStep &step = *run_->kv_cache.step;
	const std::vector<Allreduce> &allreduces = step.inputs_outputs.allreduces;
	const auto found = std::find_if(allreduces.begin(), allreduces.end(),
		[&](const Allreduce &allreduce) { return allreduce.number == step.waiting_allreduce; });
	if (found == allreduces.end())
		return false;
	const Allreduce &allreduce = *found;
	if (const std::vector<char> *sum = find_value(allreduce.sum)) {
		resume_with(AllreduceInput::from_sum(std::vector<char>(*sum)));
		return true;
	}
	if (allreduce.is_sliced)
		return resume_sliced_step(allreduce);
	if (allreduce.number == head_allreduce && !make_own_head_partial_sum(allreduce))
		return false;
	for (; step.arrived_partial_sum_count < allreduce.partial_sums.size(); step.arrived_partial_sum_count++)
		if (!find_value(allreduce.partial_sums[step.arrived_partial_sum_count]))
			return false;
	std::vector<std::vector<char>> partial_sums;
	for (const ValueName &partial_sum : allreduce.partial_sums)
		partial_sums.push_back(*find_value(partial_sum));
	resume_with(AllreduceInput::from_partial_sums(std::move(partial_sums)));
	return true;
}

// Makes this shard's partial sum of the head's all-reduce, once all it takes is here: its own argmax, then those of the
// shards it gathers for. Returns whether it is made.
bool Lane::make_own_head_partial_sum(const Allreduce &head)
{
	CurrentStep &step = *run_->kv_cache.step;
	const ValueName own_partial_sum =
		partial_sum_name(request_id_, hosted_shard_.current_shard(), head.number, step.step);
	if (find_value(own_partial_sum))
		return true;
	for (; step.arrived_gathered_count < head.gathered_partial_sums.size(); step.arrived_gathered_count++)
		if (!find_value(head.gathered_partial_sums[step.arrived_gathered_count]))
			return false;
	std::vector<char> argmaxes = step.own_argmax;
	for (const ValueName &gathered : head.gathered_partial_sums)
		argmaxes.insert(argmaxes.end(), find_value(gathered)->begin(), find_value(gathered)->end());
	run_->values.store(own_partial_sum, std::move(argmaxes), RunValues::RetainReason::step);
	return true;
}

void Lane::resume_with(AllreduceInput &&input)
{
	CurrentStep &step = *run_->kv_cache.step;
	const uint32_t allreduce = (uint32_t)step.waiting_allreduce;
	step.waiting_allreduce = -1;
	compute_.give_allreduce_input(run_->id.number, run_->kv_cache.version, step.step, allreduce, std::move(input));
}

// An all-reduce in slices (Allreduce::is_sliced): the node of rank r takes slice r of every shard's partial sum and
// makes slice r of the sum. The sum is the same as without slices (reduce.h).
//
// Once every slice of the sum is here, joins them into the sum. Until then, once slice r of every partial sum is here,
// gives them to the compute side, which answers with slice r of the sum (on_sum).
bool Lane::resume_sliced_step(const Allreduce &allreduce)
{
	CurrentStep &current_step = *run_->kv_cache.step;
	while ((int)current_step.arrived_slice_count < env_.layout.P &&
		find_value(slice_name(allreduce.sum, (int)current_step.arrived_slice_count)))
		current_step.arrived_slice_count++;
	if ((int)current_step.arrived_slice_count == env_.layout.P) {
		std::vector<const std::vector<char> *> slices;
		for (int slice = 0; slice < env_.layout.P; slice++)
			slices.push_back(find_value(slice_name(allreduce.sum, slice)));
		const size_t own_bytes =
			env_.graph.partial_sum_bytes_per_token(allreduce.partial_sum_stage, allreduce.number).own *
			(size_t)loaded_request()->steps.token_count(current_step.step);
		store_value(allreduce.sum, join_slices(slices, own_bytes));
		return true;
	}
	const int rank = env_.layout.rank(hosted_shard_.current_shard());
	if (current_step.slicing_allreduce >= 0 || find_value(slice_name(allreduce.sum, rank)))
		return false;
	for (; current_step.arrived_partial_sum_count < allreduce.partial_sums.size();
		current_step.arrived_partial_sum_count++)
		if (!find_slice(slice_name(allreduce.partial_sums[current_step.arrived_partial_sum_count], rank)))
			return false;
	std::vector<std::vector<char>> partial_sums;
	for (const ValueName &partial_sum : allreduce.partial_sums)
		partial_sums.push_back(*find_slice(slice_name(partial_sum, rank)));
	current_step.slicing_allreduce = allreduce.number;
	compute_.give_allreduce_input(run_->id.number, run_->kv_cache.version, current_step.step, allreduce.number,
		AllreduceInput::from_slice((uint32_t)rank, std::move(partial_sums)));
	return true;
}

std::optional<std::vector<char>> Lane::find_slice(const ValueName &name) const
{
	if (const std::vector<char> *slice = find_value(name))
		return *slice;
	const std::vector<char> *whole = name.slice >= 0 ? find_value(whole_name(name)) : nullptr;
	return whole ? env_.graph.cut_slice(name, *whole) : std::nullopt;
}

// ---- the compute side's answers

void Lane::on_partial_sum(int32_t step, uint32_t allreduce, std::vector<char> &&partial_sum)
{
	CurrentStep &current_step = *run_->kv_cache.step;
	// No bytes: the step waits for the sum of the previous stage's handoff, to which this shard adds nothing.
	const bool is_previous_handoff = allreduce == handoff_allreduce && stage() > 0 && partial_sum.empty();
	const bool is_own_handoff = allreduce == handoff_allreduce && !is_previous_handoff;
	if (allreduce == head_allreduce)
		current_step.own_argmax = std::move(partial_sum);
	else if (!is_previous_handoff)
		store_value(partial_sum_name(request_id_, hosted_shard_.current_shard(), (uint8_t)allreduce, step),
			std::move(partial_sum));
	// The next stage sums the handoff of this one, so the step does not wait for it.
	if (!is_own_handoff)
		current_step.wait_at((int)allreduce);
}

void Lane::on_sum(int32_t step, uint32_t allreduce, std::vector<char> &&sum)
{
	const uint8_t number = (uint8_t)allreduce;
	const ValueName name = sum_name(request_id_, env_.graph.partial_sum_stage(stage(), number), number, step);
	std::optional<CurrentStep> &current_step = run_->kv_cache.step;
	const bool is_slice =
		current_step && current_step->step == step && current_step->slicing_allreduce == (int)allreduce;
	if (is_slice) {
		current_step->slicing_allreduce = -1;
		store_value(slice_name(name, env_.layout.rank(hosted_shard_.current_shard())), std::move(sum));
	} else {
		store_value(name, std::move(sum));
	}
}

void Lane::on_stage_output(int32_t step, std::vector<char> &&hidden_state)
{
	store_value(
		stage_output_name(request_id_, stage(), step), encode_stage_output(step_tokens(step), hidden_state));
}

void Lane::on_step_done(int32_t step, StepResult &&result)
{
	run_->kv_cache.last_step = step;
	run_->kv_cache.step.reset();
	if (result.has_token && result.token != no_token)
		store_value(token_name(request_id_, step), encode_token(result.token));
}

}  // namespace protocol
