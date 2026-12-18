// The request's state on the compute side, as this node has it (shard_state.h).
#include "protocol/node/kv_cache/shard_state.h"

using namespace base;

namespace protocol {

bool ShardState::catch_up_begins()
{
	caught = false;
	if (catching)
		return false;
	catching = true;
	return true;
}

// ---- Save

// A checkpoint is taken after the prompt's last step and every checkpoint_every generated tokens after it; not after
// the request's last step (nothing comes after it). In the prompt (prompt_checkpoints), after every checkpoint_every
// chunks, so that a recomputation in a long prompt starts from one of its chunks
bool ShardState::checkpoint_step(int32_t i, int32_t M, int32_t last, const Settings &set)
{
	if (set.checkpoint_every <= 0 || M < 1 || i < 0 || i >= last)
		return false;
	if (i < M - 1)
		return set.prompt_checkpoints && (i + 1) % set.checkpoint_every == 0;
	return (i - (M - 1)) % set.checkpoint_every == 0;
}

void ShardState::save(int32_t step, const CheckpointsKept &kept, bool usable, int32_t M, int32_t last, const Settings &set)
{
	if (checkpoint_step(step, M, last, set) && kept.keeps(step) && usable)
		saving_ = step;
}

}	// namespace protocol
