// What it changes to split a family of the model's weights over a stage's nodes (model/shard.h, Splits), in bytes. The
// planning judges by it whether the family is split (planning/step_time.h, is_split_faster).
#pragma once
#include "model/gguf_model.h"
#include "model/shard.h"
#include "model/step/stage_plan.h"
#include "planning/model_data.h"

namespace model {

// The bytes a token of a node's partial sum in an all-reduce, whose spec counts them in floats.
protocol::AllreduceBytes bytes_per_token(const AllreduceSpec &allreduce);

// Of splitting the families that `splits` says over P nodes a stage, 2 at least. What a node reads less is each of
// their weights' whole less the largest rank's share.
planning::SplitEffect split_effect(const GgufModel &gguf, int P, const Splits &splits);

}  // namespace model
