// Which weights of a split layer are split (model/shard.h, Splits). A family of weights is split where the read that it
// saves a node takes longer than the all-reduces that it adds (planning/speeds.h). Every node chooses alike, by the
// model, the shards a stage, the network's spec and the memory's bandwidth alone.
#pragma once
#include "model/gguf_model.h"
#include "model/shard.h"
#include "model/step/stage_plan.h"
#include "planning/speeds.h"

namespace model {

// The bytes a token of a node's partial sum in an all-reduce, whose spec counts them in floats.
protocol::AllreduceBytes bytes_per_token(const AllreduceSpec &allreduce);

// The splits of a model over P shards a stage (none if P is 1). Each family is judged by a decode step of all the
// layers. It is split if the bytes that a node reads less take its memory longer than the step then waits more at
// all-reduces. What a node reads less is each weight's whole less the largest rank's share.
Splits choose_splits(const GgufModel &gguf, int P, const planning::Speeds &speeds);

}  // namespace model
