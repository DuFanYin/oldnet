// One node of a run: its share of the model, its sequences' state and the messages between nodes.
#pragma once
#include "swarm/plan.h"

int run_node(const Plan &plan, int id);
