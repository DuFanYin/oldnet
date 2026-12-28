// The devices of a run's nodes: which kinds there are, and which kind each node is of.
//
// Two things are asked of a device, and each has its type, so that neither is taken for the other. All nodes go by some
// numbers alike: how the model is divided and split, the times that follow from the link. These are reckoned from the
// nominal device, which is one a run. A node that reckoned one of them from its own device would be of another group
// than the rest. A node's own device says how fast that node is, and what fits it.
#pragma once
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "device/spec.h"

namespace device {

struct NominalDevice {
	double memory_gbs = 0;  // its memory's bandwidth, GB/s
	CoreCosts core;
	SocketLimits socket_limits;  // they hold for a requester's sockets too, which are on no node
};

struct DeviceKind {
	std::string name;
	DeviceSpec spec;
};

// How many times as long as the nominal device a kind of device takes for each part of a step. reads: its memory reads
// what the step reads. ops: what the step's ops take its CPU beyond that. A step takes this long at the most: an op
// takes as long as the slower of its read and its compute (runtime/emulated/device_cache.h, roofline), so one that
// waits for its compute has room for some of a slower read.
struct DeviceSlowdown {
	double read_ratio = 1, op_ratio = 1;
};

struct Devices {
	std::vector<DeviceKind> kinds;  // the first is the nominal device
	std::vector<int> kind_by_node;  // which of `kinds` (a node past the end is of the nominal device)

	explicit Devices(const DeviceSpec &nominal = {})
		: kinds{ { "nominal", nominal } }
	{
	}
	// Adds a kind, which these nodes are of.
	void add(std::string name, const DeviceSpec &spec, const std::vector<int> &nodes)
	{
		kinds.push_back({ std::move(name), spec });
		for (const int node : nodes) {
			if ((size_t)node >= kind_by_node.size())
				kind_by_node.resize((size_t)node + 1, 0);
			kind_by_node[(size_t)node] = (int)kinds.size() - 1;
		}
	}
	int kind_or_nominal(int node) const
	{
		return (size_t)node < kind_by_node.size() ? kind_by_node[(size_t)node] : 0;
	}
	const DeviceSpec &at(int node) const { return kinds[(size_t)kind_or_nominal(node)].spec; }
	// Which of the nodes 0 to N - 1 are of each kind. A kind that none is of is not there.
	std::map<int, std::vector<int>> nodes_by_kind(int N) const
	{
		std::map<int, std::vector<int>> nodes;
		for (int node = 0; node < N; node++)
			nodes[kind_or_nominal(node)].push_back(node);
		return nodes;
	}
	// Where a bandwidth is not said, the kind's memory is as fast as the nominal device's.
	DeviceSlowdown slowdown_of(int kind) const
	{
		const DeviceSpec &nominal = kinds[0].spec, &own = kinds[(size_t)kind].spec;
		return { nominal.memory_gbs > 0 && own.memory_gbs > 0 ? nominal.memory_gbs / own.memory_gbs : 1,
			(1 + own.extra_ns_per_op_ns) / (1 + nominal.extra_ns_per_op_ns) };
	}
	NominalDevice nominal() const
	{
		return { kinds[0].spec.memory_gbs, kinds[0].spec.core, kinds[0].spec.socket_limits };
	}
};

}  // namespace device
