// The devices of a run's nodes: the kinds there are, and which each node is. Two things are asked of a device, and each
// has its type, so that neither is taken for the other. The nominal device, one a run, is what the numbers are reckoned
// of that all nodes go by alike (how the model is divided and split, the times that follow from the link): a node that
// reckoned one of them of its own device would be of another group than the rest. A node's own device says how fast
// that node is, and what fits it.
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
	SocketLimits sock;  // ... which hold for a requester's sockets too, a process on no node
};

struct DeviceKind {
	std::string name;
	DeviceSpec spec;
};

// How many times as long a node takes as the nominal device for each part of a step: its memory's read of what the step
// reads, and what its ops take of its CPU beyond that. A memory slower alone has the step wait longer for its reads and
// no more (runtime/emulated/device_cache.h, roofline: an op takes as long as the slower of the two, so a step takes
// this at the most: one that its compute held up has room for some of a slower read)
struct Slower {
	double reads = 1, ops = 1;
};

struct Devices {
	// the first: every node's not said to be another, and the one the nominal device is
	std::vector<DeviceKind> kinds;
	std::vector<int> kind_of;  // by node: which of kinds (a node past the end: the first)

	explicit Devices(const DeviceSpec &every = {})
		: kinds{ { "nominal", every } }
	{
	}
	// one kind more, which these nodes are
	void add(std::string name, const DeviceSpec &spec, const std::vector<int> &nodes)
	{
		kinds.push_back({ std::move(name), spec });
		for (int n : nodes) {
			if ((size_t)n >= kind_of.size())
				kind_of.resize((size_t)n + 1, 0);
			kind_of[(size_t)n] = (int)kinds.size() - 1;
		}
	}
	int kind(int node) const { return (size_t)node < kind_of.size() ? kind_of[(size_t)node] : 0; }
	const DeviceSpec &at(int node) const { return kinds[(size_t)kind(node)].spec; }
	// the kinds nodes 0 to N - 1 are of, each with those of them that are
	std::map<int, std::vector<int>> of_nodes(int N) const
	{
		std::map<int, std::vector<int>> out;
		for (int n = 0; n < N; n++)
			out[kind(n)].push_back(n);
		return out;
	}
	// How many times as long as the nominal device a node of that kind takes for each (a bandwidth not said: as
	// long)
	Slower slower(int kind) const
	{
		const DeviceSpec &nominal = kinds[0].spec, &own = kinds[(size_t)kind].spec;
		return { nominal.memory_gbs > 0 && own.memory_gbs > 0 ? nominal.memory_gbs / own.memory_gbs : 1,
			(1 + own.ops) / (1 + nominal.ops) };
	}
	NominalDevice nominal() const { return { kinds[0].spec.memory_gbs, kinds[0].spec.core, kinds[0].spec.sock }; }
};

}  // namespace device
