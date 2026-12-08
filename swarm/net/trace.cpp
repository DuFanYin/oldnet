#include "swarm/net/trace.h"

#include <cstdio>

#include "model/util.h"

void Trace::add(EventKind k, uint32_t seq, uint32_t step, uint32_t a, uint64_t b, uint64_t t)
{
	Event e{ t ? t : mono_ns(), b, seq, step, a, (uint16_t)k, (uint16_t)node };
	std::lock_guard<std::mutex> g(mu);
	ev.push_back(e);
}

void Trace::write(const std::string &path)
{
	std::lock_guard<std::mutex> g(mu);
	FILE *f = fopen(path.c_str(), "wb");
	if (!f || fwrite(ev.data(), sizeof(Event), ev.size(), f) != ev.size())
		die("cannot write the trace %s", path.c_str());
	fclose(f);
}
