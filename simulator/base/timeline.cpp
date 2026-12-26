#include "simulator/base/timeline.h"

#include <array>
#include <format>
#include <regex>
#include <stdexcept>

namespace simulator {

namespace {

// a JSON string, as playback writes one (Python's json, ensure_ascii): what is not printable ASCII escaped
std::string quoted(const std::string &s)
{
	std::string q = "\"";
	for (size_t i = 0; i < s.size(); i++) {
		const unsigned char c = (unsigned char)s[i];
		if (c == '"' || c == '\\')
			q += { '\\', (char)c };
		else if (c == '\n')
			q += "\\n";
		else if (c == '\r')
			q += "\\r";
		else if (c == '\t')
			q += "\\t";
		else if (c == '\b')
			q += "\\b";
		else if (c == '\f')
			q += "\\f";
		else if (c < 0x20)
			q += std::format("\\u{:04x}", c);
		else if (c < 0x80)
			q += (char)c;
		else {	// UTF-8: a code point, beyond the first plane as two halves
			const int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : 1;
			uint32_t u = c & (0x3f >> more);
			for (int k = 0; k < more && i + 1 < s.size(); k++)
				u = u << 6 | ((unsigned char)s[++i] & 0x3f);
			if (u >= 0x10000)
				q += std::format("\\u{:04x}\\u{:04x}", 0xd800 + ((u - 0x10000) >> 10), 0xdc00 + ((u - 0x10000) & 0x3ff));
			else
				q += std::format("\\u{:04x}", u);
		}
	}
	return q + "\"";
}

// a time, s: to the millisecond, as the run's record says it, with no zero after the last digit that counts
std::string time_of(uint64_t ns)
{
	std::string s = std::format("{:.3f}", ns / 1e9);
	while (s.back() == '0' && s[s.size() - 2] != '.')
		s.pop_back();
	return s;
}

// The protocol's lines that are events (protocol/node.cpp, protocol/coordinator/coordinator.cpp say them): each a
// pattern, the event's kind and its keys, in the order of the pattern's groups. A key of a request is its name, as the
// protocol's lines say it (requester/number); every other is a number
struct Line {
	std::regex pattern;
	const char *kind;
	std::array<const char *, 3> keys;
};
const std::string N = R"((-?\d+))", REQUEST = R"((\d+/\d+))";
const std::array<Line, 7> &lines()
{
	static const std::array<Line, 7> all = { {
		{ std::regex("node " + N + ": ready on shard " + N), "ready", { "node", "shard" } },
		{ std::regex("node " + N + ": assigned shard " + N + R"( \(was )" + N + R"(\))"), "assigned", { "node", "shard", "was" } },
		{ std::regex("node " + N + ": takes the coordinator's role over"), "coordinator", { "node" } },
		{ std::regex("node " + N + ": steps down for " + N), "steps_down", { "node", "for" } },
		{ std::regex("node " + N + ": request " + REQUEST + " into lane " + N + R"( \(epoch \d+\))"), "admitted", { "by", "request", "lane" } },
	} };
	return all;
}

}	// namespace

Timeline::Timeline(const std::string &path, const EventQueue &q) : out(std::fopen(path.c_str(), "w")), queue(q)
{
	if (!out)
		throw std::runtime_error("--timeline " + path + ": cannot be written");
}

Timeline::~Timeline()
{
	std::fclose(out);
}

void Timeline::begin(const Run &r)
{
	std::string scene = "{\"name\":" + quoted(r.scene);
	if (r.scene == "destroyed")
		scene += std::format(",\"destroyed\":{},\"blows\":{}", r.destroyed, r.blows);
	std::fputs(std::format("{{\"timeline\":1,\"source\":\"simulator\",\"stages\":{},\"shards_per_stage\":{},\"nodes\":{},\"tokens\":{},\"scene\":{}}},"
			       "\"command\":{},\"prompt\":{{\"tokens\":{}}}}}\n",
			       r.stages, r.shards_per_stage, r.nodes, r.tokens, scene, quoted(r.command), r.prompt)
			   .c_str(),
		   out);
}

void Timeline::event(const std::string &kind, const std::string &with)
{
	std::fputs(std::format("{{\"t\":{},\"e\":\"{}\"{}}}\n", time_of(queue.now), kind, with).c_str(), out);
	written++;
}

void Timeline::off(int node)
{
	event("off", std::format(",\"node\":{}", node));
}

void Timeline::on(int node, bool wiped)
{
	event("on", std::format(",\"node\":{},\"wiped\":{}", node, wiped));
}

void Timeline::request(int requester, const std::string &request)
{
	event("request", std::format(",\"requester\":{},\"request\":{}", requester, quoted(request)));
}

void Timeline::token()
{
	event("token", std::format(",\"n\":{}", ++tokens));
}

void Timeline::done()
{
	event("done", "");
}

void Timeline::said(const std::string &line)
{
	std::smatch m;
	for (const Line &l : lines())
		if (std::regex_match(line, m, l.pattern)) {
			std::string with;
			for (size_t k = 1; k < m.size(); k++) {
				const std::string key = l.keys[k - 1];
				with += "," + quoted(key) + ":" + (key == "request" ? quoted(m[k].str()) : std::to_string(std::stoll(m[k].str())));
			}
			event(l.kind, with);
			return;
		}
}

void Timeline::wrong(const std::string &line)
{
	event("wrong", ",\"text\":" + quoted(line));
}

void Timeline::end(const std::vector<std::pair<std::string, std::string>> &result)
{
	std::string with = ",\"result\":{";
	for (const auto &[k, v] : result)
		with += (with.back() == '{' ? "" : ",") + quoted(k) + ":" + quoted(v);
	event("end", with + "}");
}

}	// namespace simulator
