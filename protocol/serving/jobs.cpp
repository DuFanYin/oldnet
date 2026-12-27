#include "protocol/serving/jobs.h"

#include <algorithm>

#include "protocol/base/formats.h"

namespace protocol {

bool Jobs::makes(const Name &n) const
{
	const Headers::Held *h = lane_.head();
	const Residence &res = lane_.res;
	switch (n.kind) {
	case Kind::part: return n.round == head_round && n.at == res.shard && !lane_.env.layout.last_stage(res.shard) && h && n.step < h->steps.L();
	case Kind::rows: return h && res.tables.count(n.at) && n.step < h->steps.L();
	default: return false;
	}
}

std::vector<Name> Jobs::made_of(const Name &n) const
{
	const RequestId &request = lane_.request;
	std::vector<Name> out;
	if (n.kind == Kind::part)
		out.push_back(handed_name(request, lane_.env.graph.LAST(), n.step));
	else if (n.kind == Kind::rows) {
		std::vector<int32_t> tokens, missing;
		lane_.rows_tokens(n.at, n.step, tokens, &missing);
		for (int32_t j : missing)
			out.push_back(token_name(request, j));
	}
	return out;
}

std::vector<int32_t> Jobs::heads_asked() const
{
	std::vector<int32_t> out;
	for (const auto &[n, job] : jobs_)
		if (n.kind == Kind::part)
			out.push_back(n.step);
	return out;
}

void Jobs::asked(const Name &n, int32_t from, uint64_t now)
{
	if (lane_.held(n))
		lane_.asked(n, now);
	else if (auto it = jobs_.find(n); it != jobs_.end())
		it->second.used = now;
	else if (makes(n)) {
		jobs_[n] = Job{ false, now, from };
		changed_++;
		used_since_.note(now);
	}
}

bool Jobs::for_own_step(const Name &rows, uint64_t now)
{
	if (!makes(rows) || has(rows))
		return false;
	asked(rows, lane_.env.id, now);
	return true;
}

void Jobs::begin()
{
	const Lane &l = lane_;
	const Residence &res = l.res;
	const Layout &layout = l.env.layout;
	const Run &run = *l.run;
	const Headers::Held *head = l.head();
	for (auto it = jobs_.begin(); it != jobs_.end();) {
		const Name &n = it->first;
		Job &s = it->second;
		bool keep = true;
		if (!s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, made from the last stage's output
				if (n.round != head_round || n.at != res.shard || layout.last_stage(res.shard) || !head)
					keep = false;
				else if (!(heading_.step != NONE && heading_.epoch == res.epoch) && res.loaded == res.shard && res.loading < 0)
					if (const std::vector<char> *h = l.held(handed_name(l.request, l.env.graph.LAST(), n.step))) {
						Handed in;
						decode_handed(*h, in);	// a held one is well-formed (Lane::put)
						cmp_.head(run.id, n.step, std::vector<char>(in.hidden.begin(), in.hidden.end()));
						heading_ = Heading{ res.epoch, n.step };
					}
				break;
			case Kind::rows: {
				std::vector<int32_t> tokens;
				if (!res.tables.count(n.at) || !head)
					keep = false;
				else if (l.rows_tokens(n.at, n.step, tokens, nullptr)) {
					store_.rows_read(run.id.no, n.at, n.step, head->steps.T(n.step), std::move(tokens));
					s.making = true;
					changed_++;
				}
				break;
			}
			default: keep = false;
			}
		if (!keep)
			changed_++;
		it = keep ? std::next(it) : jobs_.erase(it);
	}
}

Name Jobs::head_made(int32_t step)
{
	if (heading_.step == step)
		heading_ = Heading{};
	const Name n = part_name(lane_.request, lane_.res.loaded, head_round, step);
	made(n);
	return n;
}

void Jobs::made(const Name &n)
{
	if (jobs_.erase(n))
		changed_++;
}

void Jobs::not_made(const Name &n, uint64_t now)
{
	if (lane_.held(n)) {	// they arrived meanwhile: the job is done as if they had been read
		made(n);
		lane_.asked(n, now);
		return;
	}
	Job &job = jobs_[n];
	changed_++;
	job.making = false;
	job.used = now;
	used_since_.note(job.used);
}

void Jobs::expire(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	const auto goes = [&](const auto &kv) { return !kv.second.making && now - kv.second.used > timeout; };
	const auto none_goes = [&] { return std::none_of(jobs_.begin(), jobs_.end(), goes); };
	if (!used_since_.due(now, timeout, verify, none_goes, "what it was to make for others was to be looked at"))
		return;
	if (std::erase_if(jobs_, goes))
		changed_++;
	uint64_t earliest = no_time;
	for (const auto &[n, job] : jobs_)
		if (!job.making)
			earliest = std::min(earliest, job.used);
	used_since_.looked(earliest);
}

}	// namespace protocol
