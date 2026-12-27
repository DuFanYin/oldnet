#include "protocol/serving/jobs.h"

#include <algorithm>

#include "protocol/base/formats.h"

namespace protocol {

bool Jobs::makes(const Name &n) const
{
	const Headers::Held *h = lane_.head();
	if (!h || n.step >= h->steps.L() || !lane_.env().graph.made_when_asked(n))
		return false;
	return n.kind == Kind::rows ? lane_.res().tables().count(n.at) > 0 : n.at == lane_.res().shard();
}

std::vector<Name> Jobs::made_of(const Name &n) const
{
	const RequestId &request = lane_.request();
	std::vector<Name> out;
	if (n.kind == Kind::part)
		out.push_back(handed_name(request, lane_.env().graph.LAST(), n.step));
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
	if (lane_.held(n)) {
		if (const auto it = made_.find(n); it != made_.end())
			it->second = now;
	} else if (auto it = jobs_.find(n); it != jobs_.end())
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
	asked(rows, lane_.env().id, now);
	return true;
}

void Jobs::begin()
{
	const Lane &l = lane_;
	const Residence &res = l.res();
	const Layout &layout = l.env().layout;
	const Run &run = *l.run();
	const Headers::Held *head = l.head();
	for (auto it = jobs_.begin(); it != jobs_.end();) {
		const Name &n = it->first;
		Job &s = it->second;
		bool keep = true;
		if (!s.making)
			switch (n.kind) {
			case Kind::part:	// the head's part of its shard, made from the last stage's output
				if (n.round != head_round || n.at != res.shard() || layout.last_stage(res.shard()) || !head)
					keep = false;
				else if (!(heading_.step != NONE && heading_.epoch == res.epoch()) && res.loaded() == res.shard() && res.loading() < 0)
					if (const std::vector<char> *h = l.held(handed_name(l.request(), l.env().graph.LAST(), n.step))) {
						Handed in;
						decode_handed(*h, in);	// a held one is well-formed (Lane::put)
						cmp_.head(run.id, n.step, std::vector<char>(in.hidden.begin(), in.hidden.end()));
						heading_ = Heading{ res.epoch(), n.step };
					}
				break;
			case Kind::rows: {
				std::vector<int32_t> tokens;
				if (!res.tables().count(n.at) || !head)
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

Name Jobs::head_made(int32_t step, uint64_t now)
{
	if (heading_.step == step)
		heading_ = Heading{};
	const Name n = part_name(lane_.request(), lane_.res().loaded(), head_round, step);
	made(n, now);
	return n;
}

void Jobs::done(const Name &n)
{
	if (jobs_.erase(n))
		changed_++;
}

void Jobs::made(const Name &n, uint64_t now)
{
	done(n);
	made_[n] = now;
	made_since_.note(now);
}

void Jobs::not_made(const Name &n, uint64_t now)
{
	if (lane_.held(n)) {	// they arrived meanwhile: the job is done as if they had been read
		done(n);
		asked(n, lane_.env().id, now);
		return;
	}
	Job &job = jobs_[n];
	changed_++;
	job.making = false;
	job.used = now;
	used_since_.note(job.used);
}

std::vector<Name> Jobs::expire(uint64_t now, uint64_t timeout, const Verifier &verify)
{
	const auto job_goes = [&](const auto &kv) { return !kv.second.making && now - kv.second.used > timeout; };
	if (used_since_.due(now, timeout, verify, [&] { return std::none_of(jobs_.begin(), jobs_.end(), job_goes); }, "what it was to make for others was to be looked at")) {
		if (std::erase_if(jobs_, job_goes))
			changed_++;
		uint64_t earliest = no_time;
		for (const auto &[n, job] : jobs_)
			if (!job.making)
				earliest = std::min(earliest, job.used);
		used_since_.looked(earliest);
	}
	std::vector<Name> gone;
	const auto goes = [&](const auto &kv) { return now - kv.second > timeout; };
	if (made_since_.due(now, timeout, verify, [&] { return std::none_of(made_.begin(), made_.end(), goes); }, "what it made for others was to be looked at")) {
		uint64_t earliest = no_time;
		for (const auto &kv : made_)
			if (goes(kv))
				gone.push_back(kv.first);
			else
				earliest = std::min(earliest, kv.second);
		std::erase_if(made_, goes);
		made_since_.looked(earliest);
	}
	return gone;
}

}	// namespace protocol
